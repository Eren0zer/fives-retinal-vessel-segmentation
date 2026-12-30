"""E dataset/loader extension; original A-D dataset and Trainer files stay unchanged."""
import gzip
import hashlib
import json
from pathlib import Path
import uuid

import cv2
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

from sampling import require,sha_file,photo_seed,plan_summary


def array_sha(value):return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def frozen_photometry(rgb,*,generator,reference,mask_path):
    """Use accepted immutable RGB FOV, never GT/quality, with unchanged E_v2 arithmetic."""
    # Imported only by an E worker; this module is separately pinned in the runtime contract.
    import photometric_candidate as qc_math
    require(array_sha(rgb)==reference['source_rgb512_sha256'],'Augmentation RGB grid/hash changed')
    require(sha_file(mask_path)==reference['mask_png_sha256'],'Frozen FOV PNG changed')
    with Image.open(mask_path) as im:values=np.asarray(im)
    require(values.shape==rgb.shape[:2] and values.dtype==np.uint8 and set(np.unique(values)).issubset({0,255}),
            'Invalid frozen RGB FOV')
    mask=values>127
    require(mask.any() and array_sha(mask)==reference['fov_trace']['mask_sha256'] and
            reference['fov_trace']['screening_pass'],'Unverified fixed RGB FOV')
    # Keep the exact QC float32 weights. Parallel distanceTransform can differ
    # by an ULP across calls/worker environments; never recompute or round them.
    bundle=Path(mask_path).parent.parent
    alpha_path=bundle/reference['alpha_file']
    require(alpha_path.resolve().is_relative_to(bundle.resolve()) and not alpha_path.is_symlink() and
            sha_file(alpha_path)==reference['alpha_file_sha256'],'Frozen alpha file changed')
    with np.load(alpha_path,allow_pickle=False) as saved:alpha=saved['alpha'].copy()
    require(alpha.dtype==np.float32 and alpha.shape==mask.shape and np.isfinite(alpha).all() and
            np.all((alpha>=0)&(alpha<=1)) and np.all(alpha[~mask]==0) and np.any(alpha>=1.) and
            array_sha(alpha)==reference['fov_trace']['alpha_sha256'],'Frozen alpha changed')
    module=qc_math.load_photometry()
    fov_record=dict(reference['fov_trace'],valid=True,
        warnings=['FIXED_REVIEWED_RGB_FOV: original GT limitations remain recorded'],
        original_QC_training_approved=False)
    module.estimate_fov=lambda image:(mask,alpha,fov_record)
    result,legacy=module.augment_v2(rgb,generator=generator,diagnostic_preview=True)
    require(np.array_equal(result[~mask],rgb[~mask]),'Outside-FOV RGB changed')
    return result,dict(version='E_frozen_photometry_v1',
        execution='unchanged arithmetic in private namespace; bound reviewed RGB mask',
        legacy_arithmetic_trace=legacy,legacy_QC_flags_retained=True,
        note='Legacy diagnostic flag describes the private arithmetic API, not run authorization.',
        outside_FOV_exact=True,GT_used=False)


class FactorialDataset(Dataset):
    def __init__(self,cfg,images,masks,references,fov_references=None,fov_root=None,mode='train'):
        self.CFG,self.images_path,self.masks_path,self.mode=cfg,list(images),list(masks),mode
        self.references=references;self.fov_references=fov_references or {};self.fov_root=fov_root

    def __len__(self):return len(self.images_path)

    def __getitem__(self,key):
        if self.mode=='train':
            require(isinstance(key,tuple) and len(key)==3,'Explicit epoch/draw key required')
            index,epoch,position=key
        else:index=key
        ip,mp=Path(self.images_path[index]),Path(self.masks_path[index]);ref=self.references[ip.name]
        require(sha_file(ip)==ref['image_sha256'] and sha_file(mp)==ref['mask_sha256'],'Frozen RGB/GT changed')
        bgr=cv2.imread(str(ip),cv2.IMREAD_COLOR)
        require(bgr is not None,'Unreadable RGB')
        rgb=cv2.resize(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB),(self.CFG.size,self.CFG.size),interpolation=cv2.INTER_NEAREST)
        photo={};seed=None
        if self.mode=='train' and self.CFG.e_augmentation=='photometry_v2_FOV_v3':
            seed=photo_seed(self.CFG.seed,epoch,position,ip.name)
            rgb,photo=frozen_photometry(rgb,generator=torch.Generator().manual_seed(seed),
                reference=self.fov_references[ip.name],mask_path=Path(self.fov_root)/self.fov_references[ip.name]['mask'])
        # Same resize, /255, dtype, tensor layout and geometric policy as the original FIVES loader.
        image=torch.from_numpy(np.transpose(rgb/255.,(2,0,1)).astype(np.float32))
        native_mask=cv2.imread(str(mp),cv2.IMREAD_GRAYSCALE)
        require(native_mask is not None and native_mask.shape==bgr.shape[:2] and
                set(np.unique(native_mask)).issubset({0,255}),'Invalid/misaligned GT')
        mask=cv2.resize(native_mask,(self.CFG.size,self.CFG.size),interpolation=cv2.INTER_NEAREST)
        mask=torch.from_numpy(np.expand_dims(mask/255.,0).astype(np.float32))
        if self.mode!='train':return image,mask
        horizontal=torch.rand(()).item()<.5;vertical=torch.rand(()).item()<.5
        rotation=int(torch.randint(0,4,()).item())
        if horizontal:image,mask=torch.flip(image,dims=(2,)),torch.flip(mask,dims=(2,))
        if vertical:image,mask=torch.flip(image,dims=(1,)),torch.flip(mask,dims=(1,))
        if rotation:image,mask=torch.rot90(image,rotation,dims=(1,2)),torch.rot90(mask,rotation,dims=(1,2))
        record=dict(index=index,epoch=epoch,position=position,file=ip.name,photo_seed=seed,photometry=photo,
                    geometry=dict(horizontal=horizontal,vertical=vertical,rotation=rotation))
        return image,mask,json.dumps(record,separators=(',',':'),allow_nan=False)


class BatchAuditLoader:
    """Record delivered draws in the parent; yield unchanged image/mask batches to Trainer."""
    def __init__(self,loader,run_dir,weights_sha,history=None):
        self.loader=loader;self.run_dir=Path(run_dir);self.weights_sha=weights_sha;self.audit_history=list(history or [])

    def __getattr__(self,name):return getattr(self.loader,name)
    def __len__(self):return len(self.loader)

    def __iter__(self):
        records=[]
        for image,mask,serialized in self.loader:
            records.extend(json.loads(text) for text in serialized)
            yield image,mask
        plan=self.sampler.current_plan
        summary=plan_summary(plan,self.sampler.metadata,records,self.weights_sha)
        require(summary['epoch']==len(self.audit_history)+1,'Audit epoch gap/duplicate')
        directory=self.run_dir/'e_audits'
        require(self.run_dir.is_dir() and not directory.is_symlink(),'Run missing or audit redirected')
        directory.mkdir(exist_ok=True)
        path=directory/f'epoch-{summary["epoch"]:03d}-{uuid.uuid4().hex}.json.gz'
        payload=dict(summary=summary,sampler=plan,delivered=records)
        with path.open('xb') as raw:
            with gzip.GzipFile(fileobj=raw,mode='wb',mtime=0,filename='') as stream:
                stream.write(json.dumps(payload,sort_keys=True,separators=(',',':'),allow_nan=False).encode())
        self.audit_history.append(dict(file=path.relative_to(self.run_dir).as_posix(),sha256=sha_file(path),summary=summary))
