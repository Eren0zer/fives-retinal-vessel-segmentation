"""Future D test adapter uses the unchanged reviewed RGB-only producer; no GT-based retuning."""
from datetime import datetime,timezone
from pathlib import Path
import cv2
from .common import *
from utils import d_fov_v3_provenance as d

def prepare_d(source,destination,*,expected_count=200):
    source,destination=Path(source),Path(destination);require(not destination.exists(),'D output exists; refuse overwrite')
    images=sorted((source/'test/Original').glob('*.png'));masks=sorted((source/'test/Ground truth').glob('*.png'))
    require(len(images)==len(masks)==expected_count and [p.name for p in images]==[p.name for p in masks],'D source pairing/count')
    spec,producer=d.recipe(),d.identity();destination.mkdir(parents=True,exist_ok=False);out=destination/'test';out.mkdir();(out/'INCOMPLETE.txt').write_text('Incomplete D test package\n')
    (out/'Original').mkdir();(out/'Ground truth').mkdir();records={};pending={}
    for image,mask in zip(images,masks):
        before_image,before_mask=sha(image),sha(mask);bgr=cv2.imread(str(image),cv2.IMREAD_COLOR);require(bgr is not None,'Unreadable D RGB')
        transformed,trace=d.transform(bgr);flags=d.critical_flags(trace);require(trace['geometry_pass'],'D geometry failure')
        ok,encoded=cv2.imencode('.png',transformed,[cv2.IMWRITE_PNG_COMPRESSION,3]);require(ok,'D PNG encoding failure')
        with (out/'Original'/image.name).open('xb') as f:f.write(encoded.tobytes())
        # GT is copied/hash-checked, never decoded or passed to the transformation.
        with (out/'Ground truth'/image.name).open('xb') as f:f.write(mask.read_bytes())
        require(sha(image)==before_image and sha(mask)==before_mask==sha(out/'Ground truth'/image.name),'Raw source/GT changed')
        records[image.name]=dict(raw_image_sha256=before_image,raw_mask_sha256=before_mask,image_sha256=sha(out/'Original'/image.name),mask_sha256=before_mask,fov_trace=trace)
        if flags:pending[image.name]=dict(flags=flags,FOV_mask_sha256=trace['mask_sha256'],source_image_sha256=before_image,produced_image_sha256=records[image.name]['image_sha256'])
    require(d.identity()==producer,'D producer changed')
    meta=dict(version='D_test_adapter_v1',split='test',complete=True,recipe=spec,transform=producer,files=records,pending_RGB_review=pending,GT_used_for_transformation=False,model_performance_used=False,producer_seed=23,created_utc=datetime.now(timezone.utc).isoformat())
    write(out/'preprocessing.json',meta);(out/'INCOMPLETE.txt').unlink();return out/'preprocessing.json'

def verify_d(images,masks,references,cfg,release=None):
    require(images and len(images)==len(masks),'D empty/mismatched input');out=Path(images[0]).parent.parent;meta_path=out/'preprocessing.json'
    require(meta_path.exists() and not (out/'INCOMPLETE.txt').exists(),'Incomplete D test package');meta=read(meta_path)
    require(meta['version']=='D_test_adapter_v1' and meta['split']=='test' and meta['complete'] is True and meta['GT_used_for_transformation'] is False and meta['model_performance_used'] is False,'D package scope mismatch')
    require(meta['recipe']==cfg['preprocessing_spec']==d.recipe() and meta['transform']==cfg['dataset_provenance']['transform']==d.identity(),'Train/test D producer/recipe mismatch')
    names=[Path(p).name for p in images];require(names==[Path(p).name for p in masks] and set(names)==set(meta['files'])==set(references),'D membership mismatch')
    observed={}
    for image,mask in zip(images,masks):
        name=Path(image).name;r=meta['files'][name];raw=references[name];trace=r['fov_trace']
        require(sha(image)==r['image_sha256'] and sha(mask)==r['mask_sha256']==r['raw_mask_sha256']==raw['mask_sha256'] and r['raw_image_sha256']==raw['image_sha256'],'D data/GT content mismatch')
        require(trace['geometry_pass'] and trace['parameters']==d.candidate().SPEC,'D FOV identity/failure')
        flags=d.critical_flags(trace)
        if flags:observed[name]=dict(flags=flags,FOV_mask_sha256=trace['mask_sha256'],source_image_sha256=raw['image_sha256'],produced_image_sha256=r['image_sha256'])
    require(observed==meta['pending_RGB_review'],'D warnings altered or omitted')
    source_files={str(meta_path.resolve()):sha(meta_path)}
    if observed:
        require(release is not None,'D RGB warnings require explicit review before inference; no silent acceptance')
        review=read(release);require(review['preprocessing_manifest_sha256']==sha(meta_path) and review['accepted_RGB_warnings']==observed and review['parameters_changed'] is False and review['GT_used'] is False and review['model_performance_used'] is False and review['user_authorized_acceptance'] is True,'D review differs from fixed package')
        source_files[str(Path(release).resolve())]=sha(release)
    return dict(kind='offline_preprocessing',split='test',recipe=meta['recipe'],transform=meta['transform'],manifest_sha256=sha(meta_path),pending_RGB_review_count=len(observed)),source_files
