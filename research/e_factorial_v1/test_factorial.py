"""Synthetic metadata/PNG/CPU training checks only; never load FIVES or U-Net."""
import copy
import csv
import gzip
import json
from pathlib import Path
import random
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import torch
from munch import Munch
from PIL import Image
from torch.utils.data import DataLoader,SubsetRandomSampler

import sampling as s
import data as d
import runtime as rt

sys.path.insert(0,str(rt.ROOT/'tests'))
from test_resume import TinyNet,QuietProgress,QuietWriter
from utils.losses import CE_DiceLoss
from utils import run_safety,training_state
from utils.helpers import seed_torch


class FactorialChecks(unittest.TestCase):
    workers=0
    device='cpu'
    resume_policies=(False,True)

    def setUp(self):
        torch.set_num_threads(1)
        base=rt.ROOT/'artifacts/synthetic_checks';base.mkdir(exist_ok=True)
        self.temp=tempfile.TemporaryDirectory(prefix='e_',dir=base);self.root=Path(self.temp.name)
        # A short known workspace path avoids Windows MAX_PATH in atomic checkpoint filenames.
        s.require(self.root.resolve().is_relative_to(base.resolve()),'Unsafe synthetic cleanup path')
        self.addCleanup(self.temp.cleanup)
        self.images=[];self.masks=[];self.refs={};self.fov_refs={};self.names=[];self.fit=list(range(6))
        (self.root/'images').mkdir();(self.root/'GT').mkdir();(self.root/'masks').mkdir();(self.root/'alphas').mkdir()
        for i,disease in enumerate(('A','A','D','D','G','G','N','N')):
            name=f'{i+1}_{disease}.png';self.names.append(name)
            yy,xx=np.ogrid[:32,:32];mask_rgb=np.zeros((32,32),bool);mask_rgb[3:-3,3:-3]=True
            rgb=np.zeros((32,32,3),np.uint8);rgb[mask_rgb]=(80+i,120-i,60)
            rgb[10:14,4:28]=40
            gt=(((yy+xx+i)%3==0)*255).astype(np.uint8)
            ip=self.root/'images'/name;mp=self.root/'GT'/name;fp=self.root/'masks'/name
            Image.fromarray(rgb).save(ip);Image.fromarray(gt).save(mp);Image.fromarray(mask_rgb.astype(np.uint8)*255).save(fp)
            self.images.append(str(ip));self.masks.append(str(mp))
            self.refs[name]=dict(image_sha256=s.sha_file(ip),mask_sha256=s.sha_file(mp))
            distance=cv2.distanceTransform(np.pad(mask_rgb.astype(np.uint8),1),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)[1:-1,1:-1]
            t=np.clip(distance/8.,0.,1.);alpha=(t*t*(3.-2.*t)).astype(np.float32)
            alpha_path=self.root/'alphas'/f'{Path(name).stem}.npz'
            with alpha_path.open('xb') as stream:np.savez_compressed(stream,alpha=alpha)
            self.fov_refs[name]=dict(mask=f'masks/{name}',mask_png_sha256=s.sha_file(fp),source_rgb512_sha256=d.array_sha(rgb),
                alpha_file=f'alphas/{Path(name).stem}.npz',alpha_file_sha256=s.sha_file(alpha_path),
                fov_trace=dict(mask_sha256=d.array_sha(mask_rgb),alpha_sha256=d.array_sha(alpha),screening_pass=True))
        self.quality=self.root/'quality.csv'
        with self.quality.open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=['split','file','disease','IC','Blur','LC','score','any_bad']);writer.writeheader()
            for i,name in enumerate(self.names):
                bad=i%2;writer.writerow(dict(split='train',file=name,disease=Path(name).stem[-1],IC=1-bad,Blur=1,LC=1,
                                            score=3-bad,any_bad=bad))
        self.metadata,self.normalized,self.desc=s.quality_metadata(self.quality,s.sha_file(self.quality),self.names,self.fit)
        self.module,self.states=rt.trainer_components()
        for p in (patch.object(run_safety,'ROOT',self.root),patch.object(self.module,'tqdm',QuietProgress),
                  patch.object(self.module.tensorboard,'SummaryWriter',QuietWriter),patch.object(self.module.logger,'info')):
            p.start();self.addCleanup(p.stop)

    def cfg(self,name,aug=True,weighted=True):
        return Munch(dict(model={'type':'TinyNet','args':{}},dataset={'type':'SYNTHETIC'},
            loss={'type':'CE_DiceLoss','args':{}},optimizer={'type':'Adam','args':{'lr':.01}},
            lr_scheduler={'type':'CosineAnnealingLR','args':{'T_max':3}},seed=23,random_seed=55,
            size=32,batch_size=2,num_workers=self.workers,epochs=3,val_per_epochs=1,save_period=1,
            threshold=.5,amp=self.device=='cuda',save_dir=str(self.root/'runs'/name),
            e_sampling=s.POLICIES[int(weighted)],e_augmentation='photometry_v2_FOV_v3' if aug else 'none'))

    def make(self,cfg,resume=None):
        seed_torch(23)
        weights,desc=s.effective_policy(self.fit,self.metadata,self.normalized,self.desc,cfg.e_sampling)
        epoch,history=rt.resume_extension(cfg,resume,self.metadata,desc['weights_sha256'])
        ds=d.FactorialDataset(cfg,self.images,self.masks,self.refs,self.fov_refs,self.root)
        sampler=s.EpochDrawSampler(self.fit,weights,self.metadata,cfg.e_sampling,23,epoch)
        opts=dict(num_workers=self.workers,pin_memory=False)
        if self.workers:opts['multiprocessing_context']='spawn'
        base=DataLoader(ds,sampler=sampler,batch_size=2,drop_last=True,generator=torch.Generator().manual_seed(25),**opts)
        loader=d.BatchAuditLoader(base,cfg.save_dir,desc['weights_sha256'],history)
        val_ds=copy.copy(ds);val_ds.mode='val'
        val=DataLoader(val_ds,sampler=SubsetRandomSampler([6,7],generator=torch.Generator().manual_seed(56)),
                       batch_size=2,drop_last=True,generator=torch.Generator().manual_seed(57),**opts)
        model=TinyNet().to(self.device)
        with patch('torch.cuda.is_available',return_value=False):loss=CE_DiceLoss()
        loss=loss.to(self.device)
        Base=self.module.Trainer
        class Probe(Base):
            def _valid_epoch(self,epoch):
                self.model.eval()
                for x,y in self.val_loader:
                    with torch.no_grad():self.model(x.to(self.device))
                return {'val_loss':.1,'F1':.8}
        trainer=Probe(model,cfg,loss,loader,val,self.device,resume=resume)
        self.addCleanup(trainer.run_lock.close);self.addCleanup(trainer.writer.close)
        return trainer

    def pointer(self,cfg):return Path(cfg.save_dir)/'SYNTHETIC/CE_DiceLoss/resume.json'

    def payload(self,cfg):
        pointer=json.loads(self.pointer(cfg).read_text())
        return torch.load(self.pointer(cfg).parent/pointer['last']['file'],map_location='cpu',weights_only=False)

    def assert_nested(self,a,b):
        if torch.is_tensor(a):self.assertTrue(torch.equal(a,b))
        elif isinstance(a,np.ndarray):self.assertTrue(np.array_equal(a,b))
        elif isinstance(a,dict):
            self.assertEqual(a.keys(),b.keys())
            for k in a:self.assert_nested(a[k],b[k])
        elif isinstance(a,(list,tuple)):
            self.assertEqual(len(a),len(b))
            for x,y in zip(a,b):self.assert_nested(x,y)
        else:self.assertEqual(a,b)

    def test_weights_disease_mass_and_val_zero(self):
        self.assertTrue(torch.all(self.normalized[6:]==0))
        for disease in ('A','D','G'):
            ids=[i for i,r in self.metadata.items() if r['disease']==disease]
            self.assertAlmostEqual(sum(self.normalized[i].item() for i in ids),2.)
            self.assertAlmostEqual(self.normalized[ids[1]].item()/self.normalized[ids[0]].item(),3.)
        _,uniform=s.effective_policy(self.fit,self.metadata,self.normalized,self.desc,s.POLICIES[0])
        self.assertFalse(uniform['replacement']);self.assertEqual(uniform['expected_bad_draws'],3.)

    def test_metadata_hash_duplicates_and_disease_guard(self):
        with self.assertRaisesRegex(ValueError,'changed'):s.quality_metadata(self.quality,'wrong',self.names,self.fit)
        with self.quality.open('a') as stream:stream.write('train,1_A.png,A,1,1,1,3,0\n')
        with self.assertRaisesRegex(ValueError,'coverage'):s.quality_metadata(self.quality,s.sha_file(self.quality),self.names,self.fit)

    def test_e1_e3_draws_match_and_e2_matches_legacy_sampler(self):
        for policy in s.POLICIES:
            weights,desc=s.effective_policy(self.fit,self.metadata,self.normalized,self.desc,policy)
            a=s.EpochDrawSampler(self.fit,weights,self.metadata,policy,23)
            b=s.EpochDrawSampler(self.fit,weights,self.metadata,policy,23)
            old=SubsetRandomSampler(self.fit,generator=torch.Generator().manual_seed(24))
            for epoch in range(1,4):
                left=list(a);right=list(b);self.assertEqual(left,right)
                self.assertTrue(all(i in self.fit for i,e,p in left))
                if policy==s.POLICIES[0]:self.assertEqual([i for i,e,p in left],list(old))
        self.assertNotEqual(s.photo_seed(23,1,0,'1_A.png'),s.photo_seed(23,1,1,'1_A.png'))

    def test_e1_e3_actual_draws_and_geometry_match(self):
        a,b=self.cfg('e1',aug=False),self.cfg('e3',aug=True)
        self.make(a).train(stop_after_epoch=1);self.make(b).train(stop_after_epoch=1)
        x,y=self.payload(a),self.payload(b)
        sx=x['loaders']['train']['e_audit_history'][0]['summary'];sy=y['loaders']['train']['e_audit_history'][0]['summary']
        self.assertEqual(sx['draw_order_sha256'],sy['draw_order_sha256']);self.assertEqual(sx['geometry_sha256'],sy['geometry_sha256'])

    def test_cpu_resume_preserves_model_rng_scheduler_and_audits(self):
        for weighted in self.resume_policies:
            full=self.cfg(f'full_{weighted}',weighted=weighted);part=self.cfg(f'part_{weighted}',weighted=weighted)
            self.make(full).train();self.make(part).train(stop_after_epoch=1)
            resumed=self.make(part,resume=self.pointer(part));self.assertEqual(resumed.start_epoch,2);resumed.train()
            a,b=self.payload(full),self.payload(part)
            for key in ('epoch','state_dict','optimizer','lr_scheduler','amp_scaler','best_f1','best_epoch',
                        'metrics_history','rng','optimizer_step_counters'):
                self.assert_nested(a[key],b[key])
            for name in ('val_metrics.csv','optimizer_steps.csv','e_sampling.csv'):
                self.assertEqual((Path(full.save_dir)/name).read_bytes(),(Path(part.save_dir)/name).read_bytes())
            for name in ('train','val'):
                for key in ('signature','loader_generator','sampler_generator'):
                    self.assert_nested(a['loaders'][name][key],b['loaders'][name][key])
            self.assertEqual([r['sha256'] for r in a['loaders']['train']['e_audit_history']],
                             [r['sha256'] for r in b['loaders']['train']['e_audit_history']])

    def test_changed_committed_audit_blocks_resume(self):
        cfg=self.cfg('tamper');self.make(cfg).train(stop_after_epoch=1)
        record=self.payload(cfg)['loaders']['train']['e_audit_history'][0]
        (Path(cfg.save_dir)/record['file']).write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError,'audit changed'):self.make(cfg,resume=self.pointer(cfg))

    def test_validation_has_no_photometry_or_geometry(self):
        cfg=self.cfg('val');ds=d.FactorialDataset(cfg,self.images,self.masks,self.refs,mode='val')
        before=torch.get_rng_state().clone()
        with patch.object(d,'frozen_photometry',side_effect=AssertionError('must not augment val')):
            a=ds[6];b=ds[6]
        self.assert_nested(a,b);self.assertTrue(torch.equal(before,torch.get_rng_state()))

    def test_changed_sampling_csv_is_not_silently_repaired(self):
        cfg=self.cfg('csv_tamper');self.make(cfg).train(stop_after_epoch=1)
        path=Path(cfg.save_dir)/'e_sampling.csv';original=path.read_bytes();path.write_bytes(original+b'changed\n')
        with self.assertRaisesRegex(ValueError,'prefix'):self.make(cfg,resume=self.pointer(cfg))
        self.assertEqual(path.read_bytes(),original+b'changed\n')

    def test_missing_sampling_export_recovers_only_committed_history(self):
        cfg=self.cfg('csv_recover');self.make(cfg).train(stop_after_epoch=1)
        path=Path(cfg.save_dir)/'e_sampling.csv';original=path.read_bytes()
        s.require(path.resolve().is_relative_to(self.root.resolve()),'Unsafe synthetic export target')
        path.unlink()
        resumed=self.make(cfg,resume=self.pointer(cfg))
        self.assertEqual(path.read_bytes(),original);self.assertEqual(resumed.start_epoch,2)

    def test_frozen_float32_alpha_is_read_not_recomputed(self):
        name=self.names[0];rgb=cv2.cvtColor(cv2.imread(self.images[0]),cv2.COLOR_BGR2RGB)
        with patch.object(d.cv2,'distanceTransform',side_effect=AssertionError('must use frozen alpha')):
            result,trace=d.frozen_photometry(rgb,generator=torch.Generator().manual_seed(0),
                reference=self.fov_refs[name],mask_path=self.root/self.fov_refs[name]['mask'])
        self.assertEqual(result.shape,rgb.shape);self.assertTrue(trace['outside_FOV_exact'])


if __name__=='__main__':unittest.main(verbosity=2)
