"""Meaningful regression checks for the changed selection, transforms and resume contract."""
import copy,json,random,uuid,unittest,math
from pathlib import Path
import numpy as np,torch
from torch import nn
from munch import Munch
from torch.utils.data import Dataset
from research.normalization_selection_v1.common import ROOT,ART,read,sha,sources
from research.normalization_selection_v1.data import transform,NormalizationFIVES
from research.normalization_selection_v1.metrics import image_metrics,summarize
from research.normalization_selection_v1.training import NormalizationTrainer
from research.normalization_selection_v1.state import check_history
from research.quality_conditioning_v1.integration_v1.data_adapter import build_loaders
from research.quality_conditioning_v1.prototype_v1.metadata import load_frozen_contract
from research.quality_conditioning_v1.prototype_v1.model import ModelOutput

class Contract:
    fit_names=tuple(f'f{i}.png' for i in range(8));val_names=tuple(f'v{i}.png' for i in range(4))
class SyntheticData(Dataset):
    def __init__(self):
        self.quality_contract=Contract();self.mode='train';self.images_path=list(Contract.fit_names+Contract.val_names)
    def __len__(self):return len(self.images_path)
    def __getitem__(self,i):
        y=torch.zeros(1,16,16);y[:,3:11,5:9]=1
        x=y.repeat(3,1,1)*.7+.1;name=self.images_path[i];code=0
        if self.mode=='train':
            h=int(torch.rand(())<.5);v=int(torch.rand(())<.5);k=int(torch.randint(0,4,()))
            for dim,on in [(2,h),(1,v)]:
                if on:x=x.flip(dim);y=y.flip(dim)
            x=x.rot90(k,(1,2));y=y.rot90(k,(1,2));code=h+2*v+4*k
        return dict(image=x,mask=y,quality=torch.tensor([float(i%2),0.,0.]),file=name,geometry=code)
class TinyModel(nn.Module):
    def __init__(self):super().__init__();self.layer=nn.Sequential(nn.Dropout2d(.1),nn.Conv2d(3,1,1))
    def forward_with_quality(self,x):return ModelOutput(self.layer(x),None)
    def forward(self,x):return self.forward_with_quality(x).segmentation_logits

CHECK_ROOT=ROOT/'runs/norm_v1/synthetic'/uuid.uuid4().hex[:8]
def cfg(name):
    return Munch.fromDict(dict(seed=23,random_seed=55,epochs=3,size=16,batch_size=2,num_workers=0,amp=False,val_per_epochs=1,threshold=.5,clahe=False,tta=False,
        optimizer=dict(type='Adam',args=dict(lr=.0001,weight_decay=.00001)),lr_scheduler=dict(type='CosineAnnealingLR',args=dict(T_max=70)),
        dataset=dict(type='NORM_SYNTHETIC'),loss=dict(type='CE_DiceLoss'),save_dir=str(CHECK_ROOT/name),save_period=3,
        study=dict(kind='synthetic',arm='raw',selection='macro_dice_unrounded',validation_sampler_seed=56,positive_weights=[1.,1.,1.],sources=sources())))
def make(c,resume=None,cls=NormalizationTrainer):
    random.seed(777);np.random.seed(777);torch.manual_seed(777)
    model=TinyModel();data=SyntheticData();fit,val=build_loaders(c,data,pin_memory=False)
    return cls(model,c,data.quality_contract,fit,val,'cpu',resume=resume)
def payload(c):
    folder=Path(c.save_dir)/'NORM_SYNTHETIC/CE_DiceLoss';pointer=read(folder/'resume.json')
    return torch.load(folder/pointer['last']['file'],map_location='cpu',weights_only=False),folder/'resume.json'
class TieTrainer(NormalizationTrainer):
    def _valid_epoch(self,ep):
        r=super()._valid_epoch(ep);r['macro_dice']=.5;r['F1']=ep/10;return r

class Checks(unittest.TestCase):
    def test_metric_order_and_empty_conventions(self):
        rr=[image_metrics(str(i),*v,i%2) for i,v in enumerate([(1,2,3),(500,3,5),(0,0,8),(0,0,0)])]
        first=summarize(rr)
        for order in ([3,1,0,2],[2,0,3,1]):self.assertEqual(first,summarize([rr[i] for i in order]))
        self.assertEqual(rr[-1]['dice'],1.)
        self.assertEqual(rr[-2]['dice'],0.)
        self.assertNotEqual(first['macro_dice'],round(first['macro_dice'],4))
    def test_channel_normalization_and_real_pairing(self):
        contract=load_frozen_contract(ROOT);names=list(contract.fit_names[:4])+list(contract.val_names[:4])
        images=[str(ROOT/'data/FIVES/train/Original'/n) for n in names];masks=[str(ROOT/'data/FIVES/train/Ground truth'/n) for n in names]
        base=Munch.fromDict(dict(clahe=False,quality_aug=False,size=512,study=dict(arm='raw')))
        normalized=copy.deepcopy(base);normalized.study.arm='imagenet'
        for mode in ('train','val'):
            raw=NormalizationFIVES(base,images,masks,contract,mode=mode);norm=NormalizationFIVES(normalized,images,masks,contract,mode=mode)
            # Partition-qualified labels: each mode is sampled only on its own members.
            indices=range(4) if mode=='train' else range(4,8)
            for i in indices:
                torch.manual_seed(100+i);a=raw[i];torch.manual_seed(100+i);b=norm[i]
                self.assertTrue(torch.equal(a['mask'],b['mask']));self.assertEqual(a['geometry'],b['geometry'])
                expected=(a['image']-a['image'].new_tensor([.485,.456,.406])[:,None,None])/a['image'].new_tensor([.229,.224,.225])[:,None,None]
                self.assertTrue(torch.equal(expected,b['image']))
    def test_fixed_validation_order(self):
        c=cfg('order');t=make(c)
        try:
            a=t._valid_epoch(1);b=t._valid_epoch(2)
            self.assertEqual(a['validation_order_sha256'],b['validation_order_sha256']);self.assertEqual(a['macro_dice'],b['macro_dice']);self.assertEqual(a['validation_per_image_json'],b['validation_per_image_json'])
        finally:t.writer.close();t.optimizer_counters.close();t.run_lock.close()
    def test_resume_and_macro_history(self):
        a=cfg('whole');b=cfg('part');make(a).train();make(b).train(stop_after_epoch=1)
        old,pointer=payload(b);t=make(b,resume=pointer);t.train();full,_=payload(a);resumed,_=payload(b)
        self.assertEqual(full['metrics_history'],resumed['metrics_history']);self.assertEqual(full['best_score'],resumed['best_score'])
        self.assertEqual(full['best_epoch'],resumed['best_epoch']);self.assertEqual(full['optimizer_step_counters'],resumed['optimizer_step_counters'])
        for k,v in full['state_dict'].items():self.assertTrue(torch.equal(v,resumed['state_dict'][k]))
        self.assertNotIn('best_f1',resumed);self.assertIn('macro Dice',resumed['selection'])
        broken=copy.deepcopy(resumed);broken['best_epoch']=99
        with self.assertRaises(ValueError):check_history(broken,b)
    def test_macro_tie_earliest_despite_increasing_F1(self):
        c=cfg('tie');make(c,cls=TieTrainer).train();state,_=payload(c)
        self.assertEqual(state['best_epoch'],1);self.assertEqual(state['best_score'],.5)
    def test_protected_run_and_implicit_overwrite_refused(self):
        c=cfg('guard');t=make(c);t.writer.close();t.optimizer_counters.close();t.run_lock.close()
        with self.assertRaises(FileExistsError):make(c)
        c.save_dir=str(ROOT/'runs/A_raw/seed23')
        with self.assertRaises(ValueError):make(c)

if __name__=='__main__':
    torch.set_num_threads(1);suite=unittest.defaultTestLoader.loadTestsFromTestCase(Checks)
    result=unittest.TextTestRunner(verbosity=2).run(suite);ART.mkdir(parents=True,exist_ok=True)
    record=dict(status='PASS' if result.wasSuccessful() else 'FAIL',tests_run=result.testsRun,failures=len(result.failures),errors=len(result.errors),fixture_root=str(CHECK_ROOT),real_training=False)
    (ART/'REGRESSION_CHECKS.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
    if not result.wasSuccessful():raise SystemExit(1)
