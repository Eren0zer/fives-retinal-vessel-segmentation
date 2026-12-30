"""Synthetic integration: constructor gates, optimizer counters and transactional commit."""
from pathlib import Path
import sys,json,hashlib
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'benchmark'))
import torch
from torch.utils.data import Dataset,DataLoader,SubsetRandomSampler
from munch import Munch
from unittest.mock import patch
from research.branch_pair_rank_v1.training import PairTrainer
import research.branch_pair_rank_v1.training as module
from research.branch_pair_rank_v1.objective import PairObjective
from research.branch_pair_rank_v1.data import collate
from research.branch_interval_full_v2.test_adapter import Closed
from research.quality_conditioning_v1.integration_v1.batch_audit import BatchAudit
from utils.training_state import object_hash,canonical_config
from utils.optimizer_counters import OptimizerCounters
from research.branch_pair_rank_v1.cache import sha
import numpy as np
HERE=Path(__file__).resolve().parent
DEST=ROOT/'artifacts/branch_pair_rank_preparation_v1_2026-11-29/synthetic_adapter'
class Toy(Dataset):
 mode='synthetic'
 def __len__(self):return 4
 def __getitem__(self,i):
  image=(torch.arange(432).reshape(3,12,12)%19).float()/19
  mask=torch.zeros(1,12,12);mask[:,6,2:10]=1
  fg=np.array([[6,x] for x in range(2,10)]);bg=np.array([[5,x] for x in range(2,10)])
  return dict(image=image,mask=mask,quality=torch.tensor([i%2,0,0],dtype=torch.float32),file=f'toy{i}.png',geometry=0,paths=[(fg,bg,False)])

def main():
 torch.set_num_threads(2);assert not DEST.exists();DEST.mkdir()
 for notice in (dict(path='n',sha256='h'),Munch(path='n',sha256='h')):
  cfg=Munch.fromDict(dict(branch=dict(execution_gate='notified_execution',sources={},coefficient=.005,rho=.25,margin=1.)))
  cfg.branch.notice=notice
  with patch.object(module,'verify_notice',return_value=dict(notice)),patch.object(module.Trainer,'__init__',return_value=None) as base,patch.object(module,'ResourceProbe',return_value=Closed()):
   PairTrainer(torch.nn.Conv2d(3,1,1),cfg,Munch(fit_names=[]),None,None,'cpu');assert base.call_count==1
 sources={str(p):sha(p) for p in [Path(__file__),HERE/'objective.py',HERE/'data.py',HERE/'training.py',ROOT/'research/branch_interval_full_v2/training.py',ROOT/'research/branch_interval_v1/training.py']}
 cfg=Munch.fromDict(dict(save_dir=str(DEST/'toy'),seed=23,epochs=1,save_period=1,val_per_epochs=1,amp=False,dataset={'type':'SYNTHETIC'},loss={'type':'BranchObjective'},threshold=.5,
  branch=dict(arm='pair_rank',coefficient=.005,rho=.25,margin=1.,execution_gate='preparation_only',sources=sources)))
 def loader(seed):return DataLoader(Toy(),batch_size=2,sampler=SubsetRandomSampler(range(4),generator=torch.Generator().manual_seed(seed)),drop_last=True,num_workers=0,generator=torch.Generator().manual_seed(seed+1),collate_fn=collate)
 model=torch.nn.Conv2d(3,1,1);fit=loader(24);val=loader(56);contract=Munch(fit_names=[f'toy{i}.png' for i in range(4)])
 try:PairTrainer(model,cfg,contract,fit,val,'cpu')
 except ValueError as e:assert 'notice' in str(e).lower()
 else:raise AssertionError('Missing notice accepted')
 audit=BatchAudit(contract.fit_names)
 for batch in loader(24):audit.add(batch)
 cfg.branch.baseline_traces=[dict(epoch=1,**audit.finish())]
 trainer=object.__new__(PairTrainer);trainer.CFG=cfg;trainer.device=torch.device('cpu');trainer.model=model;trainer.train_loader=fit;trainer.val_loader=val;trainer.contract=contract
 trainer.objective=PairObjective(.005);trainer.optimizer=torch.optim.Adam(model.parameters(),lr=1e-4,weight_decay=1e-5)
 trainer.lr_scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(trainer.optimizer,T_max=70);trainer.optimizer_counters=OptimizerCounters(trainer.optimizer,amp=False)
 trainer.checkpoint_dir=str(DEST/'toy/SYNTHETIC/BranchObjective');Path(trainer.checkpoint_dir).mkdir(parents=True)
 trainer.writer=Closed();trainer.run_lock=Closed();trainer.resources=Closed();trainer.config_binding=object_hash(canonical_config(cfg))
 trainer.best_f1=-1.;trainer.best_epoch=None;trainer.metrics_history=[];trainer.last_epoch=0;trainer.resume_pointer=None
 identity=DEST/'toy/run_identity.json'
 with identity.open('x',encoding='utf-8') as f:json.dump(dict(synthetic=True,config=canonical_config(cfg)),f)
 trainer.run_identity_sha256=sha(identity)
 result=trainer.train();assert result['last_epoch']==1 and result['optimizer_totals']['attempts']==2 and result['optimizer_totals']['successful_updates']==2
 pointer=json.loads((Path(trainer.checkpoint_dir)/'resume.json').read_text())
 for key,alias in [('last','checkpoint-epoch1.pth'),('best','checkpoint-best.pth')]:
  assert sha(Path(trainer.checkpoint_dir)/pointer[key]['file'])==pointer[key]['sha256']
  if (Path(trainer.checkpoint_dir)/alias).exists():assert sha(Path(trainer.checkpoint_dir)/alias)==pointer[key]['sha256']
 assert (DEST/'toy/val_metrics.csv').is_file() and (DEST/'toy/optimizer_steps.csv').is_file()
 cfg.branch.coefficient+=.01
 try:trainer._verify()
 except ValueError:pass
 else:raise AssertionError('Runtime config mutation accepted')
 output=dict(status='PASS',real_FIVES_epochs=0,real_FIVES_optimizer_steps=0,synthetic_optimizer_steps=2,synthetic_epochs=1,
  checks=['missing-notice constructor rejection','plain dict and Munch notice positive constructor','paired metadata forward/backward/Adam/validation','inherited archived trace comparison','transactional epoch commit/checkpoint hashes','CSV exports','runtime source/config integrity guard'],result=result,source_files=sources)
 with (DEST.parent/'ADAPTER_CHECKS.json').open('x',encoding='utf-8') as f:json.dump(output,f,indent=2)
 print(json.dumps({k:v for k,v in output.items() if k not in ('result','source_files')}))
if __name__=='__main__':main()
