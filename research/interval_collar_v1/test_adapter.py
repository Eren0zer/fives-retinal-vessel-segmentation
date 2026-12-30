"""Two-arm synthetic transaction test. No FIVES optimizer step."""
from pathlib import Path
import sys,json,hashlib
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'benchmark'))
import numpy as np,torch
from torch.utils.data import Dataset,DataLoader,SubsetRandomSampler
from munch import Munch
from unittest.mock import patch
import research.interval_collar_v1.training as module
from research.interval_collar_v1.training import CollarTrainer
from research.interval_collar_v1.objective import CollarObjective,ARMS
from research.interval_collar_v1.data import collate
from research.interval_collar_v1.cache import DEST,sha
from research.branch_interval_full_v2.test_adapter import Closed
from research.quality_conditioning_v1.integration_v1.batch_audit import BatchAudit
from utils.training_state import canonical_config,object_hash
from utils.optimizer_counters import OptimizerCounters

class Toy(Dataset):
 mode='synthetic'
 def __len__(self):return 4
 def __getitem__(self,i):
  image=(torch.arange(432).reshape(3,12,12)%19).float()/19
  mask=torch.zeros(1,12,12);mask[:,6,2:10]=1
  fg=np.array([[6,x] for x in range(2,10)]);bg=np.array([[5,x] for x in range(2,10)])
  return dict(image=image,mask=mask,quality=torch.tensor([i%2,0,0],dtype=torch.float32),
   file=f'toy{i}.png',geometry=0,paths=([(fg,False)],bg,np.ones(8,dtype=np.int64)))

def main():
 torch.set_num_threads(2);output=DEST/'synthetic_adapter_v2';assert not output.exists();output.mkdir()
 for notice in (dict(path='notice',sha256='abc'),Munch(path='notice',sha256='abc')):
  cfg=Munch.fromDict(dict(branch=dict(execution_gate='notified_execution',sources={},arm=ARMS[0],coefficient=.005,window=8,rho=.25)))
  cfg.branch.notice=notice
  with patch.object(module,'verify_notice',return_value=dict(notice)),patch.object(module.Trainer,'__init__',return_value=None) as base,patch.object(module,'ResourceProbe',return_value=Closed()):
   CollarTrainer(torch.nn.Conv2d(3,1,1),cfg,Munch(fit_names=[]),None,None,'cpu');assert base.call_count==1
 sources={str(p):sha(p) for p in Path(__file__).parent.glob('*.py')}
 sources.update({str(p):sha(p) for p in [ROOT/'research/branch_interval_full_v2/training.py',ROOT/'research/branch_interval_v1/training.py']})
 def loader(seed):
  return DataLoader(Toy(),batch_size=2,sampler=SubsetRandomSampler(range(4),generator=torch.Generator().manual_seed(seed)),
   drop_last=True,num_workers=0,generator=torch.Generator().manual_seed(seed+1),collate_fn=collate)
 contract=Munch(fit_names=[f'toy{i}.png' for i in range(4)])
 results=[];initial=[];traces=[]
 for arm in ARMS:
  folder=output/arm;folder.mkdir()
  cfg=Munch.fromDict(dict(save_dir=str(folder),seed=23,epochs=1,save_period=1,val_per_epochs=1,amp=False,
   dataset={'type':'SYNTHETIC'},loss={'type':'BranchObjective'},threshold=.5,
   branch=dict(arm=arm,coefficient=.005,window=8,rho=.25,execution_gate='preparation_only',sources=sources)))
  torch.manual_seed(91);model=torch.nn.Conv2d(3,1,1);fit=loader(24);val=loader(56)
  initial.append(hashlib.sha256(b''.join(v.detach().numpy().tobytes() for v in model.state_dict().values())).hexdigest())
  try:CollarTrainer(model,cfg,contract,fit,val,'cpu')
  except ValueError as e:assert 'notice' in str(e).lower()
  else:raise AssertionError('Missing notice accepted')
  audit=BatchAudit(contract.fit_names)
  for batch in loader(24):audit.add(batch)
  cfg.branch.baseline_traces=[dict(epoch=1,**audit.finish())]
  trainer=object.__new__(CollarTrainer);trainer.CFG=cfg;trainer.device=torch.device('cpu');trainer.model=model
  trainer.train_loader=fit;trainer.val_loader=val;trainer.contract=contract;trainer.objective=CollarObjective(arm,.005)
  trainer.optimizer=torch.optim.Adam(model.parameters(),lr=1e-4,weight_decay=1e-5)
  trainer.lr_scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(trainer.optimizer,T_max=70)
  trainer.optimizer_counters=OptimizerCounters(trainer.optimizer,amp=False)
  trainer.checkpoint_dir=str(folder/'SYNTHETIC/BranchObjective');Path(trainer.checkpoint_dir).mkdir(parents=True)
  trainer.writer=Closed();trainer.run_lock=Closed();trainer.resources=Closed()
  trainer.config_binding=object_hash(canonical_config(cfg));trainer.best_f1=-1.;trainer.best_epoch=None
  trainer.metrics_history=[];trainer.last_epoch=0;trainer.resume_pointer=None
  identity=folder/'run_identity.json'
  with identity.open('x') as f:json.dump(dict(synthetic=True,config=canonical_config(cfg)),f)
  trainer.run_identity_sha256=sha(identity)
  result=trainer.train();counts=result['optimizer_totals']
  assert result['last_epoch']==1 and counts['attempts']==counts['successful_updates']==2 and counts['amp_skipped']==0
  pointer=json.loads((Path(trainer.checkpoint_dir)/'resume.json').read_text())
  for key,alias in [('last','checkpoint-epoch1.pth'),('best','checkpoint-best.pth')]:
   assert sha(Path(trainer.checkpoint_dir)/pointer[key]['file'])==pointer[key]['sha256']
   assert sha(Path(trainer.checkpoint_dir)/alias)==pointer[key]['sha256']
  assert (folder/'optimizer_steps.csv').is_file() and (folder/'val_metrics.csv').is_file()
  cfg.branch.coefficient+=1
  try:trainer._verify()
  except ValueError:pass
  else:raise AssertionError('Config mutation accepted')
  cfg.branch.coefficient-=1
  results.append(result);traces.append(result['traces'])
 assert len(set(initial))==1 and traces[0]==traces[1]
 report=dict(status='PASS',synthetic_arms=2,synthetic_optimizer_steps=4,synthetic_epochs_per_arm=1,
  real_FIVES_optimizer_steps=0,real_FIVES_training_epochs=0,notice_not_created=True,
  checks=['missing notice rejection','plain dict and Munch constructor',
   'matched initialization and draw/geometry traces','forward/backward/Adam/scheduler/validation',
   'attempts=success+skips','transactional commit','best/final and alias hashes','two CSV exports','config mutation rejected'],
  results=results,source_files=sources)
 with (DEST/'ADAPTER_CHECKS_v2.json').open('x',encoding='utf-8') as f:json.dump(report,f,indent=2)
 print(json.dumps({k:v for k,v in report.items() if k not in ('results','source_files')}))
if __name__=='__main__':main()
