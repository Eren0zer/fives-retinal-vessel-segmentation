"""Synthetic CPU integration only; no FIVES optimization or long-run notice."""
from pathlib import Path
import sys,json,hashlib,copy,argparse
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'benchmark'))
import torch
from torch.utils.data import Dataset,DataLoader,SubsetRandomSampler
from munch import Munch
from research.branch_interval_full_v2.training import FullTrainer as BranchTrainer,verify_notice
from research.branch_interval_v1.training import legacy_metrics
from research.quality_conditioning_v1.integration_v1.batch_audit import BatchAudit
from research.branch_interval_v1.data import collate
from research.branch_interval_v1.cache import sha
from research.branch_interval_full_v2.objective import FullObjective as ExperimentalObjective
from research.branch_interval_diagnostic_v1.diagnose import masks_to_paths
from utils.training_state import canonical_config,object_hash
from utils.optimizer_counters import OptimizerCounters

class Toy(Dataset):
 mode='synthetic'
 def __len__(self):return 4
 def __getitem__(self,i):
  image=(torch.arange(3*12*12).reshape(3,12,12)%19).float()/19
  mask=torch.zeros(1,12,12);mask[:,6,2:10]=1
  return dict(image=image,mask=mask,quality=torch.tensor([i%2,0,0],dtype=torch.float32),
    file=f'toy{i}.png',geometry=0,paths=masks_to_paths(mask[0].numpy().astype(bool))[2])
class Closed:
 def close(self):pass
 def flush(self):pass
 def observe(self):pass
 def summary(self):return {'synthetic':True}

def main(output):
 assert not output.exists();output.mkdir(parents=True)
 sources={str(p):sha(p) for p in [Path(__file__),ROOT/'research/branch_interval_full_v2/training.py',ROOT/'research/branch_interval_full_v2/objective.py',ROOT/'research/branch_interval_v1/training.py',ROOT/'research/branch_interval_v1/objective.py',ROOT/'research/branch_interval_v1/data.py',ROOT/'research/branch_interval_v1/endpoints.py']}
 # Check undefined-case handling plus exact equality on ordinary legacy batches.
 from utils.metrics import get_metrics
 z=torch.linspace(-2,2,288).reshape(2,1,12,12)
 y=(z>0).float()
 assert legacy_metrics(z,y)==get_metrics(z,y,threshold=.5)
 assert legacy_metrics(torch.full_like(z,-10),y)['F1']==0
 assert legacy_metrics(-z,y)['F1']==0
 # Runtime assignment produces a plain dict even under a nested Munch.
 from unittest.mock import patch
 from research.branch_interval_full_v2 import training as full_module
 for runtime_notice in (dict(path='notice.json',sha256='abc'),Munch(path='notice.json',sha256='abc')):
  prepared=Munch.fromDict(dict(branch=dict(execution_gate='notified_execution',sources={},arm='clce',coefficient=1.)))
  prepared.branch.notice=runtime_notice
  with patch.object(full_module,'verify_notice',return_value=dict(runtime_notice)),patch.object(full_module.Trainer,'__init__',return_value=None) as base_init,patch.object(full_module,'ResourceProbe',return_value=Closed()):
   full_module.FullTrainer(torch.nn.Conv2d(3,1,1),prepared,Munch(fit_names=[]),None,None,'cpu')
   assert base_init.call_count==1
 dataset=Toy()
 def loader(seed):
  return DataLoader(dataset,batch_size=2,sampler=SubsetRandomSampler(list(range(4)),generator=torch.Generator().manual_seed(seed)),
    drop_last=True,num_workers=0,generator=torch.Generator().manual_seed(seed+1),collate_fn=collate)
 results=[];traces=[];initial=[]
 for arm in ('clce','scnp_joint','branch_point','branch_interval'):
  folder=output/arm;folder.mkdir()
  cfg=Munch.fromDict(dict(save_dir=str(folder),seed=23,epochs=1,save_period=1,val_per_epochs=1,amp=False,
    dataset={'type':'SYNTHETIC'},loss={'type':'BranchObjective'},threshold=.5,
    branch=dict(arm=arm,coefficient=0 if arm=='baseline' else 1 if arm in ('clce','scnp_joint') else .005,
      execution_gate='preparation_only',sources=sources)))
  torch.manual_seed(12);model=torch.nn.Conv2d(3,1,1)
  initial.append(hashlib.sha256(b''.join(v.detach().numpy().tobytes() for v in model.state_dict().values())).hexdigest())
  fit=loader(24);val=loader(56)
  audit=BatchAudit([f'toy{i}.png' for i in range(4)])
  for batch in loader(24):audit.add(batch)
  cfg.branch.baseline_traces=[dict(epoch=1,**audit.finish())]
  # Verify constructor rejects a missing notice before it could claim a run.
  try:BranchTrainer(model,cfg,Munch(fit_names=[f'toy{i}.png' for i in range(4)]),fit,val,'cpu')
  except ValueError as e:assert 'notice' in str(e).lower()
  else:raise AssertionError('Missing notice accepted')
  trainer=object.__new__(BranchTrainer)
  trainer.CFG=cfg;trainer.device=torch.device('cpu');trainer.model=model
  trainer.train_loader=fit;trainer.val_loader=val;trainer.contract=Munch(fit_names=[f'toy{i}.png' for i in range(4)])
  trainer.objective=ExperimentalObjective(arm,coefficient=cfg.branch.coefficient)
  trainer.optimizer=torch.optim.Adam(model.parameters(),lr=1e-4,weight_decay=1e-5)
  trainer.lr_scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(trainer.optimizer,T_max=70)
  trainer.optimizer_counters=OptimizerCounters(trainer.optimizer,amp=False)
  trainer.checkpoint_dir=str(folder/'SYNTHETIC/BranchObjective');Path(trainer.checkpoint_dir).mkdir(parents=True)
  trainer.writer=Closed();trainer.run_lock=Closed();trainer.resources=Closed()
  trainer.config_binding=object_hash(canonical_config(cfg));trainer.best_f1=-1.;trainer.best_epoch=None
  trainer.metrics_history=[];trainer.last_epoch=0;trainer.resume_pointer=None
  identity=folder/'run_identity.json'
  with identity.open('x') as f:json.dump({'synthetic':True,'config':canonical_config(cfg)},f)
  trainer.run_identity_sha256=sha(identity)
  result=trainer.train()
  assert result['last_epoch']==1 and result['best_epoch']==1
  totals=result['optimizer_totals'];assert totals['attempts']==2 and totals['successful_updates']+totals['amp_skipped']==2
  pointer=json.loads((Path(trainer.checkpoint_dir)/'resume.json').read_text())
  last=Path(trainer.checkpoint_dir)/pointer['last']['file'];assert sha(last)==pointer['last']['sha256']
  state=torch.load(last,map_location='cpu',weights_only=False)
  assert state['epoch']==1 and len(state['metrics_history'])==1
  assert sha(Path(trainer.checkpoint_dir)/'checkpoint-best.pth')==pointer['best']['sha256']
  assert (folder/'optimizer_steps.csv').is_file() and (folder/'val_metrics.csv').is_file()
  original_coefficient=cfg.branch.coefficient
  cfg.branch.coefficient+=1
  try:trainer._verify()
  except ValueError:pass
  else:raise AssertionError('Modified config accepted')
  cfg.branch.coefficient=original_coefficient
  traces.append(result['traces']);results.append(dict(arm=arm,**result))
 assert len(set(initial))==1 and all(x==traces[0] for x in traces)
 for p,s in sources.items():assert sha(p)==s
 report=dict(status='PASS',synthetic_arms=4,synthetic_optimizer_steps=8,synthetic_epochs_per_arm=1,
   real_FIVES_training_epochs=0,real_FIVES_optimizer_steps=0,notice_not_created=True,
   checks=['missing-notice constructor rejected','runtime config mutation rejected','four-arm initialization pairing',
    'four-arm draw/geometry pairing','forward/loss/backward/Adam/scheduler/validation integration',
    'attempts=success+skips','transactional epoch commit','best/last checkpoint hashes',
    'optimizer_steps.csv and val_metrics.csv exports'],
   source_files=sources,results=results)
 with (output/'RESULTS.json').open('x',encoding='utf-8') as f:json.dump(report,f,indent=2)
 print(json.dumps({k:v for k,v in report.items() if k not in ('source_files','results')}))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);main(p.parse_args().output)
