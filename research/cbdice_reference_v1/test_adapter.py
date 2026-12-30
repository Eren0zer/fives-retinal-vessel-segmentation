"""Synthetic transaction and training-notice checks; no FIVES optimization."""
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'benchmark'))
import torch
from torch.utils.data import Dataset,DataLoader,SubsetRandomSampler
from munch import Munch
from unittest.mock import patch
from research.cbdice_reference_v1.training import ReferenceTrainer,DEST,HERE
import research.cbdice_reference_v1.training as module
from research.cbdice_reference_v1.objective import CbDiceObjective
from research.cbdice_reference_v1.data import collate
from research.cbdice_reference_v1.official import sha
from research.branch_interval_full_v2.test_adapter import Closed
from research.quality_conditioning_v1.integration_v1.batch_audit import BatchAudit
from utils.training_state import object_hash,canonical_config
from utils.optimizer_counters import OptimizerCounters
class Toy(Dataset):
 mode='synthetic'
 def __len__(self):return 4
 def __getitem__(self,i):
  x=(torch.arange(432).reshape(3,12,12)%19).float()/19
  y=torch.zeros(1,12,12);y[:,5:8,2:10]=1
  return dict(image=x,mask=y,quality=torch.tensor([i%2,0,0],dtype=torch.float32),file=f'toy{i}.png',geometry=0)
def main():
 torch.set_num_threads(2);output=DEST/'synthetic_adapter';assert not output.exists();output.mkdir(parents=True)
 for notice in (dict(path='n',sha256='h'),Munch(path='n',sha256='h')):
  cfg=Munch.fromDict(dict(branch=dict(execution_gate='notified_execution',sources={},coefficient=.25)))
  cfg.branch.notice=notice
  with patch.object(module,'verify_notice',return_value=dict(notice)),patch.object(module.Trainer,'__init__',return_value=None) as init,patch.object(module,'ResourceProbe',return_value=Closed()):
   ReferenceTrainer(torch.nn.Conv2d(3,1,1),cfg,Munch(fit_names=[]),None,None,'cpu');assert init.call_count==1
 sources={str(p):sha(p) for p in HERE.glob('*.py')}
 for p in (HERE/'vendor').rglob('*'):
  if p.is_file():sources[str(p)]=sha(p)
 def loader(seed):
  return DataLoader(Toy(),batch_size=2,sampler=SubsetRandomSampler(range(4),generator=torch.Generator().manual_seed(seed)),
   num_workers=0,drop_last=True,generator=torch.Generator().manual_seed(seed+1),collate_fn=collate)
 cfg=Munch.fromDict(dict(save_dir=str(output/'toy'),seed=23,epochs=1,save_period=1,val_per_epochs=1,amp=False,
  dataset=dict(type='SYNTHETIC'),loss=dict(type='BranchObjective'),threshold=.5,
  branch=dict(arm='cbdice_paper_reference',coefficient=.25,execution_gate='preparation_only',sources=sources)))
 contract=Munch(fit_names=[f'toy{i}.png' for i in range(4)]);model=torch.nn.Conv2d(3,1,1)
 try:ReferenceTrainer(model,cfg,contract,loader(24),loader(56),'cpu')
 except ValueError as e:assert 'notice' in str(e).lower()
 else:raise AssertionError('Missing long-run notice accepted')
 audit=BatchAudit(contract.fit_names)
 for batch in loader(24):audit.add(batch)
 cfg.branch.baseline_traces=[dict(epoch=1,**audit.finish())]
 t=object.__new__(ReferenceTrainer);t.CFG=cfg;t.device=torch.device('cpu');t.model=model
 t.train_loader=loader(24);t.val_loader=loader(56);t.contract=contract;t.objective=CbDiceObjective()
 t.optimizer=torch.optim.Adam(model.parameters(),lr=1e-4,weight_decay=1e-5)
 t.lr_scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(t.optimizer,T_max=70)
 t.optimizer_counters=OptimizerCounters(t.optimizer,amp=False)
 folder=Path(cfg.save_dir);folder.mkdir();t.checkpoint_dir=str(folder/'SYNTHETIC/BranchObjective');Path(t.checkpoint_dir).mkdir(parents=True)
 t.writer=Closed();t.run_lock=Closed();t.resources=Closed();t.config_binding=object_hash(canonical_config(cfg))
 t.best_f1=-1.;t.best_epoch=None;t.metrics_history=[];t.last_epoch=0;t.resume_pointer=None
 with (folder/'run_identity.json').open('x',encoding='utf-8') as f:json.dump(dict(synthetic=True,config=canonical_config(cfg)),f)
 t.run_identity_sha256=sha(folder/'run_identity.json')
 result=t.train();totals=result['optimizer_totals']
 assert result['last_epoch']==1 and totals['attempts']==totals['successful_updates']==2 and totals['amp_skipped']==0
 cp=Path(t.checkpoint_dir);pointer=json.loads((cp/'resume.json').read_text(encoding='utf-8'))
 for key,alias in [('best','checkpoint-best.pth'),('last','checkpoint-epoch1.pth')]:
  assert sha(cp/pointer[key]['file'])==pointer[key]['sha256']==sha(cp/alias)
 for p in ('optimizer_steps.csv','val_metrics.csv'):assert (folder/p).is_file()
 cfg.branch.coefficient=.3
 try:t._verify()
 except ValueError:pass
 else:raise AssertionError('Changed runtime config accepted')
 cfg.branch.coefficient=.25
 try:CbDiceObjective(.3)
 except ValueError:pass
 else:raise AssertionError('Unfixed published weight accepted')
 report=dict(status='PASS',synthetic_optimizer_steps=2,synthetic_epochs=1,real_FIVES_optimizer_steps=0,
  real_FIVES_training_epochs=0,notice_not_created=True,
  checks=['missing notice rejected','dict and Munch positive notice construction','fixed published weights enforced',
   'forward/backward/Adam/scheduler/validation integration','archived draw/geometry pairing',
   'transactional epoch commit','best/final/alias hashes','two CSV exports','runtime config mutation rejected'],
  result=result,source_files=sources)
 with (DEST/'ADAPTER_CHECKS.json').open('x',encoding='utf-8') as f:json.dump(report,f,indent=2)
 print(json.dumps({k:v for k,v in report.items() if k not in ('source_files','result')}),flush=True)
if __name__=='__main__':main()
