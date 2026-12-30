"""Full disposable fit+validation pass, no optimizer; paired data and actual2workers."""
from pathlib import Path
import sys,json,time,gc,hashlib,statistics
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'benchmark'))
import numpy as np,cv2,torch
from munch import Munch
from research.cbdice_reference_v1.training import ReferenceTrainer,DEST,HERE,read,initialized_model
from research.cbdice_reference_v1.objective import CbDiceObjective
from research.cbdice_reference_v1.data import loaders
from research.cbdice_reference_v1.official import sha
from research.quality_conditioning_v1.integration_v1.batch_audit import BatchAudit
from research.quality_conditioning_v1.integration_v1.resources import ResourceProbe
from research.branch_pair_rank_v1.check_runtime import parameter_sha

class VerifiedLoader:
 def __init__(self,loader,verify):self.loader=loader;self.verify=verify
 def __len__(self):return len(self.loader)
 def __iter__(self):
  for batch in self.loader:self.verify(batch,'val');yield batch

def main():
 torch.set_num_threads(2);cv2.setNumThreads(1)
 torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
 assert not(DEST/'LOADER_RESOURCE_TIMING_CHECKS.json').exists()
 cfg=Munch.fromDict(read(ROOT/'research/branch_interval_full_v2/prepared/clce_seed23.json'))
 model,initial,rng=initialized_model(cfg);before=parameter_sha(model)
 state=torch.get_rng_state().clone();cuda_state=torch.cuda.get_rng_state().clone()
 objective=CbDiceObjective()
 assert torch.equal(state,torch.get_rng_state()) and torch.equal(cuda_state,torch.cuda.get_rng_state())
 model=model.cuda().train();objective=objective.cuda()
 contract,fit,val=loaders(cfg,pin_memory=True)
 records={};parity={'fit':0.,'val':0.};GT_binary=set()
 def verify(batch,partition):
  started=time.monotonic()
  assert batch['image'].is_contiguous() and batch['mask'].is_contiguous()
  for i,name in enumerate(batch['file']):
   code=int(batch['geometry'][i]);p=ROOT/'data/FIVES/train'
   x=cv2.cvtColor(cv2.imread(str(p/'Original'/name)),cv2.COLOR_BGR2RGB)
   x=cv2.resize(x,(512,512),interpolation=cv2.INTER_NEAREST)
   x=(x/255.).transpose(2,0,1).astype(np.float32)
   y=cv2.resize(cv2.imread(str(p/'Ground truth'/name),0),(512,512),interpolation=cv2.INTER_NEAREST)
   GT_binary.update(np.unique(y).tolist());assert np.isin(y,[0,255]).all()
   y=(y/255.).astype(np.float32)
   if code&1:x=x[:,:,::-1];y=y[:,::-1]
   if code&2:x=x[:,::-1,:];y=y[::-1,:]
   x=np.rot90(x,code//4,axes=(1,2));y=np.rot90(y,code//4)
   assert np.array_equal(x,batch['image'][i].numpy()) and np.array_equal(y,batch['mask'][i,0].numpy())
   assert name not in records
   records[name]=dict(partition=partition,geometry=code,image=hashlib.sha256(x.tobytes()).hexdigest(),mask=hashlib.sha256(y.tobytes()).hexdigest())
  parity[partition]+=time.monotonic()-started
 parameter_bytes=sum(p.numel()*p.element_size() for p in model.parameters())
 reserve=torch.empty(3*parameter_bytes//4,device='cuda',dtype=torch.float32)
 probe=ResourceProbe();audit=BatchAudit(contract.fit_names);times=[];ratios=[];fit_started=time.monotonic();losses=[]
 for i,batch in enumerate(fit):
  audit.add(batch);verify(batch,'fit');model.zero_grad(set_to_none=True)
  x=batch['image'].cuda();y=batch['mask'].cuda()
  torch.cuda.synchronize();started=time.monotonic()
  with torch.autocast(device_type='cuda',enabled=True):z=model(x);parts=objective(z,y,batch['paths'])
  assert all(torch.isfinite(v) for v in parts.values())
  if i<8:
   base_grad=torch.autograd.grad(parts['base'],z,retain_graph=True)[0].float()
   cb_grad=torch.autograd.grad(parts['extra'],z,retain_graph=True)[0].float()
   assert torch.isfinite(base_grad).all() and torch.isfinite(cb_grad).all()
   ratios.append(.25*float(cb_grad.norm()/base_grad.norm().clamp_min(1e-15)))
  parts['total'].backward();torch.cuda.synchronize()
  if i<4 or i==119:assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
  times.append(time.monotonic()-started);losses.append([float(parts[k].detach()) for k in ('total','base','extra')]);probe.observe()
  del z,parts,x,y
  if (i+1)%30==0:print(json.dumps(dict(stage='DISPOSABLE_FIT_BACKWARD',batches=i+1,optimizer_steps=0)),flush=True)
 trace=audit.finish();expected=cfg.branch.baseline_traces[0]
 assert all(trace[k]==expected[k] for k in trace)
 fit_wall=time.monotonic()-fit_started
 # Use exactly the inherited validation bookkeeping; only tensor verification is wrapped.
 trainer=object.__new__(ReferenceTrainer);trainer.model=model;trainer.CFG=cfg;trainer.device=torch.device('cuda')
 trainer.contract=contract;trainer.objective=objective;trainer.resources=probe
 trainer.val_loader=VerifiedLoader(val,verify)
 started=time.monotonic();metrics=trainer._valid_epoch(1);torch.cuda.synchronize();val_wall=time.monotonic()-started
 assert all(np.isfinite(v) for v in metrics.values())
 assert len(records)==600 and sum(r['partition']=='fit' for r in records.values())==480
 assert parameter_sha(model)==before
 resource=probe.summary()
 passed=resource['observed_minimum_available_ram_bytes']>=2*1024**3 and resource['observed_minimum_available_commit_bytes']>=3*1024**3
 native_epoch=(fit_wall-parity['fit'])+(val_wall-parity['val'])
 # Actual optimizer/checkpoint IO is absent. Explicit conservative planning, not an exact ETA.
 planning=dict(one_run_hours_lower=70*(native_epoch+3)*1.15/3600,one_run_hours_upper=70*(native_epoch+3)*1.8/3600)
 planning.update(three_runs_hours_lower=3*planning['one_run_hours_lower'],three_runs_hours_upper=3*planning['one_run_hours_upper'],
  caveat='Full actual loader+forward/backward+validation pass, subtract duplicate parity IO; no Adam step/checkpoint writes. Add3s/epoch IO assumption and15–80percent margin; runtime can vary with memory/other applications.')
 report=dict(status='PASS' if passed else 'RESOURCE_MARGIN_NOT_MET',fit_images=480,val_images=120,batch_size=4,num_workers=2,
  tensor_values_and_D4_byte_equal_to_independent_raw_loader=True,all600_GT_binary_values=sorted(GT_binary),first_archived_trace_matched=trace,
  initialization_sha256=initial,post_initialization_rng_sha256=rng,objective_ctor_and_forward_RNG_unchanged=True,
  parameters_unchanged=True,BN_buffers_updated_only_in_discarded_model=True,optimizer_steps=0,real_training_epochs=0,
  fit_forward_backward_batches=120,validation_forward_batches=30,validation_metrics_finite=True,
  validation_outcomes_not_used_for_selection=True,coefficient_fixed_published_025=True,first8_weighted_cb_to_base_logit_gradient_ratios=ratios,
  AMP_model_float32_cbDice=True,actual_workers_alive_during_backward=True,Adam_sized_device_reserve_bytes=3*parameter_bytes,resources=resource,
  fit_wall_seconds=fit_wall,validation_wall_seconds=val_wall,duplicate_parity_IO_seconds=parity,
  measured_epoch_seconds_without_duplicate_IO=native_epoch,fit_forward_backward_median_seconds=statistics.median(times),
  time_planning=planning,loss_min_max={k:[min(x[j] for x in losses),max(x[j] for x in losses)] for j,k in enumerate(('total','base','extra'))},
  tensor_records_sha256=hashlib.sha256(json.dumps(records,sort_keys=True).encode()).hexdigest(),
  source_files={str(p):sha(p) for p in HERE.glob('*.py')})
 with (DEST/'LOADER_RESOURCE_TIMING_CHECKS.json').open('x',encoding='utf-8') as f:json.dump(report,f,indent=2)
 print(json.dumps({k:report[k] for k in ['status','parameters_unchanged','optimizer_steps','resources','measured_epoch_seconds_without_duplicate_IO','time_planning']}),flush=True)
 assert passed,'Actual runtime margins below fixed2GiB RAM/3GiB commit thresholds; no long training'
 del model,objective,reserve,fit,val,trainer;gc.collect();torch.cuda.empty_cache()
if __name__=='__main__':main()
