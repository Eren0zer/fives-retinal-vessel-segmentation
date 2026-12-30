"""Actual-data parity and disposable GPU backward; zero FIVES optimizer steps."""
from pathlib import Path
import sys,json,gc,time,statistics
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'benchmark'))
import numpy as np,torch,cv2
from munch import Munch
from research.interval_collar_v1.cache import CollarCache,CACHE,DEST,OLD,read,sha
from research.interval_collar_v1.objective import CollarObjective,pack_collars,ARMS
from research.interval_collar_v1.data import loaders
from research.branch_interval_v1.data import loaders as old_loaders
from research.branch_interval_full_v2.training import initialized_model
from research.branch_pair_rank_v1.check_runtime import parameter_sha
from research.quality_conditioning_v1.integration_v1.batch_audit import BatchAudit
from research.quality_conditioning_v1.integration_v1.resources import ResourceProbe,windows_memory_sample
import hashlib

def tensor_records(loader,fit_names,check=False):
 records={};audit=BatchAudit(fit_names) if loader.dataset.mode=='train' else None
 for batch in loader:
  if audit:audit.add(batch)
  if check:
   y=batch['mask'].reshape(-1);m=batch['paths']
   assert (y[m.paths.indices]>.5).all() and (y[m.background]<.5).all()
  for i,name in enumerate(batch['file']):
   assert name not in records
   records[name]=dict(image=hashlib.sha256(batch['image'][i].numpy().tobytes()).hexdigest(),
    mask=hashlib.sha256(batch['mask'][i].numpy().tobytes()).hexdigest(),geometry=int(batch['geometry'][i]))
 return records,audit.finish() if audit else None

def main():
 torch.set_num_threads(2);cv2.setNumThreads(1)
 torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
 cfg=Munch.fromDict(read(ROOT/'research/branch_interval_full_v2/prepared/clce_seed23.json'))
 contract,fit,val=old_loaders(cfg,OLD,pin_memory=False)
 before_fit,trace=tensor_records(fit,contract.fit_names);before_val,_=tensor_records(val,contract.fit_names)
 del fit,val;gc.collect()
 contract,fit,val=loaders(cfg,pin_memory=False)
 after_fit,newtrace=tensor_records(fit,contract.fit_names,True);after_val,_=tensor_records(val,contract.fit_names,True)
 assert before_fit==after_fit and before_val==after_val and trace==newtrace
 assert all(newtrace[k]==cfg.branch.baseline_traces[0][k] for k in newtrace)
 parity=dict(status='PASS',fit_images=480,validation_images=120,num_workers=2,
  all_images_and_masks_byte_identical=True,all_foreground_background_labels_checked=True,
  same_geometry_and_order=True,archived_first_epoch_trace_matched=True,trace=newtrace)
 with (DEST/'LOADER_CHECKS.json').open('x',encoding='utf-8') as f:json.dump(parity,f,indent=2)
 print(json.dumps(parity),flush=True)
 del fit,val;gc.collect()
 assert torch.cuda.is_available() and torch.cuda.mem_get_info()[0]>3*1024**3
 model,initial,rng=initialized_model(cfg);before=parameter_sha(model);model=model.cuda().train()
 cache=CollarCache();names=list(contract.fit_names[:32]);samples=[]
 for name in names:
  p=ROOT/'data/FIVES/train/Original'/name;q=ROOT/'data/FIVES/train/Ground truth'/name
  rgb=cv2.resize(cv2.cvtColor(cv2.imread(str(p)),cv2.COLOR_BGR2RGB),(512,512),interpolation=cv2.INTER_NEAREST)
  gt=cv2.resize(cv2.imread(str(q),0),(512,512),interpolation=cv2.INTER_NEAREST)>127
  pp,a=cache.get(name)
  samples.append((rgb.transpose(2,0,1).astype(np.float32)/255,gt.astype(np.float32),(pp,a['coords'],a['counts'])))
 ratios={arm:[] for arm in ARMS};torch.cuda.reset_peak_memory_stats();probe=ResourceProbe();losses=[]
 for start in range(0,32,4):
  chunk=samples[start:start+4];x=torch.from_numpy(np.stack([s[0] for s in chunk])).cuda();y=torch.from_numpy(np.stack([s[1] for s in chunk])[:,None]).cuda()
  metadata=pack_collars([s[2] for s in chunk],(4,512,512));paths=metadata.to('cuda')
  with torch.autocast(device_type='cuda',enabled=True):z=model(x)
  # Compare actual CUDA reduction values/logit gradients with CPU on the first batch.
  for arm in ARMS:
   criterion=CollarObjective(arm,.005).cuda()
   with torch.autocast(device_type='cuda',enabled=True):parts=criterion(z,y,paths)
   assert all(torch.isfinite(v) for v in parts.values())
   gb=torch.autograd.grad(parts['base'],z,retain_graph=True)[0].float()
   ge=torch.autograd.grad(parts['extra'],z,retain_graph=True)[0].float()
   assert torch.isfinite(gb).all() and torch.isfinite(ge).all()
   ratios[arm].append(float(ge.norm()/gb.norm().clamp_min(1e-15)))
   if start==0:
    zz=z.detach().float().cpu().requires_grad_(True)
    cpu=CollarObjective(arm,.005)(zz,y.cpu(),metadata)['extra']
    gpu=parts['extra'].detach().cpu()
    assert torch.allclose(cpu,gpu,atol=3e-6,rtol=1e-6),(cpu,gpu)
    cg=torch.autograd.grad(cpu,zz)[0]
    # Output gradients are cast to fp16 by AMP at z; compare after the same cast.
    assert torch.allclose(cg.half().float(),ge.cpu(),atol=1e-7,rtol=1e-4)
   losses.append(dict(arm=arm,batch=start//4,base=float(parts['base'].detach()),extra=float(parts['extra'].detach())))
   del parts,gb,ge
  del z;probe.observe()
 coefficient=.005
 assert all(coefficient*statistics.median(r)<=.5 and coefficient*max(r)<=1 for r in ratios.values()),'Initial common coefficient failed fit-only gradient guard; no auto revision'
 parameter_bytes=sum(p.numel()*p.element_size() for p in model.parameters())
 reserve=torch.empty(3*parameter_bytes//4,device='cuda',dtype=torch.float32)
 timings={}
 for arm in ARMS:
  criterion=CollarObjective(arm,coefficient).cuda();times=[]
  for rep in range(3):
   model.zero_grad(set_to_none=True);torch.cuda.synchronize();started=time.monotonic()
   with torch.autocast(device_type='cuda',enabled=True):z=model(x);parts=criterion(z,y,paths)
   parts['total'].backward();torch.cuda.synchronize()
   assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
   times.append(time.monotonic()-started);probe.observe();del parts,z
  timings[arm]=times
 assert parameter_sha(model)==before
 resources=probe.summary();memory=windows_memory_sample()
 assert memory['available_ram_bytes']>=2*1024**3 and memory['available_commit_bytes']>=3*1024**3
 report=dict(status='PASS',coefficient=coefficient,coefficient_changed=False,fit_images=names,
  fit_batches=8,arms=list(ARMS),validation_used_for_calibration=False,official_test_used=False,HRF_used=False,
  gradient_guard='initial common0.005; median weighted output-logit gradient ratio<=0.5 and maximum<=1,each arm',
  unweighted_extra_to_base_ratios=ratios,median_weighted_ratios={a:coefficient*statistics.median(r) for a,r in ratios.items()},
  maximum_weighted_ratios={a:coefficient*max(r) for a,r in ratios.items()},
  cpu_cuda_value_and_gradient_parity=True,parameters_unchanged=True,optimizer_steps=0,training_epochs=0,
  disposable_BN_buffers_only=True,full_AMP_forward_backward_passes=6,timed_forward_backward_seconds=timings,
  actual_Adam_sized_device_reserve_bytes=3*parameter_bytes,resources=resources,current_memory=memory,
  initialization_sha256=initial,post_initialization_rng_sha256=rng,losses=losses,
  source_files={str(p):sha(p) for p in Path(__file__).parent.glob('*.py')})
 with (DEST/'RESOURCE_CHECKS.json').open('x',encoding='utf-8') as f:json.dump(report,f,indent=2)
 effective=dict(status='FROZEN_BEFORE_NEW_TRAINING',coefficient=coefficient,window=8,rho=.25,radius=2,
  initial_plan_sha256=sha(ROOT/'artifacts/method_decision_v1_2026-11-29/EXPERIMENT_PLAN.json'),
  resource_check_sha256=sha(DEST/'RESOURCE_CHECKS.json'),training_started=False)
 with (DEST/'EFFECTIVE_PROTOCOL.json').open('x',encoding='utf-8') as f:json.dump(effective,f,indent=2)
 print(json.dumps({k:report[k] for k in ['status','coefficient','median_weighted_ratios','maximum_weighted_ratios','timed_forward_backward_seconds','optimizer_steps','parameters_unchanged']}),flush=True)
 del model,reserve,x,y,paths;gc.collect();torch.cuda.empty_cache()
if __name__=='__main__':main()
