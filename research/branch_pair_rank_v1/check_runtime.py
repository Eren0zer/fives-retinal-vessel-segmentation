"""Real loader parity and fit-only gradient/resource checks; no optimizer step."""
from pathlib import Path
import sys,json,hashlib,gc,time,statistics,copy
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'benchmark'))
import numpy as np,torch,cv2
from munch import Munch
from research.branch_pair_rank_v1.cache import PairCache,sha,read
from research.branch_pair_rank_v1.data import loaders
from research.branch_pair_rank_v1.objective import PairObjective,pack_pairs
from research.branch_interval_v1.data import loaders as old_loaders
from research.branch_interval_full_v2.training import initialized_model
from research.quality_conditioning_v1.integration_v1.batch_audit import BatchAudit
from research.quality_conditioning_v1.integration_v1.resources import ResourceProbe,windows_memory_sample
HERE=Path(__file__).resolve().parent
DEST=ROOT/'artifacts/branch_pair_rank_preparation_v1_2026-11-29'

def parameter_sha(model):
 h=hashlib.sha256()
 for k,p in model.named_parameters():h.update(k.encode());h.update(p.detach().cpu().contiguous().numpy().tobytes())
 return h.hexdigest()

def tensor_records(loader,fit_names,verify_pairs=False):
 records={};audit=BatchAudit(fit_names) if loader.dataset.mode=='train' else None
 for batch in loader:
  if audit:audit.add(batch)
  if verify_pairs:
   y=batch['mask'].reshape(-1);pairs=batch['paths']
   assert (y[pairs.positive]>.5).all() and (y[pairs.negative]<.5).all()
  for i,name in enumerate(batch['file']):
   assert name not in records
   records[name]=dict(image=hashlib.sha256(batch['image'][i].numpy().tobytes()).hexdigest(),mask=hashlib.sha256(batch['mask'][i].numpy().tobytes()).hexdigest(),geometry=int(batch['geometry'][i]))
 return records,audit.finish() if audit else None

def main():
 torch.set_num_threads(2);cv2.setNumThreads(1)
 cfg=Munch.fromDict(read(ROOT/'research/branch_interval_full_v2/prepared/clce_seed23.json'))
 contract,fit,val=old_loaders(cfg,ROOT/'artifacts/branch_interval_preparation_v1_2026-11-27/path_cache',pin_memory=False)
 before_fit,trace=tensor_records(fit,contract.fit_names);before_val,_=tensor_records(val,contract.fit_names)
 del fit,val;gc.collect()
 contract,fit,val=loaders(cfg,pin_memory=False)
 after_fit,newtrace=tensor_records(fit,contract.fit_names,True);after_val,_=tensor_records(val,contract.fit_names,True)
 assert before_fit==after_fit and before_val==after_val and trace==newtrace
 anchor=next(x for x in read(ROOT/'research/branch_interval_full_v2/prepared/BASELINE_BINDING.json') if x['seed']==23)
 assert all(newtrace[k]==anchor['traces'][0][k] for k in newtrace)
 parity=dict(status='PASS',fit_images=480,validation_images=120,all_image_and_mask_tensors_byte_identical=True,all_pair_labels_checked=True,geometry_and_order_identical=True,archived_first_epoch_trace_matched=True,trace=newtrace,num_workers=2)
 with (DEST/'LOADER_CHECKS.json').open('x',encoding='utf-8') as f:json.dump(parity,f,indent=2)
 del fit,val;gc.collect()
 assert torch.cuda.is_available() and torch.cuda.mem_get_info()[0]>3*1024**3
 model,initial,rng=initialized_model(cfg);before=parameter_sha(model);model=model.cuda().train()
 cache=PairCache();names=list(contract.fit_names[:32]);samples=[]
 for name in names:
  p=ROOT/'data/FIVES/train/Original'/name;q=ROOT/'data/FIVES/train/Ground truth'/name
  rgb=cv2.resize(cv2.cvtColor(cv2.imread(str(p)),cv2.COLOR_BGR2RGB),(512,512),interpolation=cv2.INTER_NEAREST)
  gt=cv2.resize(cv2.imread(str(q),0),(512,512),interpolation=cv2.INTER_NEAREST)>127
  samples.append((rgb.transpose(2,0,1).astype(np.float32)/255,gt.astype(np.float32),cache.get(name)))
 criterion=PairObjective(1.).cuda();ratios=[];sums=[]
 torch.cuda.reset_peak_memory_stats();probe=ResourceProbe()
 for start in range(0,32,4):
  chunk=samples[start:start+4];x=torch.from_numpy(np.stack([x[0] for x in chunk])).cuda();y=torch.from_numpy(np.stack([x[1] for x in chunk])[:,None]).cuda()
  paths=pack_pairs([x[2] for x in chunk],(4,512,512)).to('cuda')
  with torch.autocast(device_type='cuda',enabled=True):z=model(x);parts=criterion(z,y,paths)
  gb=torch.autograd.grad(parts['base'],z,retain_graph=True)[0].float();ge=torch.autograd.grad(parts['extra'],z)[0].float()
  assert torch.isfinite(gb).all() and torch.isfinite(ge).all()
  ratios.append(float(ge.norm()/gb.norm().clamp_min(1e-15)));sums.append(float(ge.sum()))
  probe.observe();del parts,z,gb,ge
 grid=read(HERE/'PLAN.json')['coefficient_grid']
 eligible=[c for c in grid if c*statistics.median(ratios)<=.5 and c*max(ratios)<=1]
 assert eligible,'No prespecified coefficient meets fit-gradient guards'
 coefficient=max(eligible);criterion=PairObjective(coefficient).cuda()
 # Allocate the Adam/momentum/temp-size reserve during full backward, not only estimate it.
 parameter_bytes=sum(p.numel()*p.element_size() for p in model.parameters())
 reserve=torch.empty(3*parameter_bytes//4,device='cuda',dtype=torch.float32)
 times=[]
 for rep in range(3):
  model.zero_grad(set_to_none=True);torch.cuda.synchronize();t=time.monotonic()
  with torch.autocast(device_type='cuda',enabled=True):z=model(x);parts=criterion(z,y,paths)
  parts['total'].backward();torch.cuda.synchronize()
  assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
  times.append(time.monotonic()-t);probe.observe();del parts,z
 assert parameter_sha(model)==before
 resources=probe.summary();memory=windows_memory_sample()
 assert memory['available_ram_bytes']>=2*1024**3 and memory['available_commit_bytes']>=3*1024**3
 result=dict(status='PASS',coefficient=coefficient,fit_images=names,fit_batches=8,validation_used_for_calibration=False,official_test_used=False,
  gradient_rule='largest prespecified coefficient with median ratio<=0.5,max<=1',unweighted_extra_to_base_ratios=ratios,
  median_weighted_ratio=coefficient*statistics.median(ratios),maximum_weighted_ratio=coefficient*max(ratios),extra_logit_gradient_sums_under_AMP=sums,
  parameters_unchanged=True,BN_running_buffers_expected_to_update_only_in_disposable_probe=True,optimizer_steps=0,training_epochs=0,
  full_forward_backward_passes=3,timed_forward_backward_seconds=times,Adam_sized_device_reserve_bytes=3*parameter_bytes,
  resources=resources,current_memory=memory,initialization_sha256=initial,post_initialization_rng_sha256=rng,
  source_files={str(p):sha(p) for p in HERE.glob('*.py')})
 with (DEST/'RESOURCE_CHECKS.json').open('x',encoding='utf-8') as f:json.dump(result,f,indent=2)
 plan=read(HERE/'PLAN.json');plan.update(status='EFFECTIVE_AFTER_FIT_ONLY_CALIBRATION_BEFORE_NEW_TRAINING',coefficient=coefficient,
  initial_plan_sha256=sha(HERE/'PLAN.json'),calibration_sha256=sha(DEST/'RESOURCE_CHECKS.json'))
 with (HERE/'PLAN_EFFECTIVE.json').open('x',encoding='utf-8') as f:json.dump(plan,f,indent=2,ensure_ascii=False)
 print(json.dumps({k:result[k] for k in ['status','coefficient','median_weighted_ratio','maximum_weighted_ratio','optimizer_steps','training_epochs','timed_forward_backward_seconds','parameters_unchanged']}))
 del model,reserve,x,y,paths;gc.collect();torch.cuda.empty_cache()
if __name__=='__main__':main()
