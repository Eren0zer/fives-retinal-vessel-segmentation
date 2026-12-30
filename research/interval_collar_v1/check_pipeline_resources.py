"""Disposable AMP backward while actual two-worker loader stays alive; no optimization."""
from pathlib import Path
import sys,json,gc,time
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'benchmark'))
import torch,cv2
from munch import Munch
from research.interval_collar_v1.cache import DEST,read,sha
from research.interval_collar_v1.data import loaders
from research.interval_collar_v1.objective import CollarObjective,ARMS
from research.branch_interval_full_v2.training import initialized_model
from research.branch_pair_rank_v1.check_runtime import parameter_sha
from research.quality_conditioning_v1.integration_v1.resources import ResourceProbe,windows_memory_sample
def main(report_name='PIPELINE_RESOURCE_CHECKS.json'):
 torch.set_num_threads(2);cv2.setNumThreads(1)
 torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
 cfg=Munch.fromDict(read(ROOT/'research/branch_interval_full_v2/prepared/clce_seed23.json'))
 model,initial,rng=initialized_model(cfg);before=parameter_sha(model);model=model.cuda().train()
 contract,fit,val=loaders(cfg,pin_memory=True)
 parameter_bytes=sum(p.numel()*p.element_size() for p in model.parameters())
 reserve=torch.empty(3*parameter_bytes//4,device='cuda',dtype=torch.float32)
 probe=ResourceProbe();timings=[];sampled=[];iterator=iter(fit)
 try:
  for i in range(8):
   t=time.monotonic();batch=next(iterator);sampled.extend(batch['file'])
   x=batch['image'].to('cuda');y=batch['mask'].to('cuda');paths=batch['paths'].to('cuda')
   for arm in ARMS:
    model.zero_grad(set_to_none=True);criterion=CollarObjective(arm,.005).cuda()
    with torch.autocast(device_type='cuda',enabled=True):parts=criterion(model(x),y,paths)
    assert all(torch.isfinite(v) for v in parts.values());parts['total'].backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    probe.observe();del parts
   torch.cuda.synchronize();timings.append(time.monotonic()-t)
   del x,y,paths,batch
  resources=probe.summary()
  assert parameter_sha(model)==before
  passes=resources['observed_minimum_available_ram_bytes']>=2*1024**3 and resources['observed_minimum_available_commit_bytes']>=3*1024**3
  report=dict(status='PASS' if passes else 'RESOURCE_MARGIN_NOT_MET',num_workers=2,pin_memory=True,fit_images=sampled,
   fit_batches=8,AMP_full_backwards=16,arms=list(ARMS),parameters_unchanged=True,optimizer_steps=0,training_epochs=0,
   real_workers_alive_during_GPU_backward=True,spawn_safe_entry=Path(sys.argv[0]).name=='pipeline_probe_entry.py',resources=resources,
   timing_seconds_includes_loader_and_two_full_backwards=timings,actual_Adam_sized_device_reserve_bytes=3*parameter_bytes,
   initialization_sha256=initial,post_initialization_rng_sha256=rng,official_test=False,HRF=False,
   source_files={str(Path(__file__)):sha(__file__)})
  with (DEST/report_name).open('x',encoding='utf-8') as f:json.dump(report,f,indent=2)
  print(json.dumps({k:v for k,v in report.items() if k not in ('fit_images','source_files')}),flush=True)
  assert passes,'Actual two-worker/GPU pipeline does not meet frozen RAM/commit guard; no long training allowed'
 finally:
  del iterator,fit,val,model,reserve;gc.collect();torch.cuda.empty_cache()
if __name__=='__main__':main()
