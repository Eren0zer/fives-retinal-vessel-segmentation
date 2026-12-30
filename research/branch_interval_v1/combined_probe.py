"""Worst observed metadata batch with real Windows workers and GPU;no updates."""
from pathlib import Path
import sys,json,argparse,time,hashlib
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'benchmark'))
def main(output):
 import torch,numpy as np,gc
 from munch import Munch
 from research.branch_interval_v1.cache import read,sha
 from research.branch_interval_v1.data import loaders
 from research.branch_interval_v1.objective import ExperimentalObjective
 from research.quality_conditioning_v1.architecture_validation_v1.model import QualityUnetPlusPlus
 from research.quality_conditioning_v1.integration_v1.resources import windows_memory_sample
 from research.quality_conditioning_v1.integration_v1.batch_audit import BatchAudit
 out=ROOT/'artifacts/branch_interval_preparation_v1_2026-11-27'
 previous=read(out/'LOADER_CHECKS_v1.json');worst=previous['branch']['fit']['worst_padded_metadata_batch']
 assert not output.exists() and previous['status']=='PASS'
 cfg=Munch.fromDict(read(ROOT/'research/quality_conditioning_v1/architecture_validation_v1/configs/full_A2_seed23.json'))
 torch.set_num_threads(2);torch.manual_seed(23);torch.cuda.manual_seed_all(23)
 model=QualityUnetPlusPlus('A2');init=cfg.quality.initialization;assert sha(init.path)==init.sha256
 model.model.encoder.load_state_dict(torch.load(init.path,map_location='cpu',weights_only=True),strict=True)
 model=model.cuda().train()
 # Reserve tensors for2 Adam moments + one transient parameter-sized allocation.
 reserves=[torch.empty_like(p) for p in model.parameters() for _ in range(3)]
 reserved_bytes=sum(p.numel()*p.element_size() for p in reserves)
 contract,fit,val=loaders(cfg,out/'path_cache')
 criterion=ExperimentalObjective('branch_interval',coefficient=.005).cuda()
 audit=BatchAudit(contract.fit_names);mem=[];measured=None
 torch.cuda.reset_peak_memory_stats()
 for batch in fit:
  audit.add(batch);mem.append(windows_memory_sample())
  if batch['file']==worst['files']:
   assert batch['geometry'].tolist()==worst['geometry']
   paths=batch['paths'].to('cuda');x=batch['image'].cuda();y=batch['mask'].cuda()
   torch.cuda.synchronize();started=time.monotonic()
   with torch.autocast(device_type='cuda',enabled=True):parts=criterion(model(x),y,paths)
   parts['total'].backward();torch.cuda.synchronize()
   assert torch.isfinite(parts['total']) and all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
   measured=dict(files=batch['file'],geometry=batch['geometry'].tolist(),padded_entries=paths.indices.numel(),
      forward_backward_seconds=time.monotonic()-started,loss=float(parts['total']))
   mem.append(windows_memory_sample())
   del paths,x,y,parts
 assert measured is not None
 trace=audit.finish()
 assert all(trace[k]==previous['branch']['fit'][k] for k in trace)
 peak=torch.cuda.max_memory_allocated();total=torch.cuda.get_device_properties(0).total_memory
 available_ram=min(x['available_ram_bytes'] for x in mem);available_commit=min(x['available_commit_bytes'] for x in mem)
 result=dict(status='PASS' if peak+.75*1024**3<total else 'MEMORY_REVIEW',
    training_epochs=0,optimizer_steps=0,model_forward_backward_passes=1,fit_loader_read_passes=1,
    num_workers=2,fit_draws=480,trace_match=True,measured_batch=measured,
    peak_cuda_allocated_bytes=peak,simulated_optimizer_and_temporary_bytes=reserved_bytes,
    minimum_available_ram_bytes=available_ram,minimum_available_commit_bytes=available_commit,
    memory_advisory=available_ram<3*1024**3 or available_commit<5*1024**3,
    sources={str(Path(__file__)):sha(__file__),str(ROOT/'research/branch_interval_v1/data.py'):sha(ROOT/'research/branch_interval_v1/data.py')},
    limitations='Worst padded batch observed in one paired epoch;future different grouping may be larger. Adam reserve tensors are not a real optimizer step.')
 with output.open('x',encoding='utf-8') as f:json.dump(result,f,indent=2)
 print(json.dumps(result))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);main(p.parse_args().output)
