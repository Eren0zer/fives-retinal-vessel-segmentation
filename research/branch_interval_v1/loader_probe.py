"""Full frozen-loader replay only: no model, no optimizer, no training."""
from pathlib import Path
import sys,json,time,hashlib,argparse
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'benchmark'))
def main(cache,output):
 import gc
 import torch,numpy as np
 from munch import Munch
 from research.branch_interval_v1.data import loaders
 from research.quality_conditioning_v1.integration_v1.data_adapter import frozen_loaders
 from research.quality_conditioning_v1.integration_v1.resources import windows_memory_sample
 from research.quality_conditioning_v1.integration_v1.batch_audit import BatchAudit
 from research.branch_interval_v1.cache import sha,read
 cfg=Munch.fromDict(read(ROOT/'research/quality_conditioning_v1/architecture_validation_v1/configs/full_A2_seed23.json'))
 if output.exists():raise ValueError('Fresh output required')
 def run(which):
  if which=='original':contract,fit,val=frozen_loaders(cfg)
  else:contract,fit,val=loaders(cfg,cache)
  result={};mem=[]
  for partition,loader,names in [('fit',fit,contract.fit_names),('val',val,contract.val_names)]:
   audit=BatchAudit(names);fingerprint=hashlib.sha256();t=time.monotonic()
   maximum={'entries':0};batches=0
   for batch in loader:
    audit.add(batch);batches+=1
    fingerprint.update(batch['image'].numpy().tobytes());fingerprint.update(batch['mask'].numpy().tobytes())
    if which=='branch':
     paths=batch['paths'];flat=batch['mask'].reshape(-1)
     if paths.indices.numel() and not torch.all(flat[paths.indices]==1):raise RuntimeError('Path coordinates not in augmented GT')
     if paths.indices.numel()>maximum['entries']:
      maximum=dict(entries=paths.indices.numel(),shape=list(paths.indices.shape),files=list(batch['file']),
        geometry=batch['geometry'].tolist(),path_bytes=paths.indices.numel()*paths.indices.element_size())
    mem.append(windows_memory_sample())
   trace=audit.finish()
   result[partition]=dict(**trace,batches=batches,data_sha256=fingerprint.hexdigest(),
      elapsed_seconds=time.monotonic()-t,worst_padded_metadata_batch=maximum)
  result['memory']=dict(minimum_available_ram_bytes=min(x['available_ram_bytes'] for x in mem),
      minimum_available_commit_bytes=min(x['available_commit_bytes'] for x in mem),
      peak_parent_working_set_bytes=max(x['parent_peak_working_set_bytes'] for x in mem),
      observation='System availability sampled after batches includes workers;parent peak is process lifetime.')
  del fit,val;gc.collect()
  return result
 original=run('original');branch=run('branch')
 for partition in ('fit','val'):
  for key in ('draw_order_sha256','geometry_sha256','draws','batches','data_sha256'):
   if original[partition][key]!=branch[partition][key]:raise RuntimeError('Frozen loader mismatch:'+partition+'/'+key)
 available=branch['memory']
 result=dict(status='PASS',training_epochs=0,optimizer_steps=0,num_workers=2,batch=4,
  original=original,branch=branch,image_mask_order_geometry_match=True,path_in_GT_every_batch=True,
  memory_advisory=available['minimum_available_ram_bytes']<3*1024**3 or available['minimum_available_commit_bytes']<5*1024**3,
  sources={str(Path(__file__)):sha(__file__),str(ROOT/'research/branch_interval_v1/data.py'):sha(ROOT/'research/branch_interval_v1/data.py')},
  limitations='One full fit+validation loader replay at current system load,not a guarantee for15 epochs. No GPU model/optimizer memory here.')
 with output.open('x',encoding='utf-8') as f:json.dump(result,f,indent=2)
 print(json.dumps({k:v for k,v in result.items() if k not in ('original','branch','sources')}))
 print(json.dumps(dict(branch_fit=branch['fit'],branch_val=branch['val'],memory=branch['memory'])))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--cache',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
 args=p.parse_args();main(args.cache,args.output)
