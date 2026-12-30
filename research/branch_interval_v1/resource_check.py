"""Bounded fit-batch forward/backward checks; no optimizer, no epochs."""
from pathlib import Path
import sys,json,hashlib,time,gc,statistics,csv
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'benchmark'))
import numpy as np,cv2,torch
from research.branch_interval_v1.objective import from_masks,ExperimentalObjective
from research.quality_conditioning_v1.architecture_validation_v1.model import QualityUnetPlusPlus
from research.quality_conditioning_v1.prototype_v1.metadata import load_frozen_contract
torch.set_num_threads(2);cv2.setNumThreads(1)
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def require(c,t):
 if not c:raise RuntimeError(t)
def param_sha(model):
 h=hashlib.sha256()
 for k,p in model.named_parameters():
  h.update(k.encode());h.update(p.detach().cpu().contiguous().numpy().tobytes())
 return h.hexdigest()
def main(output):
 require(not output.exists(),'Fresh resource output required')
 plan=read(Path(__file__).with_name('PLAN_EFFECTIVE_v2.json'))
 require(plan['short_checks']['optimizer_steps']==0,'Optimizer prohibition differs')
 cpu=read(Path(__file__).with_name('CPU_CHECKS_v2.json'));require(cpu['status']=='PASS','CPU checks not passed')
 previous=read(ROOT/'artifacts/branch_interval_diagnostic_v1_2026-11-27/PLAN.json')
 protected=dict(previous['protected_before'])
 for p in [Path(__file__),Path(__file__).with_name('objective.py'),Path(__file__).with_name('test_objective.py'),Path(__file__).with_name('PLAN_EFFECTIVE_v2.json')]:
  protected[str(p)]=sha(p)
 for p,s in protected.items():require(sha(p)==s,'Protected source/checkpoint differs:'+p)
 require(torch.cuda.is_available(),'CUDA unavailable')
 free,total=torch.cuda.mem_get_info()
 require(free>=3*1024**3,'At least3GB free CUDA memory required')
 contract=load_frozen_contract(ROOT)
 names=list(contract.fit_names[:4])
 require(len(names)==4 and not(set(names)&set(contract.val_names)),'Fit-only batch membership differs')
 images=[];targets=[];input_hashes={}
 with (ROOT/'data/splits/A_raw_seed23_split55/dataset_order.csv').open(encoding='utf-8-sig') as stream:
  frozen_images={r['file']:r for r in csv.DictReader(stream)}
 for n in names:
  pi=ROOT/'data/FIVES/train/Original'/n;pg=ROOT/'data/FIVES/train/Ground truth'/n
  input_hashes[str(pi)]=sha(pi);input_hashes[str(pg)]=sha(pg)
  require(input_hashes[str(pi)]==frozen_images[n]['image_sha256'] and input_hashes[str(pg)]==frozen_images[n]['mask_sha256'],'Frozen fit image/GT changed')
  bgr=cv2.imread(str(pi),1);gt=cv2.imread(str(pg),0)
  rgb=cv2.resize(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB),(512,512),interpolation=cv2.INTER_NEAREST)
  images.append(rgb.transpose(2,0,1).astype(np.float32)/255)
  targets.append((cv2.resize(gt,(512,512),interpolation=cv2.INTER_NEAREST)>127).astype(np.float32))
 x=torch.from_numpy(np.stack(images)).cuda()
 y=torch.from_numpy(np.stack(targets)[:,None]).cuda()
 t=time.monotonic();paths=from_masks(np.stack(targets)).to('cuda');graph_seconds=time.monotonic()-t
 config=read(ROOT/'research/quality_conditioning_v1/architecture_validation_v1/configs/full_A2_seed23.json')
 init=config['quality']['initialization'];require(sha(init['path'])==init['sha256'],'Offline encoder snapshot changed')
 protected[init['path']]=init['sha256']
 records=[]
 for arm in ('baseline','clce','branch_point','branch_interval'):
  torch.manual_seed(23);torch.cuda.manual_seed_all(23)
  model=QualityUnetPlusPlus('A2')
  weights=torch.load(init['path'],map_location='cpu',weights_only=True)
  model.model.encoder.load_state_dict(weights,strict=True);del weights
  before=param_sha(model);model=model.cuda().train()
  criterion=ExperimentalObjective(arm,coefficient=plan['arms'][arm]['coefficient']).cuda()
  bytes_parameters=sum(p.numel()*p.element_size() for p in model.parameters())
  torch.cuda.reset_peak_memory_stats()
  elapsed=[];first=None
  for rep in range(3):
   model.zero_grad(set_to_none=True)
   torch.cuda.synchronize();started=time.monotonic()
   with torch.autocast(device_type='cuda',enabled=True):
    logits=model(x);parts=criterion(logits,y,paths)
   if rep==0:
    base_grad=torch.autograd.grad(parts['base'],logits,retain_graph=True)[0].float()
    if arm=='baseline':extra_norm=0.
    else:
     extra_grad=torch.autograd.grad(parts['extra'],logits,retain_graph=True)[0].float()
     require(torch.isfinite(extra_grad).all(),'Nonfinite extra gradient')
     extra_norm=float(extra_grad.norm())
    first=dict(base_loss=float(parts['base']),extra_loss=float(parts['extra']),
       total_loss=float(parts['total']),base_logit_gradient_norm=float(base_grad.norm()),
       unweighted_extra_logit_gradient_norm=extra_norm,
       weighted_extra_to_base_logit_gradient_ratio=criterion.coefficient*extra_norm/max(1e-15,float(base_grad.norm())))
    del base_grad
    if arm!='baseline':del extra_grad
   parts['total'].backward()
   require(all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()),'Nonfinite parameter gradient')
   require(any(p.grad is not None and p.grad.abs().sum()>0 for p in model.parameters()),'All parameter gradients zero')
   torch.cuda.synchronize()
   if rep>0:elapsed.append(time.monotonic()-started)
   del parts,logits
  peak=int(torch.cuda.max_memory_allocated())
  reserve=3*bytes_parameters
  parameters_unchanged=param_sha(model)==before
  require(parameters_unchanged,'Parameters updated without optimizer')
  safe=peak+reserve+int(.75*1024**3)<total
  records.append(dict(arm=arm,coefficient=criterion.coefficient,**first,
      parameter_count=sum(p.numel() for p in model.parameters()),initialization_sha256=before,
      parameters_unchanged=parameters_unchanged,forward_backward_seconds=elapsed,
      median_forward_backward_seconds=statistics.median(elapsed),peak_allocated_cuda_bytes=peak,
      estimated_Adam_states_and_temporary_reserve_bytes=reserve,
      total_device_bytes=total,resource_margin_pass=safe))
  del model,criterion
  gc.collect();torch.cuda.empty_cache()
 require(len({r['initialization_sha256'] for r in records})==1,'Arms do not share initialization')
 require(max(r['base_loss'] for r in records)-min(r['base_loss'] for r in records)<1e-6,'Base forward losses differ')
 for p,s in {**protected,**input_hashes}.items():require(sha(p)==s,'Protected input changed during short check:'+p)
 status='PASS' if all(r['resource_margin_pass'] for r in records) else 'MEMORY_MARGIN_REVIEW'
 result=dict(status=status,training_epochs=0,optimizer_steps=0,real_fit_images=names,validation_used=False,
   arms=records,forward_backward_passes=12,warmup_passes=4,timed_passes=8,
   CPU_graph_build_seconds=graph_seconds,canonical_path_count=int(paths.lengths.numel()),
   checkpoint_files_modified=False,protected_file_count=len(protected)+len(input_hashes),
   runtime=dict(torch=torch.__version__,numpy=np.__version__,cuda=torch.version.cuda,
       GPU=torch.cuda.get_device_name(0),free_device_bytes_before=free),
   source_files={str(p):sha(p) for p in [Path(__file__),Path(__file__).with_name('objective.py'),
       Path(__file__).with_name('test_objective.py'),Path(__file__).with_name('PLAN_EFFECTIVE_v2.json')]},
   limitations=['One fixed fit batch,not worst-case whole-fit graph size',
       'No optimizer state allocated;Adam reserve is an estimate',
       'No real training-throughput or end-to-end duration estimate',
       'No performance gain or generalization measured'])
 with output.open('x',encoding='utf-8') as f:json.dump(result,f,indent=2)
 print(json.dumps(result))
if __name__=='__main__':
 import argparse
 parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True)
 main(parser.parse_args().output)
