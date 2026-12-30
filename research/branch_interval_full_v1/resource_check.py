"""SCNP joint GPU check;no optimizer or real training."""
from pathlib import Path
import sys,json,time,argparse
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'benchmark'))
def main(output):
 import torch,numpy as np,cv2
 from research.branch_interval_full_v1.objective import FullObjective
 from research.quality_conditioning_v1.architecture_validation_v1.model import QualityUnetPlusPlus
 from research.quality_conditioning_v1.prototype_v1.metadata import load_frozen_contract
 from research.branch_interval_v1.cache import read,sha
 torch.set_num_threads(2)
 cfg=read(ROOT/'research/quality_conditioning_v1/architecture_validation_v1/configs/full_A2_seed23.json')
 init=cfg['quality']['initialization'];assert sha(init['path'])==init['sha256']
 names=load_frozen_contract(ROOT).fit_names[:4];xx=[];yy=[]
 for n in names:
  bgr=cv2.imread(str(ROOT/'data/FIVES/train/Original'/n),1);gt=cv2.imread(str(ROOT/'data/FIVES/train/Ground truth'/n),0)
  xx.append(cv2.resize(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB),(512,512),interpolation=cv2.INTER_NEAREST).transpose(2,0,1).astype(np.float32)/255)
  yy.append((cv2.resize(gt,(512,512),interpolation=cv2.INTER_NEAREST)>127).astype(np.float32))
 torch.manual_seed(23);model=QualityUnetPlusPlus('A2')
 model.model.encoder.load_state_dict(torch.load(init['path'],map_location='cpu',weights_only=True),strict=True)
 model=model.cuda().train();x=torch.from_numpy(np.stack(xx)).cuda();y=torch.from_numpy(np.stack(yy)[:,None]).cuda()
 criterion=FullObjective('scnp_joint').cuda();torch.cuda.reset_peak_memory_stats();timings=[]
 for repeat in range(3):
  model.zero_grad(set_to_none=True);torch.cuda.synchronize();started=time.monotonic()
  with torch.autocast(device_type='cuda',enabled=True):parts=criterion(model(x),y)
  parts['total'].backward();torch.cuda.synchronize()
  assert torch.isfinite(parts['total']) and all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
  if repeat:timings.append(time.monotonic()-started)
 peak=torch.cuda.max_memory_allocated();reserve=3*sum(p.numel()*p.element_size() for p in model.parameters())
 assert peak+reserve+.75*1024**3<torch.cuda.get_device_properties(0).total_memory
 result=dict(status='PASS',fit_images=list(names),real_training_epochs=0,optimizer_steps=0,
  forward_backward_passes=3,peak_cuda_allocated_bytes=peak,parameter_reserve_bytes=reserve,
  timed_forward_backward_seconds=timings,total_loss=float(parts['total'].detach()),
  source_files={str(Path(__file__)):sha(__file__),str(ROOT/'research/branch_interval_full_v1/objective.py'):sha(ROOT/'research/branch_interval_full_v1/objective.py')})
 with output.open('x',encoding='utf-8') as f:json.dump(result,f,indent=2)
 print(json.dumps(result),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);main(p.parse_args().output)
