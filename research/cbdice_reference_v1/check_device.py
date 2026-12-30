"""CPU vs CUDA official-core values/skeletons/gradients; synthetic logits only."""
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'benchmark'))
import torch
from research.cbdice_reference_v1.objective import CbDiceObjective
from research.cbdice_reference_v1.official import sha,cpu_exact_edt
DEST=ROOT/'artifacts/cbdice_reference_preparation_v1_2026-11-30'
def main():
 torch.set_num_threads(2);torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
 assert torch.cuda.is_available() and not(DEST/'DEVICE_CHECKS.json').exists()
 before=torch.get_rng_state().clone();cuda_before=torch.cuda.get_rng_state().clone()
 cpu=CbDiceObjective();gpu=CbDiceObjective().cuda()
 assert torch.equal(before,torch.get_rng_state()) and torch.equal(cuda_before,torch.cuda.get_rng_state())
 gen=torch.Generator().manual_seed(20261130);results=[]
 for size in (24,32,48):
  y=torch.zeros(2,1,size,size);y[0,0,4:size-4,7:11]=1;y[1,0,5:size-5,5:size-5]=1;y[1,0,9:size-9,9:size-9]=0
  pred=y.roll(2,dims=-1);z=(.6+torch.rand(y.shape,generator=gen)*2)*torch.where(pred>0,1,-1)
  xc=z.half().float().requires_grad_();xg=z.half().cuda().requires_grad_();yg=y.cuda()
  before=torch.get_rng_state().clone();cuda_before=torch.cuda.get_rng_state().clone()
  a=cpu(xc,y)
  with torch.autocast(device_type='cuda',enabled=True):b=gpu(xg,yg)
  assert torch.equal(before,torch.get_rng_state()) and torch.equal(cuda_before,torch.cuda.get_rng_state())
  gcpu=torch.autograd.grad(a['extra'],xc)[0];ggpu=torch.autograd.grad(b['extra'],xg)[0].float().cpu()
  error=float((gcpu.half().float()-ggpu).abs().max())
  assert error<=2e-6
  differences={k:abs(float(a[k].detach())-float(b[k].detach())) for k in a}
  assert max(differences.values())<=2e-6
  with torch.no_grad(),torch.autocast(device_type='cuda',enabled=False):
   s1=cpu.core.t_skeletonize(y);s2=gpu.core.t_skeletonize(yg).cpu()
   assert torch.equal(s1,s2)
   assert torch.equal(cpu_exact_edt(y[:,0]),cpu_exact_edt(yg[:,0]).cpu())
  results.append(dict(size=size,value_absolute_errors=differences,maximum_gradient_absolute_error=error,skeletons_identical=True,EDT_identical=True))
 report=dict(status='PASS',synthetic_batches=3,results=results,RNG_unchanged=True,AMP_logits_checked=True,
  runtime_original_float32_core_only=True,double_testing_shim_not_used=True,optimizer_steps=0,new_training_runs=0,
  source_files={str(p):sha(p) for p in [Path(__file__),ROOT/'research/cbdice_reference_v1/objective.py',ROOT/'research/cbdice_reference_v1/official.py']})
 with (DEST/'DEVICE_CHECKS.json').open('x',encoding='utf-8') as f:json.dump(report,f,indent=2)
 print(json.dumps({k:v for k,v in report.items() if k!='source_files'}),flush=True)
if __name__=='__main__':main()
