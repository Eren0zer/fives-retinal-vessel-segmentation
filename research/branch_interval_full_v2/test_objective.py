"""SCNP independent value/gradient checks plus frozen binary objectives."""
from pathlib import Path
import sys,json,argparse
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'benchmark'))
import numpy as np,torch
import torch.nn.functional as F
from research.branch_interval_full_v2.objective import scnp_logits,FullObjective
def main(output):
 torch.set_num_threads(2);torch.manual_seed(91);checks=[]
 z=torch.randn(2,1,9,11,dtype=torch.double,requires_grad=True);y=(torch.rand_like(z)>.6).double()
 actual=scnp_logits(z,y);reference=np.empty_like(z.detach().numpy())
 a=z.detach().numpy();g=y.numpy()
 for b in range(2):
  for yy in range(9):
   for xx in range(11):
    near=a[b,0,max(0,yy-1):yy+2,max(0,xx-1):xx+2]
    labels=g[b,0,max(0,yy-1):yy+2,max(0,xx-1):xx+2]
    values=near[labels==g[b,0,yy,xx]]
    reference[b,0,yy,xx]=values.min() if g[b,0,yy,xx] else values.max()
 assert np.allclose(actual.detach().numpy(),reference);checks.append('independent_same_class_neighborhood')
 v1=-F.max_pool2d(-(z*y+9999*(1-y)),3,1,1)
 v2=F.max_pool2d(z*(1-y)-9999*y,3,1,1)
 official=v1*y+v2*(1-y)
 assert torch.allclose(actual,official,atol=1e-12,rtol=0)
 ga=torch.autograd.grad(actual.square().sum(),z,retain_graph=True)[0]
 gb=torch.autograd.grad(official.square().sum(),z,retain_graph=True)[0]
 assert torch.allclose(ga,gb,atol=1e-12,rtol=0);checks.append('paper_algorithm_value_and_gradient')
 assert torch.autograd.gradcheck(lambda x:scnp_logits(x,y).square().sum(),z,fast_mode=True,atol=1e-5)
 checks.append('finite_difference_gradient')
 for label in (0.,1.):
  zz=torch.randn(1,1,7,7,requires_grad=True);yy=torch.full_like(zz,label)
  value=scnp_logits(zz,yy)
  assert torch.isfinite(value).all() and torch.isfinite(torch.autograd.grad(value.sum(),zz)[0]).all()
 checks.append('homogeneous_foreground_background_finite')
 assert torch.equal(scnp_logits(z,y,1),z);checks.append('window_one_identity')
 parts=FullObjective('scnp_joint')(z,y)
 from research.branch_interval_v1.objective import ExperimentalObjective
 core=ExperimentalObjective('baseline')
 assert torch.allclose(parts['total'],core(z,y)['base']+core(actual,y)['base'])
 checks.append('joint_CEDice_objective_matches_paper_definition')
 for h in (False,True):
  for k in range(4):
   az=z.flip(3) if h else z;ay=y.flip(3) if h else y
   assert torch.allclose(scnp_logits(az.rot90(k,(2,3)),ay.rot90(k,(2,3))),actual.flip(3).rot90(k,(2,3)) if h else actual.rot90(k,(2,3)))
 checks.append('eight_spatial_symmetries')
 result=dict(status='PASS',checks=checks,check_groups=len(checks),training_epochs=0,optimizer_steps=0)
 with output.open('x',encoding='utf-8') as f:json.dump(result,f,indent=2)
 print(json.dumps(result))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);main(p.parse_args().output)
