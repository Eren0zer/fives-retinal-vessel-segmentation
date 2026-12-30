"""Numerical, geometry and offset-invariance checks independent of real fitting."""
from pathlib import Path
import sys,json,math
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'benchmark'))
import numpy as np,torch
from research.branch_pair_rank_v1.objective import PairObjective,pack_pairs,paired_risk,transform_pairs
from research.branch_pair_rank_v1.cache import nearest_background
from research.branch_interval_v1.objective import ExperimentalObjective
HERE=Path(__file__).resolve().parent

def main():
 torch.set_num_threads(2)
 p1=np.array([[5,i] for i in range(1,9)]);n1=np.array([[4,i] for i in range(1,9)])
 p2=np.array([[8,i] for i in range(2,5)]);n2=np.repeat([[7,3]],len(p2),axis=0)
 paths=pack_pairs([[(p1,n1,False),(p2,n2,False)],[(p2,n2,False)]],(2,12,12))
 z=torch.sin(torch.arange(288,dtype=torch.float64)*.37).reshape(2,1,12,12).requires_grad_()
 expected=[]
 for owner,rr in enumerate([[(p1,n1),(p2,n2)],[(p2,n2)]]):
  branches=[]
  for p,n in rr:
   e=np.logaddexp(0,1+z.detach().numpy()[owner,0,n[:,0],n[:,1]]-z.detach().numpy()[owner,0,p[:,0],p[:,1]])
   k=math.ceil(.25*len(e));branches.append(float(np.sort(e)[-k:].mean()))
  expected.append(np.mean(branches))
 value=paired_risk(z,paths)
 assert abs(float(value)-np.mean(expected))<1e-12
 grad=torch.autograd.grad(value,z)[0]
 assert abs(float(grad.sum()))<1e-12
 for shift in (-100.,-.7,0.,2.,100.):assert abs(float(paired_risk(z+shift,paths))-float(value))<1e-12
 errors=[]
 for index in [0,49,61,64,67,98,199,244]:
  plus=z.detach().clone();minus=z.detach().clone();plus.reshape(-1)[index]+=1e-5;minus.reshape(-1)[index]-=1e-5
  numeric=(float(paired_risk(plus,paths))-float(paired_risk(minus,paths)))/2e-5
  errors.append(abs(numeric-float(grad.reshape(-1)[index])))
 assert max(errors)<1e-8
 # Same positive logit, competing background: the proposed risk must distinguish.
 a=torch.zeros(1,1,12,12);b=a.clone();b[0,0,4,1:9]=2
 pa=pack_pairs([[(p1,n1,False)]],(1,12,12))
 assert paired_risk(b,pa)>paired_risk(a,pa)
 assert not torch.allclose(paired_risk(z,paths),paired_risk(z,paths,kind='paired_bce'))
 empty=pack_pairs([[],[]],(2,12,12));zero=paired_risk(z,empty)
 assert float(zero)==0 and torch.count_nonzero(torch.autograd.grad(zero,z)[0])==0
 y=torch.zeros(2,1,12,12,dtype=torch.float64)
 for owner,pp in [(0,p1),(0,p2),(1,p2)]:y[owner,0,pp[:,0],pp[:,1]]=1
 assert torch.equal(PairObjective(0)(z,y)['total'],ExperimentalObjective('baseline')(z,y)['total'])
 assert torch.isfinite(PairObjective(.005)(z,y,paths)['total'])
 # All16 frozen augmentation codes must keep both pair labels and exact values.
 yy=y[0,0].numpy();zz=z.detach()[0,0].numpy()
 initial=float(paired_risk(z[:1],pack_pairs([[(p1,n1,False),(p2,n2,False)]],(1,12,12))))
 for horizontal in (False,True):
  for vertical in (False,True):
   for rotation in range(4):
    mask=yy.copy();logit=zz.copy()
    if horizontal:mask=np.flip(mask,axis=1);logit=np.flip(logit,axis=1)
    if vertical:mask=np.flip(mask,axis=0);logit=np.flip(logit,axis=0)
    mask=np.rot90(mask,rotation).copy();logit=np.rot90(logit,rotation).copy()
    transformed=transform_pairs([(p1,n1,False),(p2,n2,False)],12,12,horizontal,vertical,rotation)
    packed=pack_pairs([transformed],(1,12,12))
    zz2=torch.from_numpy(logit)[None,None];yy2=torch.from_numpy(mask)[None,None]
    assert abs(float(paired_risk(zz2,packed))-initial)<1e-12
    assert torch.isfinite(PairObjective(.005)(zz2,yy2,packed)['total'])
 gt=np.zeros((12,12),bool);gt[4:9,2:10]=1
 bg=nearest_background(gt,np.array([[6,4],[7,8]]));assert not gt[bg[:,0],bg[:,1]].any()
 # Brute-force Euclidean distance verifies pairing rather than calling EDT twice.
 coords=np.array([[6,4],[7,8]]);available=np.argwhere(~gt)
 for p,n in zip(coords,bg):assert np.sum((n-p)**2)==np.min(np.sum((available-p)**2,axis=1))
 assert nearest_background(np.ones((2,2),bool),np.array([[0,0]])) is None
 extreme=torch.linspace(-1000,1000,288).reshape(2,1,12,12).requires_grad_();risk=paired_risk(extreme,paths)
 assert torch.isfinite(risk) and torch.isfinite(torch.autograd.grad(risk,extreme)[0]).all()
 result=dict(status='PASS',real_optimizer_steps=0,real_epochs=0,geometry_codes=16,maximum_finite_difference_error=max(errors),
  checks=['independent NumPy per-branch/per-image TopK formula','finite-difference gradient','extra-loss common-offset invariance','extra-loss total-logit-gradient sums to zero','background-sensitive ordering','distinct from independent paired BCE','empty paths differentiable zero','lambda0 legacy equality','16 paired-geometry codes and class labels','brute-force nearest-background distance','no-background case','extreme logits finite'])
 with (HERE/'CPU_CHECKS.json').open('x',encoding='utf-8') as f:json.dump(result,f,indent=2)
 print(json.dumps(result))
if __name__=='__main__':main()
