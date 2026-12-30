"""Independent weights/formula, finite differences, topology and EDT tests; no training."""
from pathlib import Path
import sys,json,time
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'benchmark'))
import numpy as np,torch,cv2
from scipy import ndimage as ndi
from scipy.special import expit
from skimage.measure import euler_number
from research.cbdice_reference_v1.official import load_official,cpu_exact_edt,sha
from research.cbdice_reference_v1.objective import CbDiceObjective
HERE=Path(__file__).resolve().parent;DEST=ROOT/'artifacts/cbdice_reference_preparation_v1_2026-11-30'

def weights(mask,skel,prob=None):
 mask=np.asarray(mask,dtype=np.float32);skel=np.asarray(skel,dtype=np.float32)
 dist=np.stack([ndi.distance_transform_edt(a).astype(np.float32) for a in mask])
 radius=dist*skel;D=np.zeros_like(dist);R=np.zeros_like(dist)
 for i in range(len(mask)):
  maximum=max(float(radius[i].max()),1.)
  D[i]=np.minimum(dist[i],maximum)/maximum;R[i]=radius[i]/maximum
 inv=(1.+1e-7)/(R+1e-7);inv[skel==0]=0
 if prob is None:return D*mask,R*mask,inv*skel
 return D*prob,R*prob,inv*skel*prob

def oracle(z,y,topology):
 p=expit(z[:,0]);gt=(y[:,0]>0).astype(np.float32);hard=(p>.5).astype(np.float32)
 with torch.no_grad():
  sg=topology(torch.tensor(gt[:,None])).numpy()[:,0]
  sp=topology(torch.tensor(hard[:,None])).numpy()[:,0]
 vl,slvl,sl=weights(gt,sg);vp,spvp,spweight=weights(hard,sp,p)
 def combined(A,B,C):return np.where((A!=0)&(B==0),A*C,B*C)
 precision=((spweight*vl).sum()+.001)/(combined(spvp,slvl,spweight).sum()+.001)
 sensitivity=((sl*vp).sum()+.001)/(combined(slvl,spvp,sl).sum()+.001)
 return 1-2*precision*sensitivity/(precision+sensitivity)

def main():
 started=time.monotonic();torch.set_num_threads(2);cv2.setNumThreads(1);DEST.mkdir(parents=True,exist_ok=True)
 assert not (DEST/'MATH_CHECKS.json').exists()
 official,T,_=load_official();top=T(probabilistic=False,simple_point_detection='EulerCharacteristic')
 criterion=CbDiceObjective()
 masks=[]
 a=np.zeros((24,24),np.float32);a[6:17,7:14]=1;masks.append(a)
 b=np.zeros_like(a);b[4:19,4:19]=1;b[8:15,8:15]=0;masks.append(b)
 c=np.zeros_like(a);c[3:20,6]=1;c[14,6:20]=1;masks.append(c)
 masks.extend([np.zeros_like(a),np.ones_like(a)])
 # Independent exact2D EDT on non-full masks, plus no batch-axis mixing.
 stacked=torch.from_numpy(np.stack(masks));distance=cpu_exact_edt(stacked).numpy()
 assert all(np.array_equal(distance[i],ndi.distance_transform_edt(masks[i])) for i in range(5))
 for i in range(4):
  alt=cv2.distanceTransform(masks[i].astype(np.uint8),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
  assert np.max(np.abs(distance[i]-alt))<1e-5
 small=np.zeros((5,7),np.float32);small[1:4,1:6]=1;zeros=np.argwhere(small==0)
 got=cpu_exact_edt(torch.tensor(small)[None]).numpy()[0]
 for row,col in np.argwhere(small):
  assert abs(got[row,col]-np.sqrt(((zeros-[row,col])**2).sum(1).min()))<1e-12
 # Topology, subset, and deterministic no-RNG behavior of the pinned primitive.
 topology_cases=[]
 for i,g in enumerate(masks[:4]):
  before=torch.get_rng_state().clone()
  sk=top(torch.tensor(g)[None,None]).numpy()[0,0]
  assert torch.equal(before,torch.get_rng_state()) and np.isin(sk,[0,1]).all() and not ((sk>0)&(g==0)).any()
  comp_gt=ndi.label(g,np.ones((3,3)))[1];comp_sk=ndi.label(sk,np.ones((3,3)))[1]
  assert comp_gt==comp_sk and euler_number(g,connectivity=2)==euler_number(sk,connectivity=2)
  topology_cases.append(dict(case=i,components=int(comp_gt),Euler=int(euler_number(g,connectivity=2)),GT_pixels=int(g.sum()),skeleton_pixels=int(sk.sum())))
 rng=np.random.default_rng(20261130);reports=[]
 for i in range(5):
  y=np.stack([masks[i],masks[(i+1)%5]])[:,None]
  pred=np.roll(y,2,axis=-1);pred[:,:,:,2]=1
  values=rng.uniform(.6,2.2,size=y.shape)*np.where(pred>0,1,-1)
  z=torch.tensor(values,dtype=torch.float64,requires_grad=True);target=torch.tensor(y,dtype=torch.float64)
  before=torch.get_rng_state().clone();parts=criterion(z,target)
  assert torch.equal(before,torch.get_rng_state()) and all(torch.isfinite(v) for v in parts.values())
  expected=oracle(values,y,top)
  assert abs(float(parts['extra'].detach())-expected)<2e-7,(i,float(parts['extra']),expected)
  gradient=torch.autograd.grad(parts['extra'],z)[0].detach().numpy();errors=[]
  # Piecewise hard geometry is fixed: probes are far from zero-logit threshold.
  for index in rng.choice(values.size,size=6,replace=False):
   eps=1e-5;plus=values.copy().reshape(-1);minus=values.copy().reshape(-1)
   plus[index]+=eps;minus[index]-=eps
   fd=(oracle(plus.reshape(values.shape),y,top)-oracle(minus.reshape(values.shape),y,top))/(2*eps)
   errors.append(abs(fd-gradient.reshape(-1)[index]))
  assert max(errors)<2e-6,(i,max(errors))
  assert torch.autograd.gradcheck(lambda zz:criterion(zz,target)['extra'],(z,),fast_mode=True,atol=2e-6,rtol=2e-3)
  reports.append(dict(case=i,extra=float(parts['extra'].detach()),numpy_oracle=expected,max_finite_difference_error=max(errors),gradient_norm=float(np.linalg.norm(gradient))))
 # Exact relation to unmodified upstream core, plus published weights/constant shift.
 z=torch.tensor(values,dtype=torch.float64,requires_grad=True);target=torch.tensor(y,dtype=torch.float64)
 parts=criterion(z,target);raw=criterion.double_core(torch.cat((torch.zeros_like(z),z),1),target,True)
 assert torch.equal(parts['extra'],1+raw)
 dice=criterion.dice(z,target);ce=torch.nn.functional.binary_cross_entropy_with_logits(z,target)
 assert torch.equal(parts['total'],.5*ce+.25*dice+.25*(1+raw))
 # Test-only double shim must be exactly the same as unmodified official float32.
 zz=z.detach().float().requires_grad_();yy=target.float()
 original=criterion.core(torch.cat((torch.zeros_like(zz),zz),1),yy,True)
 compatible=criterion.double_core(torch.cat((torch.zeros_like(zz),zz),1),yy,True)
 assert torch.equal(original,compatible)
 g1=torch.autograd.grad(original,zz,retain_graph=True)[0];g2=torch.autograd.grad(compatible,zz)[0]
 assert torch.equal(g1,g2)
 # Empty/full GT and extreme predictions stay finite; no clamping of official score.
 for ground in (0.,1.):
  for value in (-1000.,1000.):
   z=torch.full((1,1,16,16),value,requires_grad=True);target=torch.full_like(z,ground)
   parts=criterion(z,target);parts['total'].backward()
   assert all(torch.isfinite(v) for v in parts.values()) and torch.isfinite(z.grad).all()
 report=dict(status='PASS',independent_numpy_formula_cases=reports,gradcheck=True,
  official_unmodified_core_value_equivalence=True,test_only_double_shim_float32_value_and_gradient_identical=True,explicit_topology_branch=True,topology_cases=topology_cases,
  EDT_independent_OpenCV_and_bruteforce=True,EDT_no_cross_batch_mixing=True,all_full_EDT_convention='SciPy CPU exact EDT; no GPU-cuCIM equality claim',
  empty_full_GT_and_extreme_logits_finite=True,official_stop_gradient_geometry_preserved=True,forward_RNG_unchanged=True,
  fixed_paper_weights_and_constant_shift_verified=True,new_training_runs=0,optimizer_steps=0,
  elapsed_seconds=time.monotonic()-started,source_files={str(p):sha(p) for p in [Path(__file__),HERE/'objective.py',HERE/'official.py',HERE/'PLAN.json']})
 with (DEST/'MATH_CHECKS.json').open('x',encoding='utf-8') as f:json.dump(report,f,indent=2)
 print(json.dumps({k:v for k,v in report.items() if k not in ('source_files','independent_numpy_formula_cases')}),flush=True)
if __name__=='__main__':main()
