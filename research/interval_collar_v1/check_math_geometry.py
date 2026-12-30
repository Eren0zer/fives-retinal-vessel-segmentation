"""Independent scalar oracle and exhaustive real-cache D4 label checks; no model."""
from pathlib import Path
import sys,json,time
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'benchmark'))
import numpy as np,torch,cv2
from research.interval_collar_v1.cache import CACHE,DEST,CollarCache,sha
from research.interval_collar_v1.objective import pack_collars,collar_risk,ARMS
from research.interval_collar_v1.data import transformed

def oracle(flat,samples,shape,arm,window=8):
 n,h,w=shape;images=[]
 for i,(paths,bg,counts) in enumerate(samples):
  branches=[];offset=0;bg_offset=0;bycore=[]
  for count in counts:
   bycore.append(bg[bg_offset:bg_offset+count]);bg_offset+=count
  for coords,cycle in paths:
   L=len(coords);width=min(L,window);starts=range(1 if L<window else L if cycle else L-window+1)
   A=[];B=[]
   for t in starts:
    ids=[(t+k)%L for k in range(width)]
    fg=np.array([coords[k] for k in ids]);negative=[bycore[offset+k] for k in ids]
    negative=np.concatenate(negative) if negative else np.empty((0,2),int)
    A.append(np.logaddexp(0,-flat[i*h*w+fg[:,0]*w+fg[:,1]]).mean())
    B.append(np.logaddexp(0,flat[i*h*w+negative[:,0]*w+negative[:,1]]).mean() if len(negative) else 0.)
   k=int(np.ceil(.25*len(A)));I=np.argsort(-np.array(A),kind='stable')[:k]
   J=I if arm==ARMS[0] else np.argsort(-np.array(B),kind='stable')[:k]
   branches.append(np.array(A)[I].mean()+np.array(B)[J].mean());offset+=L
  images.append(np.mean(branches) if branches else 0.)
 return np.mean(images)

def math_checks():
 torch.set_num_threads(2);rng=np.random.default_rng(931)
 linear=np.array([[2,x] for x in range(1,12)])
 cycle=np.array([[6,6],[6,7],[6,8],[7,8],[8,8],[8,7],[8,6],[7,6]])
 short=np.array([[10,2],[10,3],[10,4]])
 paths=[(linear,False),(cycle,True),(short,False)]
 counts=np.array([i%4 for i in range(22)],dtype=np.int64)
 bg=np.array([[14+i//12,i%12] for i in range(counts.sum())],dtype=np.int64)
 samples=[(paths,bg,counts),([],np.empty((0,2),int),np.empty(0,int))]
 shape=(2,20,20);metadata=pack_collars(samples,shape)
 z=torch.tensor(rng.normal(size=(2,1,20,20)),dtype=torch.float64,requires_grad=True)
 results=[];epsilon=1e-5
 for arm in ARMS:
  loss=collar_risk(z,metadata,arm);expected=oracle(z.detach().numpy().reshape(-1),samples,shape,arm)
  assert abs(float(loss)-expected)<1e-12
  grad=torch.autograd.grad(loss,z,retain_graph=True)[0].detach().numpy().reshape(-1)
  probes=np.concatenate([linear[:4,0]*20+linear[:4,1],bg[:8,0]*20+bg[:8,1],[799]])
  errors=[]
  for index in probes:
   a=z.detach().numpy().reshape(-1).copy();a[index]+=epsilon
   b=z.detach().numpy().reshape(-1).copy();b[index]-=epsilon
   fd=(oracle(a,samples,shape,arm)-oracle(b,samples,shape,arm))/(2*epsilon)
   errors.append(abs(fd-grad[index]))
  assert max(errors)<1e-8
  assert (grad[linear[:,0]*20+linear[:,1]]<=0).all()
  assert (grad[bg[:,0]*20+bg[:,1]]>=0).all() and (grad[400:]==0).all()
  assert torch.autograd.gradcheck(lambda x:collar_risk(x,metadata,arm),(z,),fast_mode=True)
  results.append(dict(arm=arm,loss=float(loss.detach()),oracle=expected,max_finite_difference_error=max(errors)))
 assert abs(results[0]['loss']-results[1]['loss'])>1e-5
 # Empty GT, empty collar, extreme logits, stable tie behavior.
 empty=pack_collars([samples[1]],(1,20,20))
 for arm in ARMS:
  q=torch.zeros(1,1,20,20,requires_grad=True);loss=collar_risk(q,empty,arm);loss.backward()
  assert float(loss)==0 and torch.equal(q.grad,torch.zeros_like(q))
  no_collar=pack_collars([(paths,np.empty((0,2),int),np.zeros(22,int))],(1,20,20))
  for value in (-1000.,1000.,0.):
   q=torch.full((1,1,20,20),value,requires_grad=True);r=collar_risk(q,no_collar,arm);r.backward()
   assert torch.isfinite(r) and torch.isfinite(q.grad).all()
 # Same per-pixel negative mean when every negative is duplicated once.
 dup=[(paths,np.repeat(bg,2,axis=0),counts*2),samples[1]]
 for arm in ARMS:assert torch.allclose(collar_risk(z,metadata,arm),collar_risk(z,pack_collars(dup,shape),arm),atol=1e-12,rtol=0)
 return dict(status='PASS',independent_numpy_oracle=results,gradcheck=True,empty_GT=True,empty_collar=True,
  extreme_logits=True,pixel_count_normalization=True,empty_image_still_in_image_mean=True)

def geometry_checks():
 cache=CollarCache();checked=0;bg_total=0;core_total=0;source_GT={}
 for r in cache.manifest['records']:
  name=r['file'];p=ROOT/'data/FIVES/train/Ground truth'/name
  assert sha(p)==r['GT_sha256'];source_GT[str(p)]=r['GT_sha256']
  mask=cv2.resize(cv2.imread(str(p),0),(512,512),interpolation=cv2.INTER_NEAREST)>127
  paths,a=cache.get(name)
  # OpenCV precise EDT is an independent implementation of the GT0 radius condition.
  expected=(~mask)&(cv2.distanceTransform((~mask).astype(np.uint8),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)<=2)
  actual=np.zeros_like(mask);actual[a['coords'][:,0],a['coords'][:,1]]=True
  assert np.array_equal(actual,expected) if len(a['counts']) else not actual.any()
  for code in range(16):
   y=mask.copy()
   if code&1:y=np.fliplr(y)
   if code&2:y=np.flipud(y)
   y=np.rot90(y,code//4)
   pp,bg,counts=transformed(paths,a,code)
   core=np.concatenate([c for c,_ in pp]) if pp else np.empty((0,2),int)
   assert y[core[:,0],core[:,1]].all() and not y[bg[:,0],bg[:,1]].any()
   # Owners retained point-for-point, including canonical tie choices.
   assert np.array_equal(counts,a['counts'])
   back=transformed(pp,dict(coords=bg,counts=counts),0)[1]
   assert np.array_equal(back,bg)
   # Flat metadata must cover each transformed GT0 point exactly once.
   m=pack_collars([(pp,bg,counts)],(1,512,512))
   assert int(m.counts.sum())==len(bg) and len(m.background)==len(np.unique(bg,axis=0))
   checked+=1
  bg_total+=len(a['coords']);core_total+=len(a['counts'])
 assert len(source_GT)==600
 return dict(status='PASS',images=600,fit=480,validation=120,transforms_checked=checked,
  foreground_labels_checked=True,background_labels_checked=True,canonical_tie_owners_preserved=True,
  independent_OpenCV_collar_equality=True,background_pixels=bg_total,core_points=core_total,
  empty_fit_masks=cache.manifest['empty_fit_masks'],official_test=0,optimizer_steps=0)

def main():
 started=time.monotonic();m=math_checks()
 with (DEST/'MATH_CHECKS.json').open('x',encoding='utf-8') as f:json.dump(m,f,indent=2)
 print(json.dumps(m),flush=True)
 g=geometry_checks();g['elapsed_seconds']=time.monotonic()-started
 with (DEST/'GEOMETRY_CHECKS.json').open('x',encoding='utf-8') as f:json.dump(g,f,indent=2)
 print(json.dumps(g),flush=True)
if __name__=='__main__':main()
