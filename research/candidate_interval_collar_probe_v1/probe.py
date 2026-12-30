"""Exploratory locality probe using archived validation outputs; no learning."""
from pathlib import Path
import sys,json,csv,hashlib,math,time
import numpy as np,cv2
from scipy import ndimage as ndi
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'benchmark'))
from research.branch_interval_diagnostic_v1.diagnose import masks_to_paths
from research.quality_conditioning_v1.prototype_v1.metadata import load_frozen_contract
HERE=Path(__file__).resolve().parent
OUT=ROOT/'artifacts/candidate_interval_collar_probe_v1_2026-11-29'
OLD=ROOT/'artifacts/branch_interval_validation_v1_2026-11-28'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,a):
 with p.open('x',encoding='utf-8') as f:json.dump(a,f,ensure_ascii=False,indent=2,allow_nan=False)
def main():
 assert not OUT.exists();OUT.mkdir();plan=json.loads((HERE/'PLAN.json').read_text());write(OUT/'PLAN.json',plan)
 c=load_frozen_contract(ROOT);names=sorted(c.val_names);rows=[];protected={str(HERE/'probe.py'):sha(HERE/'probe.py'),str(HERE/'PLAN.json'):sha(HERE/'PLAN.json')}
 cv2.setNumThreads(2);t=time.monotonic()
 for seed in (23,42,7):
  paths=[OLD/'baseline_recheck'/f'baseline_seed{seed}.npz',OLD/'predictions'/f'branch_interval_seed{seed}.npz']
  arrays=[]
  for p in paths:
   protected[str(p)]=sha(p)
   with np.load(p) as a:assert a['files'].tolist()==names;arrays.append(a['probabilities'].copy())
  for i,name in enumerate(names):
   p=ROOT/'data/FIVES/train/Ground truth'/name;protected[str(p)]=sha(p)
   g=cv2.resize(cv2.imread(str(p),0),(512,512),interpolation=cv2.INTER_NEAREST)>127
   sk,junc,branches=masks_to_paths(g);core=sk&~junc;selected=np.zeros_like(g);prob=arrays[0][i].astype(float)/255;prob=np.clip(prob,.5/255,1-.5/255)
   for xy,cycle in branches:
    e=-np.log(prob[xy[:,0],xy[:,1]]);n=len(e);width=min(n,8)
    if n<8:starts=np.array([0])
    else:starts=np.arange(n if cycle else n-7)
    idx=(starts[:,None]+np.arange(width)[None,:])%n
    risks=e[idx].mean(1);k=max(1,math.ceil(.25*len(risks)));chosen=np.argsort(-risks,kind='stable')[:k]
    coords=xy[np.unique(idx[chosen].ravel())];selected[coords[:,0],coords[:,1]]=True
   nearest=ndi.distance_transform_edt(~core,return_distances=False,return_indices=True)
   source_selected=selected[nearest[0],nearest[1]]
   dist=ndi.distance_transform_edt(~g);collar=(~g)&(dist<=2);selected_collar=collar&source_selected
   introduced=(arrays[1][i]>=128)&(arrays[0][i]<128)&~g
   n=int((introduced&collar).sum());hit=int((introduced&selected_collar).sum())
   opportunity=int(selected_collar.sum())/int(collar.sum())
   r=dict(seed=seed,file=name,group='bad' if any(c.defects[name]) else 'good',
    collar_BG=int(collar.sum()),selected_collar_BG=int(selected_collar.sum()),
    introduced_FP_near2=n,introduced_FP_selected_collar=hit,opportunity_fraction=opportunity,
    targeted_introduced_FP_fraction=hit/n if n else None,
    selected_skeleton_points=int(selected.sum()),core_skeleton_points=int(core.sum()))
   rows.append(r)
  print(f'LOCALITY_SEED {seed} complete',flush=True)
 groups={}
 for group in ('all','bad','good'):
  a=[r for r in rows if group=='all' or r['group']==group]
  denom=sum(r['introduced_FP_near2'] for r in a);hit=sum(r['introduced_FP_selected_collar'] for r in a)
  opportunity=sum(r['selected_collar_BG'] for r in a)/sum(r['collar_BG'] for r in a);fraction=hit/denom
  groups[group]=dict(n_images=len(a)//3,models=3,introduced_FP_near2=denom,hit=hit,pooled_opportunity=opportunity,pooled_targeted_FP_fraction=fraction,pooled_enrichment=fraction/opportunity,
   seed_enrichment=[(sum(r['introduced_FP_selected_collar'] for r in a if r['seed']==s)/sum(r['introduced_FP_near2'] for r in a if r['seed']==s))/(sum(r['selected_collar_BG'] for r in a if r['seed']==s)/sum(r['collar_BG'] for r in a if r['seed']==s)) for s in (23,42,7)])
 with (OUT/'per_image.csv').open('x',encoding='utf-8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 write(OUT/'RESULTS.json',dict(status='COMPLETE',groups=groups,rows=360,elapsed_seconds=time.monotonic()-t,new_training_runs=0,model_forward_passes=0,interpretation='Post-hoc spatial co-location,not causal training-gradient tracing or evidence of new-method efficacy; approximate positive loss from uint8 outputs; no p values'))
 assert all(sha(p)==h for p,h in protected.items())
 write(OUT/'VERIFICATION.json',dict(status='PASS',protected_files_unchanged=len(protected),protected=protected,outputs={p.name:sha(p) for p in OUT.iterdir() if p.is_file()}))
 print(json.dumps(groups),flush=True)
if __name__=='__main__':main()
