"""Post-hoc validation error localization; saved predictions only; no model import."""
from pathlib import Path
import sys,json,csv,hashlib,time
import numpy as np,cv2
from scipy import ndimage as ndi
from skimage.morphology import skeletonize
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from research.quality_conditioning_v1.prototype_v1.metadata import load_frozen_contract
HERE=Path(__file__).resolve().parent;OUT=ROOT/'artifacts/validation_error_localization_v1_2026-11-29'
OLD=ROOT/'artifacts/branch_interval_validation_v1_2026-11-28'
NEW=ROOT/'artifacts/branch_pair_rank_validation_v1_2026-11-29'
ARMS=('baseline','clce','scnp_joint','branch_point','branch_interval','pair_rank');SEEDS=(23,42,7)
METRICS=('dice','precision','recall','thin_skeleton_recall','medium_skeleton_recall','thick_skeleton_recall',
 'FP_per1000_background','near_FP_per1000_background','far_FP_per1000_background','isolated_FP_per1000_background')
def require(c,t):
 if not c:raise ValueError(t)
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def csvread(p):return list(csv.DictReader(Path(p).open(encoding='utf-8-sig',newline='')))
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
 return h.hexdigest()
def write(p,a):
 with Path(p).open('x',encoding='utf-8') as f:json.dump(a,f,indent=2,ensure_ascii=False,allow_nan=False)
def csvwrite(p,rows):
 with Path(p).open('x',encoding='utf-8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def geometry(gt):
 require(gt.dtype==bool and gt.ndim==2,'Binary GT required')
 inside=ndi.distance_transform_edt(gt);outside=ndi.distance_transform_edt(~gt)
 sk=skeletonize(gt,method='zhang')
 return dict(gt=gt,inside=inside,outside=outside,sk=sk,
 thin=sk&(inside<=1.5),medium=sk&(inside>1.5)&(inside<=3),thick=sk&(inside>3))
def measure(prob,q,base):
 g=q['gt'];p=prob>=128;fp=p&~g;fn=~p&g;tp=p&g
 ng=int(g.sum());nb=int((~g).sum());nt=int(tp.sum());nf=int(fp.sum());nn=int(fn.sum())
 near=q['outside']<=1;middle=(q['outside']>1)&(q['outside']<=2)
 outer=(q['outside']>2)&(q['outside']<=4);far=q['outside']>4
 lab,n=ndi.label(p,structure=np.ones((3,3),np.uint8))
 overlap=np.bincount(lab[tp],minlength=n+1)>0;overlap[0]=False
 anchored=fp&overlap[lab];isolated=fp&~overlap[lab]
 r=dict(tp=nt,fp=nf,fn=nn,GT_foreground=ng,GT_background=nb,
 dice=2*nt/max(1,2*nt+nf+nn),precision=nt/max(1,nt+nf),recall=nt/max(1,ng),
 fp_distance_le1=int((fp&near).sum()),fp_distance_1to2=int((fp&middle).sum()),
 fp_distance_2to4=int((fp&outer).sum()),fp_distance_gt4=int((fp&far).sum()),
 fp_anchored=int(anchored.sum()),fp_isolated=int(isolated.sum()),
 fp_confidence_50to75=int((fp&(prob<192)).sum()),fp_confidence_ge75=int((fp&(prob>=192)).sum()),
 fn_boundary_le1=int((fn&(q['inside']<=1)).sum()),fn_interior_gt1=int((fn&(q['inside']>1)).sum()))
 introduced=p&~base&~g;corrected=~p&base&~g
 r.update(introduced_FP=int(introduced.sum()),corrected_FP=int(corrected.sum()),
 introduced_FP_le1=int((introduced&near).sum()),introduced_FP_1to2=int((introduced&middle).sum()),
 introduced_FP_2to4=int((introduced&outer).sum()),introduced_FP_gt4=int((introduced&far).sum()),
 recovered_TP=int((p&~base&g).sum()),lost_TP=int((~p&base&g).sum()))
 for name in ('thin','medium','thick'):
  mask=q[name];count=int(mask.sum());miss=int((mask&~p).sum())
  r[name+'_skeleton_points']=count;r[name+'_skeleton_missed']=miss
  r[name+'_skeleton_recall']=1-miss/count if count else None
  r[name+'_skeleton_recovered']=int((mask&p&~base).sum());r[name+'_skeleton_lost']=int((mask&~p&base).sum())
 r.update(FP_per1000_background=1000*nf/max(1,nb),near_FP_per1000_background=1000*r['fp_distance_le1']/max(1,nb),
 far_FP_per1000_background=1000*r['fp_distance_gt4']/max(1,nb),isolated_FP_per1000_background=1000*r['fp_isolated']/max(1,nb))
 require(sum(r[k] for k in ('fp_distance_le1','fp_distance_1to2','fp_distance_2to4','fp_distance_gt4'))==nf,'FP distance partition failed')
 require(r['fp_anchored']+r['fp_isolated']==nf and r['fp_confidence_50to75']+r['fp_confidence_ge75']==nf,'FP decomposition failed')
 require(r['fn_boundary_le1']+r['fn_interior_gt1']==nn,'FN partition failed')
 require(r['introduced_FP']-r['corrected_FP']==nf-int((base&~g).sum()),'FP net transition failed')
 require(r['recovered_TP']-r['lost_TP']==nt-int((base&g).sum()),'TP net transition failed')
 return r
def selfcheck():
 g=np.zeros((32,32),bool);g[16,5:27]=True;q=geometry(g)
 p=g.copy();p[15,10]=True;p[1,1]=True
 r=measure(p.astype(np.uint8)*255,q,g)
 require(r['fp']==2 and r['fp_distance_le1']==1 and r['fp_distance_gt4']==1,'Known distance errors')
 require(r['fp_anchored']==1 and r['fp_isolated']==1,'Anchored vs island')
 require(r['introduced_FP']==2 and r['thin_skeleton_recall']==1,'Transition/thickness')
 z=measure(np.zeros(g.shape,np.uint8),q,g)
 require(z['fn']==22 and z['thin_skeleton_recall']==0 and z['lost_TP']==22,'Empty prediction')
 good=measure(g.astype(np.uint8)*255,q,g);require(good['dice']==1 and good['fp']==0,'Perfect prediction')
 empty=measure(np.zeros(g.shape,np.uint8),geometry(np.zeros_like(g)),np.zeros_like(g))
 require(empty['thin_skeleton_recall'] is None,'Missing skeleton must be undefined')
 return dict(status='PASS',cases=4)
def paths():
 expected={};protected={}
 for folder in (OLD,NEW):
  v=read(folder/'VERIFICATION.json');require(v['status']=='PASS','Earlier evaluation not verified')
  protected[str(folder/'VERIFICATION.json')]=sha(folder/'VERIFICATION.json')
  for rel,h in v['output_sha256'].items():expected[str((folder/rel).resolve())]=h
 baseline_receipt=OLD/'baseline_recheck/RESULTS.json'
 for r in read(baseline_receipt)['receipts']:expected[str(Path(r['prediction_path']).resolve())]=r['prediction_sha256']
 protected[str(baseline_receipt)]=sha(baseline_receipt)
 records=[]
 for seed in SEEDS:
  for arm in ARMS:
   p=OLD/'baseline_recheck'/f'baseline_seed{seed}.npz' if arm=='baseline' else (NEW/'predictions'/f'pair_rank_seed{seed}.npz' if arm=='pair_rank' else OLD/'predictions'/f'{arm}_seed{seed}.npz')
   key=str(p.resolve());h=sha(p);require(h==expected[key],'Prediction archive changed: '+str(p))
   protected[key]=h;records.append(dict(arm=arm,seed=seed,path=key,sha256=h))
 for p in (HERE/'PLAN.json',HERE/'analyze.py',NEW/'per_image.csv',ROOT/'data/quality.csv',
 ROOT/'data/splits/A_raw_seed23_split55/dataset_order.csv',ROOT/'research/quality_conditioning_v1/prototype_v1/metadata.py'):
  protected[str(p.resolve())]=sha(p)
 return records,protected
def effect(values,labels):
 # Stratified descriptive paired image bootstrap, after seed averaging.
 a=np.asarray(values,float);rng=np.random.default_rng(20261129);draw=np.zeros((2000,a.shape[1]))
 for lab in sorted(set(labels)):
  c=a[np.array(labels)==lab];weight=len(c)/len(a)
  for start in range(0,2000,200):
   ids=rng.integers(0,len(c),size=(min(200,2000-start),len(c)))
   draw[start:start+len(ids)]+=weight*c[ids].mean(1)
 return a.mean(0),np.quantile(draw,[.025,.975],axis=0)
def summarize(rows,names):
 ix={(r['arm'],r['seed'],r['file']):r for r in rows}
 require(len(ix)==2160,'Require120x3x6 rows')
 meta={r['file']:r for r in rows if r['arm']=='baseline' and r['seed']==23}
 groups={'all':names,'bad':[n for n in names if meta[n]['group']=='bad'],'good':[n for n in names if meta[n]['group']=='good']}
 for d in ('A','D','G','N'):groups[d]=[n for n in names if meta[n]['disease']==d]
 desc=[];effects=[]
 for group,selected in groups.items():
  for arm in ARMS:
   rs=[ix[(arm,s,n)] for n in selected for s in SEEDS];total=sum(r['fp'] for r in rs)
   sums={k:sum(r[k] for r in rs) for k in ('fp','fn','tp','introduced_FP','corrected_FP','recovered_TP','lost_TP',
    'fp_distance_le1','fp_distance_1to2','fp_distance_2to4','fp_distance_gt4','fp_anchored','fp_isolated',
    'introduced_FP_le1','introduced_FP_1to2','introduced_FP_2to4','introduced_FP_gt4','fp_confidence_ge75')}
   row=dict(group=group,arm=arm,n_images=len(selected),n_seeds=3,pixel_counts_over_three_models=sums)
   row['pooled_FP_shares']={k:sums[k]/total if total else None for k in ('fp_distance_le1','fp_distance_1to2','fp_distance_2to4','fp_distance_gt4','fp_anchored','fp_isolated','fp_confidence_ge75')}
   row['means']={}
   for k in METRICS:
    valid=[n for n in selected if all(ix[(arm,s,n)][k] is not None for s in SEEDS)]
    seed_means=[float(np.mean([ix[(arm,s,n)][k] for n in valid])) for s in SEEDS] if valid else []
    row['means'][k]=dict(n_images=len(valid),mean=float(np.mean(seed_means)) if valid else None,seed_means=seed_means)
   for size in ('thin','medium','thick'):
    points=sum(r[size+'_skeleton_points'] for r in rs);missing=sum(r[size+'_skeleton_missed'] for r in rs)
    row[size+'_pooled_skeleton_miss_fraction']=missing/points if points else None
   allmiss=sum(sum(r[size+'_skeleton_missed'] for size in ('thin','medium','thick')) for r in rs)
   row['thin_share_of_missed_skeleton']=sum(r['thin_skeleton_missed'] for r in rs)/allmiss if allmiss else None
   desc.append(row)
  if group not in ('all','bad','good'):continue
  for arm in ARMS[1:]:
   for k in METRICS:
    valid=[n for n in selected if all(ix[(a,s,n)][k] is not None for a in (arm,'baseline') for s in SEEDS)]
    if not valid:continue
    delta=np.array([[ix[(arm,s,n)][k]-ix[('baseline',s,n)][k] for s in SEEDS] for n in valid])
    mean,bound=effect(delta.mean(1)[:,None],[meta[n]['disease']+'|'+meta[n]['group'] for n in valid])
    effects.append(dict(group=group,arm=arm,metric=k,n_images=len(valid),estimate=float(mean[0]),ci_low=float(bound[0,0]),ci_high=float(bound[1,0]),seed_effects=delta.mean(0).tolist()))
 return dict(descriptive=desc,effects=effects)
def main():
 t=time.monotonic();cv2.setNumThreads(2);require(not OUT.exists(),'No output overwrite')
 contract=load_frozen_contract(ROOT);names=sorted(contract.val_names);require(len(names)==120,'Frozen validation count')
 units=selfcheck();records,protected=paths();OUT.mkdir();write(OUT/'PLAN.json',read(HERE/'PLAN.json'));write(OUT/'SELF_CHECKS.json',units)
 metadata={r['file']:r for r in csvread(ROOT/'data/quality.csv') if r['split']=='train'}
 frozen={r['file']:r for r in csvread(ROOT/'data/splits/A_raw_seed23_split55/dataset_order.csv')}
 archived={(r['arm'],int(r['seed']),r['file']):r for r in csvread(NEW/'per_image.csv')}
 rows=[];gthashes={};arith=0
 for seed in SEEDS:
  cache={}
  for record in records:
   if record['seed']!=seed:continue
   with np.load(record['path']) as a:
    require(a['files'].tolist()==names and a['probabilities'].shape==(120,512,512) and a['probabilities'].dtype==np.uint8,'Prediction membership/dtype/grid differs')
    cache[record['arm']]=a['probabilities'].copy()
  for i,name in enumerate(names):
   p=ROOT/'data/FIVES/train/Ground truth'/name;data=p.read_bytes();h=hashlib.sha256(data).hexdigest()
   require(h==frozen[name]['mask_sha256'],'GT changed')
   gt=cv2.imdecode(np.frombuffer(data,np.uint8),0);gt=cv2.resize(gt,(512,512),interpolation=cv2.INTER_NEAREST)>127;q=geometry(gt)
   gthashes[str(p.resolve())]=h;base=cache['baseline'][i]>=128
   for arm in ARMS:
    metrics=measure(cache[arm][i],q,base);old=archived[(arm,seed,name)]
    require(all(metrics[k]==int(old[k]) for k in ('tp','fp','fn')) and abs(metrics['dice']-float(old['dice']))<1e-12,'Archived confusion/Dice mismatch')
    arith+=1
    rows.append(dict(arm=arm,seed=seed,file=name,group='bad' if any(contract.defects[name]) else 'good',disease=metadata[name]['disease'],**metrics))
  del cache;print(f'SEED_SAVED_PREDICTIONS_ANALYZED {seed}; rows={len(rows)} elapsed={time.monotonic()-t:.1f}s',flush=True)
 result=summarize(rows,names);result.update(status='COMPLETE',n_images=120,n_rows=2160,arms=list(ARMS),seeds=list(SEEDS),new_training_runs=0,optimizer_steps=0,model_forward_passes=0,official_test_pixel_reads=0,HRF_pixel_reads=0,
 uncertainty='Post-hoc exploratory pointwise disease-quality-stratified paired image CI,2000 draws; three fixed seeds averaged within image; no patient independence or causal/novelty claim',elapsed_seconds=time.monotonic()-t)
 csvwrite(OUT/'per_image.csv',rows);write(OUT/'RESULTS.json',result);csvwrite(OUT/'effects.csv',[{**r,'seed_effects':json.dumps(r['seed_effects'])} for r in result['effects']])
 protected.update(gthashes);write(OUT/'INPUTS.json',dict(predictions=records,protected_before=protected))
 require(all(sha(p)==h for p,h in protected.items()),'Protected input changed')
 write(OUT/'VERIFICATION.json',dict(status='PASS',archived_confusion_checks=arith,partitions_verified=2160,synthetic_checks=units,protected_files=len(protected),output_sha256={p.name:sha(p) for p in OUT.iterdir() if p.is_file()},new_training_runs=0,optimizer_steps=0,model_forward_passes=0))
 print(json.dumps(dict(status='COMPLETE',out=str(OUT),rows=2160,elapsed_seconds=time.monotonic()-t)),flush=True)
if __name__=='__main__':main()
