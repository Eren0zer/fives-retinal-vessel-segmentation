"""Independent validation audit and text-only completion report."""
from pathlib import Path
import json,csv,hashlib,statistics as st
from datetime import datetime,timezone,timedelta
import numpy as np,cv2
from skimage.morphology import skeletonize
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'artifacts/cross_section_validation_v1_2026-12-02'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def rows(p):return list(csv.DictReader(Path(p).open(encoding='utf-8-sig',newline='')))
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def equal(a,b,label):
 if abs(float(a)-float(b))>1e-12:raise ValueError(label+str((a,b)))
def write(p,data):
 with Path(p).open('x',encoding='utf-8') as f:json.dump(data,f,indent=2,ensure_ascii=False,allow_nan=False)
def selected(group,names,meta):
 if group=='all':return names
 if group in ('bad','good'):return [n for n in names if bool(int(meta[n]['any_bad']))==(group=='bad')]
 if group in ('A','D','G','N'):return [n for n in names if meta[n]['disease']==group]
 if '|' in group:
  d,q=group.split('|');return [n for n in names if meta[n]['disease']==d and int(meta[n]['any_bad'])==int(q)]
 return [n for n in names if int(meta[n][group.split('_')[0]])==0]
def main():
 cv2.setNumThreads(1);v=read(OUT/'VERIFICATION.json');assert v['status']=='PASS'
 for p,h in v['output_sha256'].items():assert sha(OUT/p)==h,p
 cohort=read(OUT/'COHORTS.json');names=sorted(r['file'] for r in cohort);meta={r['file']:r for r in cohort}
 data=rows(OUT/'per_image.csv');ix={(r['arm'],int(r['seed']),r['file']):r for r in data};assert len(data)==len(ix)==1440
 result=read(OUT/'RESULTS.json');receipts=read(OUT/'INFERENCE.json');assert len(receipts)==12
 pixel_checks=0
 for s in (23,42,7):
  cache={}
  for r in receipts:
   if r['seed']!=s:continue
   assert sha(r['prediction_path'])==r['prediction_sha256']
   with np.load(r['prediction_path'],allow_pickle=False) as z:
    assert z['files'].tolist()==names;cache[r['arm']]=z['probabilities'].copy()
  assert set(cache)==set(result['arms'])
  for i,n in enumerate(names):
   g=cv2.resize(cv2.imread(meta[n]['gt'],0),(512,512),interpolation=cv2.INTER_NEAREST)>127
   gs=skeletonize(g,method='zhang');rad=cv2.distanceTransform(g.astype(np.uint8),cv2.DIST_L2,cv2.DIST_MASK_PRECISE);thin=gs&(rad<=1.5)
   for a,q in cache.items():
    p=q[i]>=128;tp=int(cv2.countNonZero((p&g).astype(np.uint8)));fp=int(cv2.countNonZero((p&~g).astype(np.uint8)));fn=int(cv2.countNonZero((~p&g).astype(np.uint8)))
    r=ix[a,s,n];assert (tp,fp,fn)==tuple(int(r[k]) for k in ('tp','fp','fn'))
    ps=skeletonize(p,method='zhang');cp=int((ps&g).sum())/max(1,int(ps.sum()));cr=int((gs&p).sum())/max(1,int(gs.sum()))
    for k,x in dict(dice=2*tp/max(1,2*tp+fp+fn),precision=tp/max(1,tp+fp),recall=tp/max(1,tp+fn),cldice=2*cp*cr/max(1e-15,cp+cr),thin_skeleton_recall=int((thin&p).sum())/int(thin.sum())).items():equal(r[k],x,'Independent pixels')
    assert int(r['long_missed_points_ge16'])<=int(r['long_missed_points_ge8'])<=int(r['long_missed_points_ge3'])<=int(r['core_points'])
    for k in (3,8,16):equal(r['long_missed_fraction_ge'+str(k)],int(r['long_missed_points_ge'+str(k)])/max(1,int(r['core_points'])),'Run count')
    pixel_checks+=1
  print(json.dumps(dict(stage='INDEPENDENT_PIXELS_CHECKED',seed=s,rows=pixel_checks)),flush=True)
 def mean(a,s,group,k):return st.mean(float(ix[a,s,n][k]) for n in group)
 arithmetic=0
 for d in result['descriptive']:
  group=selected(d['group'],names,meta);sm=[mean(d['arm'],s,group,d['metric']) for s in (23,42,7)]
  assert len(group)==d['n_images']
  equal(st.mean(sm),d['mean'],'Group mean');equal(st.stdev(sm),d['seed_SD'],'Seed SD')
  for x,y in zip(sm,d['seed_means']):equal(x,y,'Seed means')
  arithmetic+=1
 for e in result['effects']:
  a,b=e['contrast'].split('-');group=selected(e['group'],names,meta)
  sm=[st.mean(float(ix[a,s,n][e['metric']])-float(ix[b,s,n][e['metric']]) for n in group) for s in (23,42,7)]
  equal(st.mean(sm),e['estimate'],'Paired effect');equal(st.stdev(sm),e['seed_effect_SD'],'Effect SD')
  for x,y in zip(sm,e['seed_effects']):equal(x,y,'Seed differences')
  arithmetic+=1
 # A separate direct paired-difference implementation reproduces key bad-group CIs.
 effects=[e for e in result['effects'] if e['group']=='bad' and e['metric'] in ('dice','precision','thin_skeleton_recall')]
 group=selected('bad',names,meta);rng=np.random.default_rng(20261201);draw=np.zeros((10000,len(effects)))
 for label in sorted({meta[n]['disease']+'|'+str(meta[n]['any_bad']) for n in group}):
  members=[n for n in group if meta[n]['disease']+'|'+str(meta[n]['any_bad'])==label]
  delta=np.array([[st.mean(float(ix[e['contrast'].split('-')[0],s,n][e['metric']])-float(ix[e['contrast'].split('-')[1],s,n][e['metric']]) for s in (23,42,7)) for e in effects] for n in members])
  cell=np.empty_like(draw)
  for start in range(0,10000,128):
   ids=rng.integers(0,len(members),size=(min(128,10000-start),len(members)));cell[start:start+len(ids)]=delta[ids].mean(1)
  draw+=len(members)/len(group)*cell
 bounds=np.quantile(draw,[.025,.975],axis=0)
 for j,e in enumerate(effects):equal(bounds[0,j],e['ci_low'],'CI lower');equal(bounds[1,j],e['ci_high'],'CI upper')
 for p,h in read(OUT/'INPUTS.json')['protected_before'].items():assert sha(p)==h,p
 evidence=dict(status='PASS',independent_pixel_skeleton_rows=pixel_checks,independent_group_and_effect_checks=arithmetic,independent_primary_key_CIs=len(effects),protected_inputs_unchanged=True,source_sha256=sha(__file__))
 write(OUT/'INDEPENDENT_VERIFICATION.json',evidence)

 from research.cross_section_validation_v1.report import finish
 finish(result,OUT,evidence)
if __name__=='__main__':main()
