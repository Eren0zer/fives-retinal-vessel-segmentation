"""Independent prediction/count/group/bootstrap audit, followed by completion report."""
from pathlib import Path
import sys,json,csv,hashlib,statistics as st
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np,cv2
from skimage.morphology import skeletonize
from skimage.measure import euler_number
OUT=ROOT/'artifacts/cross_section_test_v2_2026-12-02'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def rows(p):return list(csv.DictReader(Path(p).open(encoding='utf-8-sig',newline='')))
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def equal(a,b,label):
 if abs(float(a)-float(b))>1e-12:raise ValueError(label+':'+str((a,b)))
def write(p,data):
 with Path(p).open('x',encoding='utf-8') as f:json.dump(data,f,indent=2,ensure_ascii=False,allow_nan=False)
def select(group,names,meta):
 if group=='all':return names
 if group in ('bad','good'):return [n for n in names if bool(int(meta[n]['any_bad']))==(group=='bad')]
 if group in ('A','D','G','N','h','dr','g'):return [n for n in names if meta[n]['disease']==group]
 if '|' in group:
  d,q=group.split('|');return [n for n in names if meta[n]['disease']==d and int(meta[n]['any_bad'])==int(q)]
 return [n for n in names if int(meta[n][group.split('_')[0]])==0]
def cldice(p,g):
 ps=skeletonize(p,method='zhang');gs=skeletonize(g,method='zhang')
 if not ps.any() or not gs.any():return float(not ps.any() and not gs.any())
 cp=np.count_nonzero(ps&g)/np.count_nonzero(ps);cr=np.count_nonzero(gs&p)/np.count_nonzero(gs)
 return 2*cp*cr/(cp+cr) if cp+cr else 0.
def main():
 cv2.setNumThreads(1)
 v=read(OUT/'VERIFICATION.json');assert v['status']=='PASS'
 for p,h in v['output_sha256'].items():assert sha(OUT/p)==h,p
 data=rows(OUT/'per_image.csv');ix={(r['dataset'],r['arm'],int(r['seed']),r['file']):r for r in data}
 assert len(ix)==len(data)==4380
 cohorts=read(OUT/'COHORTS.json');receipts=read(OUT/'INFERENCE.json');assert len(receipts)==36
 arms=read(OUT/'PLAN.json')['arms'];seeds=[23,42,7];checked=0
 for dataset,cohort in cohorts.items():
  names=[r['file'] for r in cohort]
  for seed in seeds:
   cache={}
   for receipt in receipts:
    if receipt['cohort']!=dataset or receipt['seed']!=seed:continue
    assert sha(receipt['prediction_path'])==receipt['prediction_sha256']
    with np.load(receipt['prediction_path'],allow_pickle=False) as z:
     assert z['files'].tolist()==names;cache[receipt['arm']]=z['probabilities'].copy()
   assert set(cache)==set(arms)
   for i,item in enumerate(cohort):
    raw=cv2.imread(item['gt'],0);gt=cv2.resize(raw,(512,512),interpolation=cv2.INTER_NEAREST)>127
    fov=np.ones_like(gt)
    if item.get('fov'):fov=cv2.resize(cv2.imread(item['fov'],0),(512,512),interpolation=cv2.INTER_NEAREST)>127
    g=gt&fov;radius=cv2.distanceTransform(g.astype(np.uint8),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
    thin=skeletonize(g,method='zhang')&(radius<=1.5);nt=int(thin.sum())
    _,gc=cv2.connectedComponents(g.astype(np.uint8),connectivity=8)
    # connectedComponents returns count first, labels second.
    ng=int(cv2.connectedComponents(g.astype(np.uint8),connectivity=8)[0])-1
    gh=ng-int(euler_number(g,connectivity=2))
    for arm in arms:
     prob=cache[arm][i];p=(prob>=128)&fov;r=ix[dataset,arm,seed,item['file']]
     tp=int(cv2.countNonZero((p&g).astype(np.uint8)));fp=int(cv2.countNonZero((p&~g).astype(np.uint8)));fn=int(cv2.countNonZero((~p&g).astype(np.uint8)))
     assert (tp,fp,fn)==tuple(int(r[k]) for k in ('tp','fp','fn'))
     for key,value in dict(dice=2*tp/max(1,2*tp+fp+fn),precision=tp/max(1,tp+fp),recall=tp/max(1,tp+fn),cldice=cldice(p,g),thin_skeleton_recall=int((thin&p).sum())/nt).items():equal(r[key],value,'Independent pixel/skeleton metric')
     assert int(r['thin_skeleton_points'])==nt and int(r['thin_skeleton_detected'])==int((thin&p).sum())
     npred=int(cv2.connectedComponents(p.astype(np.uint8),connectivity=8)[0])-1;ph=npred-int(euler_number(p,connectivity=2))
     assert int(r['component_count_abs_error'])==abs(npred-ng) and int(r['hole_count_abs_error'])==abs(ph-gh)
     assert int(r['long_missed_points_ge16'])<=int(r['long_missed_points_ge8'])<=int(r['long_missed_points_ge3'])<=int(r['missed_core_points'])<=int(r['core_points'])
     for threshold in (3,8,16):equal(r['long_missed_fraction_ge'+str(threshold)],int(r['long_missed_points_ge'+str(threshold)])/max(1,int(r['core_points'])),'Missed run arithmetic')
     full=prob>=128;t=int((full&gt).sum());f=int((full&~gt).sum());m=int((~full&gt).sum())
     equal(r['full_frame_dice'],2*t/max(1,2*t+f+m),'Full frame Dice');equal(r['full_frame_cldice'],cldice(full,gt),'Full frame clDice')
     checked+=1
  print(json.dumps(dict(stage='INDEPENDENT_PIXELS_AUDITED',dataset=dataset,rows=checked)),flush=True)
 checks=0;bootstrap_checks=0
 for dataset in ('VAL','FIVES198','FIVES200','HRF'):
  source='FIVES' if dataset.startswith('FIVES') else dataset
  cohort=[x for x in cohorts[source] if dataset!='FIVES198' or x['file'] not in ('23_A.png','48_A.png')]
  names=sorted(x['file'] for x in cohort);meta={x['file']:x for x in cohort};result=read(OUT/dataset/'RESULTS.json')
  assert len(names)==result['n_images']
  def mean(arm,seed,subset,metric):return st.mean(float(ix[source,arm,seed,n][metric]) for n in subset)
  for d in result['descriptive']:
   subset=select(d['group'],names,meta);values=[mean(d['arm'],s,subset,d['metric']) for s in seeds]
   assert len(subset)==d['n_images']
   for a,b in zip(values,d['seed_means']):equal(a,b,'Seed mean')
   equal(st.mean(values),d['mean'],'All group mean');equal(st.stdev(values),d['seed_SD'],'Seed SD');checks+=1
  for e in result['effects']:
   a,b=e['contrast'].split('-');subset=select(e['group'],names,meta);values=[mean(a,s,subset,e['metric'])-mean(b,s,subset,e['metric']) for s in seeds]
   equal(st.mean(values),e['estimate'],'Paired contrast');equal(st.stdev(values),e['seed_effect_SD'],'Effect seed SD')
   for x,y in zip(values,e['seed_effects']):equal(x,y,'Seed effect')
   assert sum(x>0 for x in values)==e['seeds_positive'] and sum(x<0 for x in values)==e['seeds_negative'];checks+=1
  for e in result['disease_standardized']:
   if not e['available']:continue
   a,b=e['contrast'].split('-');parts=[select(d+'|'+str(e['quality']),names,meta) for d in ('A','D','G','N')]
   value=st.mean(st.mean(mean(a,s,g,e['metric'])-mean(b,s,g,e['metric']) for s in seeds) for g in parts)
   equal(value,e['estimate'],'Equal disease mean');checks+=1
  for e in result['quality_interaction']:
   a,b=e['contrast'].split('-');delta=[]
   for group in ('bad','good'):
    subset=select(group,names,meta);delta.append(st.mean(mean(a,s,subset,e['metric'])-mean(b,s,subset,e['metric']) for s in seeds))
   equal(delta[0]-delta[1],e['estimate'],'Quality interaction');checks+=1
  # Independent index-resampling implementation for every key-metric primary contrast.
  group='all' if dataset=='HRF' else 'bad';subset=select(group,names,meta)
  effects=[e for e in result['effects'] if e['group']==group and e['metric'] in ('dice','precision','thin_skeleton_recall')]
  delta=np.array([[st.mean(float(ix[source,e['contrast'].split('-')[0],s,n][e['metric']])-float(ix[source,e['contrast'].split('-')[1],s,n][e['metric']]) for s in seeds) for e in effects] for n in subset])
  labels=[meta[n]['disease'] if dataset=='HRF' else meta[n]['disease']+'|'+str(meta[n]['any_bad']) for n in subset]
  rng=np.random.default_rng(20261201);draw=np.zeros((10000,len(effects)))
  for label in sorted(set(labels)):
   values=delta[np.array(labels)==label];cell=np.empty_like(draw)
   for start in range(0,10000,128):
    ids=rng.integers(0,len(values),size=(min(128,10000-start),len(values)));cell[start:start+len(ids)]=values[ids].mean(1)
   draw+=len(values)/len(subset)*cell
  bounds=np.quantile(draw,[.025,.975],axis=0)
  for j,e in enumerate(effects):
   equal(bounds[0,j],e['ci_low'],'Independent CI lower');equal(bounds[1,j],e['ci_high'],'Independent CI upper');bootstrap_checks+=1
 for p,h in read(OUT/'INPUTS.json')['protected_before'].items():assert sha(p)==h,p
 audit=dict(status='PASS',independent_prediction_rows=checked,all_group_seed_mean_effect_SD_checks=checks,independent_key_contrast_bootstrap_CIs=bootstrap_checks,OpenCV_confusion_EDT_component_checks=True,cldice_and_FOV_checked=True,source_hash=sha(__file__),protected_inputs_unchanged=True)
 write(OUT/'INDEPENDENT_VERIFICATION.json',audit)
 print(json.dumps(audit),flush=True)
if __name__=='__main__':main()
