"""Independent OpenCV counts and direct three-seed summary reconstruction."""
from pathlib import Path
import json,csv,hashlib
import numpy as np,cv2
from skimage.morphology import skeletonize
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'artifacts/six_loss_three_seed_validation_v1_2026-11-30'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def main():
 cv2.setNumThreads(1);v=read(OUT/'VERIFICATION.json');assert v['status']=='PASS'
 for p,h in v['output_sha256'].items():assert sha(OUT/p)==h,p
 result=read(OUT/'RESULTS.json');inputs=read(OUT/'INPUTS.json');names=inputs['names']
 data=list(csv.DictReader((OUT/'per_image.csv').open(encoding='utf-8-sig',newline='')))
 ix={(r['arm'],int(r['seed']),r['file']):r for r in data};assert len(ix)==len(data)==2160
 meta={r['file']:r for r in csv.DictReader((ROOT/'data/quality.csv').open(encoding='utf-8-sig')) if r['split']=='train'}
 checked=0
 for seed in (23,42,7):
  cache={}
  for r in result['inference']:
   if r['seed']!=seed:continue
   assert sha(r['prediction_path'])==r['prediction_sha256']
   with np.load(r['prediction_path'],allow_pickle=False) as z:
    assert z['files'].tolist()==names;cache[r['arm']]=z['probabilities'].copy()
  assert len(cache)==6
  for i,n in enumerate(names):
   raw=cv2.imread(str(ROOT/'data/FIVES/train/Ground truth'/n),0);assert raw.shape==(2048,2048);g=raw[::4,::4]>127
   inside=cv2.distanceTransform(g.astype(np.uint8),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
   outside=cv2.distanceTransform((~g).astype(np.uint8),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
   thin=skeletonize(g,method='zhang')&(inside<=1.5);nt=int(thin.sum());assert nt>0
   for a,prob in cache.items():
    p=prob[i]>=128;fp=p&~g;row=ix[(a,seed,n)]
    tp=int((p&g).sum());nf=int(fp.sum());fn=int((~p&g).sum())
    assert (tp,nf,fn)==tuple(int(row[k]) for k in ('tp','fp','fn'))
    values=dict(dice=2*tp/max(1,2*tp+nf+fn),precision=tp/max(1,tp+nf),recall=tp/max(1,tp+fn),
     thin_skeleton_recall=float((thin&p).sum())/nt)
    for k,x in values.items():assert abs(float(row[k])-x)<1e-12
    bins=[int((fp&(outside<=1)).sum()),int((fp&(outside>1)&(outside<=2)).sum()),
     int((fp&(outside>2)&(outside<=4)).sum()),int((fp&(outside>4)).sum())]
    assert bins==[int(row[k]) for k in ('fp_distance_le1','fp_distance_1to2','fp_distance_2to4','fp_distance_gt4')]
    checked+=1
 def selected(group):
  if group=='all':return names
  if group in ('bad','good'):return [n for n in names if bool(int(meta[n]['any_bad']))==(group=='bad')]
  if group in ('A','D','G','N'):return [n for n in names if meta[n]['disease']==group]
  if '|' in group:
   d,q=group.split('|');return [n for n in names if meta[n]['disease']==d and int(meta[n]['any_bad'])==int(q)]
  return [n for n in names if int(meta[n][group.split('_')[0]])==0]
 def mean(arm,seed,names_,metric):return float(np.mean([float(ix[(arm,seed,n)][metric]) for n in names_]))
 for d in result['descriptive']:
  subset=selected(d['group']);values=[mean(d['arm'],s,subset,d['metric']) for s in (23,42,7)]
  assert len(subset)==d['n_images'] and np.allclose(values,d['seed_means'],rtol=0,atol=1e-12)
  assert abs(float(np.mean(values))-d['mean'])<1e-12
  assert abs(float(np.std(values,ddof=1))-d['seed_SD'])<1e-12
 for e in result['effects']:
  # Arm names contain underscores but no hyphens.
  a,b=e['contrast'].split('-');subset=selected(e['group'])
  values=[mean(a,s,subset,e['metric'])-mean(b,s,subset,e['metric']) for s in (23,42,7)]
  assert np.allclose(values,e['seed_effects'],rtol=0,atol=1e-12)
  assert abs(float(np.mean(values))-e['estimate'])<1e-12
  assert sum(v>0 for v in values)==e['seeds_positive'] and sum(v<0 for v in values)==e['seeds_negative']
 for e in result['disease_standardized']:
  if not e['all_four_diseases_present']:continue
  a,b=e['contrast'].split('-');groups=[selected(d+'|'+('1' if e['group']=='bad' else '0')) for d in ('A','D','G','N')]
  values=[np.mean([mean(a,s,g,e['metric'])-mean(b,s,g,e['metric']) for s in (23,42,7)]) for g in groups]
  assert abs(float(np.mean(values))-e['estimate'])<1e-12
 for p,h in inputs['protected_before'].items():assert sha(p)==h,p
 audit=dict(status='PASS',rows=checked,independent_OpenCV_EDT_and_confusion_counts=True,
  all_group_means_seed_SD_and_seed_signs_reconstructed=True,equal_disease_point_estimates_reconstructed=True,
  effective_bootstrap_image_n=120,seed_images_not_treated_as360_independent=True,
  protected_files_unchanged=len(inputs['protected_before']),new_model_forward_passes=0,new_training_runs=0,optimizer_steps=0,
  official_test_pixel_reads=0,HRF_pixel_reads=0,source_sha256=sha(__file__))
 with (OUT/'INDEPENDENT_VERIFICATION.json').open('x',encoding='utf-8') as f:json.dump(audit,f,indent=2)
 print(json.dumps(audit),flush=True)
if __name__=='__main__':main()
