"""Independent count/EDT/gate audit; no model import or inference."""
from pathlib import Path
import json,csv,hashlib
import numpy as np,cv2
from skimage.morphology import skeletonize
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'artifacts/interval_collar_validation_v1_2026-11-30'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def main():
 cv2.setNumThreads(1)
 v=read(OUT/'VERIFICATION.json');assert v['status']=='PASS'
 for p,h in v['output_sha256'].items():assert sha(OUT/p)==h,p
 data=list(csv.DictReader((OUT/'per_image.csv').open(encoding='utf-8-sig',newline='')))
 ix={(r['arm'],r['file']):r for r in data};assert len(ix)==len(data)==960
 result=read(OUT/'RESULTS.json');inputs=read(OUT/'INPUTS.json');names=inputs['names']
 records=[dict(arm=r['arm'],path=r['path'],sha256=r['sha256']) for r in inputs['reference_predictions']]
 records.extend(dict(arm=r['arm'],path=r['prediction_path'],sha256=r['prediction_sha256']) for r in result['inference'])
 cache={}
 for r in records:
  assert sha(r['path'])==r['sha256']
  with np.load(r['path'],allow_pickle=False) as z:
   assert z['files'].tolist()==names
   cache[r['arm']]=z['probabilities'].copy()
 checked=0
 for i,name in enumerate(names):
  raw=cv2.imread(str(ROOT/'data/FIVES/train/Ground truth'/name),0)
  assert raw.shape==(2048,2048)
  g=raw[::4,::4]>127
  inside=cv2.distanceTransform(g.astype(np.uint8),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
  outside=cv2.distanceTransform((~g).astype(np.uint8),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
  thin=skeletonize(g,method='zhang')&(inside<=1.5);nt=int(thin.sum())
  assert nt>0
  for arm,prob in cache.items():
   p=prob[i]>=128;fp=p&~g;r=ix[(arm,name)]
   tp=int(np.count_nonzero(p&g));nf=int(np.count_nonzero(fp));fn=int(np.count_nonzero(~p&g))
   assert (tp,nf,fn)==tuple(int(r[k]) for k in ('tp','fp','fn'))
   direct=dict(dice=2*tp/max(1,2*tp+nf+fn),precision=tp/max(1,tp+nf),recall=tp/max(1,tp+fn),
    thin_skeleton_recall=float(np.count_nonzero(thin&p))/nt)
   for k,value in direct.items():assert abs(float(r[k])-value)<1e-12,(arm,name,k)
   bins=[int(np.count_nonzero(fp&(outside<=1))),int(np.count_nonzero(fp&(outside>1)&(outside<=2))),
    int(np.count_nonzero(fp&(outside>2)&(outside<=4))),int(np.count_nonzero(fp&(outside>4)))]
   assert bins==[int(r[k]) for k in ('fp_distance_le1','fp_distance_1to2','fp_distance_2to4','fp_distance_gt4')]
   _,labels=cv2.connectedComponents(p.astype(np.uint8),connectivity=8)
   occupied=np.bincount(labels[p&g],minlength=int(labels.max())+1)>0;occupied[0]=False
   assert int(np.count_nonzero(fp&occupied[labels]))==int(r['fp_anchored'])
   assert int(np.count_nonzero(thin&~p))==int(r['thin_skeleton_missed'])
   checked+=1
 def mean(arm,group,metric):
  return float(np.mean([float(r[metric]) for r in data if r['arm']==arm and (group=='all' or r['group']==group)]))
 for d in result['descriptive']:
  # Reconstruct all reported groups independently from metadata in the saved CSV.
  selected=[]
  for r in data:
   if r['arm']!=d['arm']:continue
   group=d['group']
   if group in ('all','bad','good'):take=group=='all' or r['group']==group
   elif group in ('A','D','G','N'):take=r['disease']==group
   elif '|' in group:
    disease,quality=group.split('|');take=r['disease']==disease and (r['group']=='bad')==bool(int(quality))
   else:
    meta={x['file']:x for x in csv.DictReader((ROOT/'data/quality.csv').open(encoding='utf-8-sig')) if x['split']=='train'}
    take=int(meta[r['file']][group.split('_')[0]])==0
   if take:selected.append(float(r[d['metric']]))
  assert len(selected)==d['n_images'] and abs(float(np.mean(selected))-d['mean'])<1e-12
 new='coupled_interval_collar';control='decoupled_interval_collar'
 specs=[('bad_Dice_vs_baseline_min','baseline','bad','dice'),('bad_precision_vs_baseline_min','baseline','bad','precision'),
  ('thin_recall_vs_branch_interval_min','branch_interval','all','thin_skeleton_recall'),
  ('overall_Dice_vs_baseline_min','baseline','all','dice'),('bad_Dice_vs_decoupled_min',control,'bad','dice')]
 original=read(ROOT/'artifacts/method_decision_v1_2026-11-29/EXPERIMENT_PLAN.json')['pilot_resource_gate']
 for key,ref,group,metric in specs:
  gate=next(g for g in result['gates'] if g['name']==key)
  delta=mean(new,group,metric)-mean(ref,group,metric)
  assert abs(delta-gate['observed'])<1e-12 and gate['threshold']==original[key]
  passed=delta>=gate['threshold']
  if key=='thin_recall_vs_branch_interval_min':
   bad=mean(new,'bad',metric)-mean(ref,'bad',metric)
   assert abs(bad-gate['bad_subset_observed'])<1e-12
   passed=passed and bad>=gate['threshold']
  assert bool(passed)==gate['passed']
 assert result['all_gate_conditions_passed']==all(g['passed'] for g in result['gates'])
 for p,h in inputs['protected_before'].items():assert sha(p)==h,p
 audit=dict(status='PASS',rows_independently_checked=checked,confusion_counts=True,OpenCV_exact_EDT=True,
  OpenCV_predicted_component_anchoring=True,thin_skeleton_counts=True,all_reported_means_independently_reconstructed=True,
  all_five_gates_and_thresholds_reconstructed=True,protected_files_unchanged=len(inputs['protected_before']),
  original_manifest_output_hashes_verified=len(v['output_sha256']),evaluation_seed=23,new_model_forward_passes=0,
  optimizer_steps=0,new_training_runs=0,official_test_pixel_reads=0,HRF_pixel_reads=0,source_sha256=sha(__file__))
 with (OUT/'INDEPENDENT_VERIFICATION.json').open('x',encoding='utf-8') as f:json.dump(audit,f,indent=2)
 print(json.dumps(audit),flush=True)
if __name__=='__main__':main()
