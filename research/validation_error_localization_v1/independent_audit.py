"""Independent OpenCV geometry/count audit of the saved localization analysis."""
from pathlib import Path
import json,csv,hashlib
import numpy as np,cv2
from skimage.morphology import skeletonize
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'artifacts/validation_error_localization_v1_2026-11-29'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 cv2.setNumThreads(2)
 result=json.loads((OUT/'RESULTS.json').read_text());v=json.loads((OUT/'VERIFICATION.json').read_text())
 assert all(sha(OUT/k)==h for k,h in v['output_sha256'].items())
 rows=list(csv.DictReader((OUT/'per_image.csv').open()));ix={(r['arm'],int(r['seed']),r['file']):r for r in rows}
 base=ROOT/'artifacts/branch_interval_validation_v1_2026-11-28'
 other=ROOT/'artifacts/branch_pair_rank_validation_v1_2026-11-29'
 cache={}
 for arm,p in [('baseline',base/'baseline_recheck/baseline_seed23.npz'),('branch_interval',base/'predictions/branch_interval_seed23.npz'),('pair_rank',other/'predictions/pair_rank_seed23.npz')]:
  with np.load(p) as a:cache[arm]=a['probabilities'].copy();names=a['files'].tolist()
 checked=0
 for i,name in enumerate(names):
  gt=cv2.imread(str(ROOT/'data/FIVES/train/Ground truth'/name),0)[::4,::4]>127
  inside=cv2.distanceTransform(gt.astype(np.uint8),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
  outside=cv2.distanceTransform((~gt).astype(np.uint8),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
  thin=skeletonize(gt,method='zhang')&(inside<=1.5)
  for arm in cache:
   p=cache[arm][i]>=128;fp=p&~gt;row=ix[(arm,23,name)]
   bins=[int((fp&(outside<=1)).sum()),int((fp&(outside>1)&(outside<=2)).sum()),int((fp&(outside>2)&(outside<=4)).sum()),int((fp&(outside>4)).sum())]
   assert bins==[int(row[k]) for k in ('fp_distance_le1','fp_distance_1to2','fp_distance_2to4','fp_distance_gt4')]
   n,lab=cv2.connectedComponents(p.astype(np.uint8),connectivity=8)
   occupied=set(np.unique(lab[p&gt]).tolist());occupied.discard(0)
   anchored=int(sum(np.count_nonzero(fp&(lab==l)) for l in occupied))
   assert anchored==int(row['fp_anchored'])
   assert int((thin&~p).sum())==int(row['thin_skeleton_missed'])
   checked+=1
 # Independently reconstruct the main quoted group summaries directly from CSV.
 summary=[]
 for arm in ('baseline','branch_interval','pair_rank'):
  a=[r for r in rows if r['arm']==arm and r['group']=='bad']
  total=sum(int(r['fp']) for r in a);near=sum(int(r['fp_distance_le1']) for r in a)
  summary.append(dict(arm=arm,n_images=len(a)//3,near1_FP_pooled_share=near/total,
   macro_thin_recall=sum(float(r['thin_skeleton_recall']) for r in a)/len(a)))
 audit=dict(status='PASS',OpenCV_independent_rows=checked,output_hashes_verified=len(v['output_sha256']),
 summaries=summary,scope='Independent OpenCV precise EDT/connected-components vs SciPy pipeline for seed23 all120images x3arms; all2160 archived confusion rows already checked by primary analysis',
 source_sha256=sha(__file__),new_training_runs=0,model_forward_passes=0,optimizer_steps=0)
 with (OUT/'INDEPENDENT_VERIFICATION.json').open('x',encoding='utf-8') as f:json.dump(audit,f,indent=2,ensure_ascii=False)
 print(json.dumps(audit),flush=True)
if __name__=='__main__':main()
