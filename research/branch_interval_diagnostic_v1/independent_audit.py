"""Independent binary connected-component verification of the new diagnosis."""
from pathlib import Path
import csv,json,hashlib
import numpy as np,cv2
from scipy import ndimage as ndi
from skimage.morphology import skeletonize
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'artifacts/branch_interval_diagnostic_v1_2026-11-27'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def check(a,b,label):
 if not np.allclose(a,b,rtol=0,atol=1e-12):raise RuntimeError(label+': '+str((a,b)))
r=read(OUT/'RESULTS.json');plan=read(OUT/'PLAN.json');inputs=read(OUT/'INPUTS.json')
with (OUT/'per_image.csv').open(encoding='utf-8') as f:rows=list(csv.DictReader(f))
assert len(rows)==360 and len({(x['seed'],x['file']) for x in rows})==360
gts={};skeletons={};cores={}
for name in inputs['validation_names']:
 gt=cv2.resize(cv2.imread(str(ROOT/'data/FIVES/train/Ground truth'/name),0),(512,512),interpolation=cv2.INTER_NEAREST)>127
 sk=skeletonize(gt,method='zhang')
 deg=ndi.convolve(sk.astype(np.uint8),np.ones((3,3),np.uint8),mode='constant')-sk.astype(np.uint8)
 gts[name]=gt;skeletons[name]=sk;cores[name]=sk & (deg<3)
maxerr=0.;checked=0
for receipt in r['inference']:
 seed=receipt['seed'];path=OUT/f'validation_probabilities_seed{seed}.npz'
 assert sha(path)==receipt['prediction_sha256']
 with np.load(path,allow_pickle=False) as z:
  assert z['probabilities'].shape==(120,512,512) and z['probabilities'].dtype==np.uint8
  assert z['files'].tolist()==inputs['validation_names']
  for name,prob in zip(z['files'].tolist(),z['probabilities']):
   row=next(x for x in rows if int(x['seed'])==seed and x['file']==name)
   gt=gts[name];pred=prob>=128;sk=skeletons[name]
   tp=int((pred & gt).sum());fp=int((pred & ~gt).sum());fn=int((~pred & gt).sum())
   for key,value in [('tp',tp),('fp',fp),('fn',fn),('dice',2*tp/(2*tp+fp+fn)),('recall',tp/(tp+fn)),('precision',tp/(tp+fp))]:
    check(float(row[key]),value,key);maxerr=max(maxerr,abs(float(row[key])-value))
   # Independent of ordered-path traversal: connected components of missed
   # residual skeleton pixels are exactly missed runs on a degree<=2 graph.
   labelled,n=ndi.label(cores[name] & ~pred,structure=np.ones((3,3),np.uint8))
   lengths=np.bincount(labelled.ravel())[1:]
   check(float(row['missed_runs']),n,'run count')
   check(float(row['longest_missed_run']),int(lengths.max()) if n else 0,'longest run')
   check(float(row['branch_missed']),int(lengths.sum()),'missed core pixels')
   for t in (3,8,16):
    points=int(lengths[lengths>=t].sum())
    check(float(row[f'missed_points_in_runs_ge{t}']),points,'long run points')
    check(float(row[f'missed_run_share_ge{t}']),points/max(1,int(lengths.sum())),'long run share')
   checked+=1
for group in ('all','good','bad'):
 selected=[x for x in rows if group=='all' or x['group']==group]
 for key,expected in r['groups'][group]['mean'].items():
  value=float(np.mean([float(x[key]) for x in selected]))
  check(value,expected,'group mean '+key)
  maxerr=max(maxerr,abs(value-expected))
protected={**plan['protected_before'],**inputs['files']}
for path,expected in protected.items():
 if sha(path)!=expected:raise RuntimeError('Protected file changed: '+path)
result={'status':'PASS','rows_independently_recomputed':checked,
 'independent_method':'Connected components of missed junction-excluded skeleton;no import of diagnosis path traversal',
 'checks':'all360 TP/FP/FN/Dice/precision/recall,missed runs,run length>=3/8/16 shares,all group means,all input/checkpoint/source hashes',
 'maximum_numeric_error':maxerr,'protected_files_verified':len(protected),
 'new_prediction_bundles_verified':3,'new_training_runs':0,'official_test_forward_passes':0,
 'audit_source_sha256':sha(__file__),'results_sha256':sha(OUT/'RESULTS.json')}
with (OUT/'INDEPENDENT_VERIFICATION.json').open('x',encoding='utf-8') as f:json.dump(result,f,indent=2)
print(json.dumps(result))
