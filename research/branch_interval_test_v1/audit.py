"""Independent cohort/CSV arithmetic and archived-baseline verification."""
from pathlib import Path
import csv,json,hashlib,statistics as st
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'artifacts/branch_interval_test_v1_2026-11-28'

def read(p):return json.loads(p.read_text(encoding='utf-8'))
def rows(p):
 with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def equal(a,b,label):
 if abs(float(a)-float(b))>1e-12:raise RuntimeError(label+': '+str((a,b)))

v=read(OUT/'VERIFICATION.json');assert v['status']=='PASS'
for name,digest in v['output_sha256'].items():
 if sha(OUT/name)!=digest:raise RuntimeError('Output digest mismatch: '+name)
r=rows(OUT/'per_image.csv');assert len(r)==3675
assert len({(x['dataset'],x['arm'],x['seed'],x['file']) for x in r})==3675
for q in r:
 tp,fp,fn=[int(q[k]) for k in ('tp','fp','fn')]
 equal(q['dice'],1 if 2*tp+fp+fn==0 else 2*tp/(2*tp+fp+fn),'Dice from confusion counts')
 equal(q['precision'],tp/max(1,tp+fp),'Precision from confusion counts')
 equal(q['recall'],tp/max(1,tp+fn),'Recall from confusion counts')
 equal(q['long_missed_fraction_ge8'],int(q['long_missed_points_ge8'])/max(1,int(q['core_points'])),'Run fraction from point counts')
 assert int(q['long_missed_points_ge16'])<=int(q['long_missed_points_ge8'])<=int(q['long_missed_points_ge3'])<=int(q['missed_core_points'])<=int(q['core_points'])
checks=0;baseline_rows=0
for dataset,expected in [('FIVES198',198),('FIVES200',200),('HRF',45)]:
 source='HRF' if dataset=='HRF' else 'FIVES'
 selected=[x for x in r if x['dataset']==source and (dataset!='FIVES198' or x['file'] not in ('23_A.png','48_A.png'))]
 assert len(selected)==15*expected
 s=read(OUT/dataset/'RESULTS.json')
 if dataset=='FIVES198':assert len({x['file'] for x in selected if x['group']=='bad'})==67
 groups={'all':lambda x:True,'bad':lambda x:x['group']=='bad','good':lambda x:x['group']=='good'}
 if dataset=='HRF':groups={k:v for k,v in groups.items() if k=='all'}
 for desc in s['descriptive']:
  if desc['group'] not in groups:continue
  values=[float(x[desc['metric']]) for x in selected if x['arm']==desc['arm'] and groups[desc['group']](x)]
  equal(st.mean(values),desc['mean'],'Independent arm/group mean');checks+=1
  for seed,mean in zip([23,42,7],desc['seed_means']):
   a=[float(x[desc['metric']]) for x in selected if x['arm']==desc['arm'] and int(x['seed'])==seed and groups[desc['group']](x)]
   equal(st.mean(a),mean,'Independent seed mean');checks+=1
 for effect in s['effects']:
  if effect['group'] not in groups:continue
  a,b=effect['contrast'].split('-');sub=[x for x in selected if groups[effect['group']](x)]
  left={(x['seed'],x['file']):float(x[effect['metric']]) for x in sub if x['arm']==a}
  right={(x['seed'],x['file']):float(x[effect['metric']]) for x in sub if x['arm']==b}
  assert left.keys()==right.keys() and len(left)==effect['n_images']*3
  equal(st.mean(left[k]-right[k] for k in left),effect['estimate'],'Independent paired contrast');checks+=1
  assert effect['ci_low']<=effect['ci_high']
 for seed in [23,42,7]:
  part='eval45' if dataset=='HRF' else ('eval198' if dataset=='FIVES198' else 'eval200')
  olddir=ROOT/'artifacts/quality_conditioning_v1/architecture_validation_v1/A2'/f'seed{seed}'/source/part
  old={x['file']:x for x in rows(olddir/'per_image.csv')}
  for row in selected:
   if row['arm']!='baseline' or int(row['seed'])!=seed:continue
   for key in ('dice','cldice')+ (('full_frame_dice','full_frame_cldice') if dataset=='HRF' else ()):
    equal(row[key],old[row['file']][key],'Archived baseline metric reproduction')
   baseline_rows+=1
result=dict(status='PASS',confusion_and_run_count_rows=3675,independent_mean_and_contrast_checks=checks,
 archived_baseline_metric_rows_checked=baseline_rows,all_published_output_hashes_verified=True,
 original_verification_sha256=sha(OUT/'VERIFICATION.json'),audit_source_sha256=sha(Path(__file__)),
 new_training_runs=0,optimizer_steps=0,additional_model_forward_passes=0,
 scope='Independent CSV/count/group arithmetic, canonical198 membership, paired contrasts and old per-image baseline metrics; CI algorithm uses prechecked frozen primitives, not an independent patient-level inference.')
with (OUT/'INDEPENDENT_VERIFICATION.json').open('x',encoding='utf-8') as f:json.dump(result,f,indent=2)
print(json.dumps(result))
