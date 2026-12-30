"""Append-only full evaluation of the three fixed cross-section objectives."""
from pathlib import Path
import sys,json,csv,time,gc,hashlib,ctypes
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'benchmark'))
import numpy as np,cv2,torch
from scipy import ndimage as ndi
from research.cbdice_evaluation_v1 import evaluate as previous
from research.cross_section_validation_v1 import evaluate as validation
from research.validation_error_localization_v1.analyze import read,sha,csvread,write,csvwrite,require,selfcheck as local_checks
from research.quality_conditioning_v1.architecture_evaluation_v1.evaluation import cohort_records,decode_record,source_binding
from research.quality_conditioning_v1.architecture_evaluation_v1.contract import PROTOCOL,verify_protocol
from research.quality_conditioning_v1.architecture_validation_v1.model import QualityUnetPlusPlus
from research.branch_interval_diagnostic_v1.diagnose import masks_to_paths
from research.branch_interval_test_v1.evaluate import measure as structural_measure,checks as structural_checks
from research.final_eval_v1.statistics import bootstrap_cells,combine_cells
from utils.training_state import environment
HERE=Path(__file__).resolve().parent
OUT=ROOT/'artifacts/cross_section_test_v1_2026-12-02'
VAL=ROOT/'artifacts/cross_section_validation_v1_2026-12-02'
PRIOR=ROOT/'artifacts/cbdice_evaluation_v1_2026-12-01'
OLDVAL=VAL
OLDTEST=ROOT/'artifacts/branch_interval_test_v1_2026-11-28'
NEW=('section_bce','section_mass','section_cumulative')
ARMS=('baseline',)+NEW;SEEDS=(23,42,7)
METRICS=previous.METRICS
CONTRASTS=tuple((a,'baseline') for a in NEW)+(('section_cumulative','section_bce'),('section_cumulative','section_mass'))
PROTECTED={}
def bind(p,expected=None):
 p=Path(p).resolve();key=str(p);digest=PROTECTED.get(key)
 if digest is None:digest=sha(p);PROTECTED[key]=digest
 require(expected is None or digest==expected,'Changed protected input:'+key)
 return digest
def progress(stage,**extra):
 state=dict(stage=stage,updated_utc=datetime.now(timezone.utc).isoformat(),**extra)
 tmp=OUT/'STATUS.tmp';tmp.write_text(json.dumps(state,indent=2),encoding='utf-8');tmp.replace(OUT/'STATUS.json')
 print(json.dumps(state),flush=True)
def configure():
 require(not OUT.exists(),'Fresh evaluation destination required')
 binding=read(HERE/'BINDING.json')
 for p,h in binding['sources'].items():bind(p,h)
 verify_protocol()
 validation.bind=bind
 records=validation.registry()
 bind(VAL/'FINAL_VERIFICATION.json','3b39d86be3b8fd1aeb6e0a7cef5d7e3d64873b76a5afb1efe3df771c95681b9e')
 v=read(VAL/'FINAL_VERIFICATION.json')
 require(v['status']=='VERIFIED_COMPLETE' and len(records)==12,'Validation incomplete')
 for p,h in v['output_sha256'].items():bind(VAL/p,h)
 for p,h in read(VAL/'INPUTS.json')['protected_before'].items():bind(p,h)
 require(records==read(VAL/'REGISTRY.json'),'Validated registry changed')
 for p,h in source_binding().items():bind(p,h)
 freeze=read(PROTOCOL/'FREEZE.json')
 for k in ('files','original_source_files','external_files'):
  for p,h in freeze[k].items():bind(p,h)
 for p in HERE.iterdir():
  if p.is_file():bind(p)
 return records
def reuse(r,record,names,dataset):
 require(r['checkpoint_sha256']==record['checkpoint_sha256'] and r['best_epoch']==record['best_epoch'],'Archive checkpoint differs')
 bind(r['prediction_path'],r['prediction_sha256'])
 with np.load(r['prediction_path'],allow_pickle=False) as z:
  require(z['files'].tolist()==names and z['probabilities'].shape==(len(names),512,512) and z['probabilities'].dtype==np.uint8,'Archived membership/grid/type differs')
 return dict(**r,cohort=dataset,reused=True)
def replay_baseline(record,cohort,receipt,runtime):
 state=torch.load(record['checkpoint'],map_location='cpu',weights_only=False,mmap=True)
 require(state['epoch']==record['best_epoch'] and all(state['environment'][k]==runtime[k] for k in ('python','torch','numpy','packages')),'Baseline environment differs')
 model=QualityUnetPlusPlus('A2');model.load_state_dict(state['state_dict'],strict=True);del state;model=model.cuda().eval()
 x,_,_=decode_record(cohort[0]);tensor=torch.from_numpy(x[None]).cuda()
 with torch.inference_mode(),torch.autocast(device_type='cuda',enabled=True):p=model(tensor).sigmoid()
 q=np.rint(p.float()[0,0].cpu().numpy()*255).astype(np.uint8)
 with np.load(receipt['prediction_path'],allow_pickle=False) as z:require(np.array_equal(q,z['probabilities'][0]),'Archived baseline byte replay differs')
 result=dict(dataset=receipt['cohort'],seed=record['seed'],file=cohort[0]['file'],identical_uint8_prediction=True,input_strides=list(tensor.stride()),model_forwards=1)
 del model,p,tensor;gc.collect();torch.cuda.empty_cache()
 return result

def predict_test(record,dataset,cohort,runtime):
 state=torch.load(record['checkpoint'],map_location='cpu',weights_only=False,mmap=True)
 require(state['epoch']==record['best_epoch'],'Epoch changed')
 require(all(state['environment'][k]==runtime[k] for k in ('python','torch','numpy','packages')),'Dependency versions differ')
 model=QualityUnetPlusPlus('A2');model.load_state_dict(state['state_dict'],strict=True);del state
 model=model.cuda().eval();predictions=[]
 with torch.inference_mode():
  for item in cohort:
   x,_,_=decode_record(item);tensor=torch.from_numpy(x[None]).cuda()
   # Exact archived batch1 test layout; distinct from validation batch4 NCHW.
   with torch.autocast(device_type='cuda',enabled=True):prob=model(tensor).sigmoid()
   a=prob.float()[0,0].cpu().numpy();require(np.isfinite(a).all() and a.shape==(512,512),'Invalid probability')
   q=np.rint(a*255).astype(np.uint8);require(np.array_equal(q>=128,a>=.5),'Quantization threshold differs');predictions.append(q)
 path=OUT/'predictions'/f'{dataset}_{record["arm"]}_seed{record["seed"]}.npz'
 with path.open('xb') as f:np.savez_compressed(f,files=np.array([r['file'] for r in cohort]),probabilities=np.stack(predictions))
 receipt=dict(cohort=dataset,arm=record['arm'],seed=record['seed'],best_epoch=record['best_epoch'],checkpoint_sha256=record['checkpoint_sha256'],prediction_path=str(path),prediction_sha256=sha(path),images=len(cohort),reused=False,
  batch_size=1,input_layout='Archived decode_record CHW strides -> from_numpy(x[None]); identical for all test controls',input_numpy_strides=list(x.strides),cuda_strides=list(tensor.stride()))
 del model,tensor,prob;gc.collect();torch.cuda.empty_cache()
 return receipt

def table(dataset,cohort,receipts):
 names=[r['file'] for r in cohort];allrows=[]
 oldpath=(OLDVAL if dataset=='VAL' else OLDTEST)/'per_image.csv'
 prior={(x['arm'],int(x['seed']),x['file']):x for x in csvread(oldpath) if dataset=='VAL' or x['dataset']==dataset}
 for seed in SEEDS:
  cache={}
  for r in receipts:
   if r['cohort']!=dataset or r['seed']!=seed:continue
   with np.load(r['prediction_path'],allow_pickle=False) as z:
    require(z['files'].tolist()==names,'Measurement image order differs');cache[r['arm']]=z['probabilities'].copy()
  require(set(cache)==set(ARMS),'Missing predictions')
  for i,item in enumerate(cohort):
   if dataset=='VAL':
    raw=cv2.imread(item['gt'],0);g=cv2.resize(raw,(512,512),interpolation=cv2.INTER_NEAREST)>127;f=np.ones_like(g)
   else:_,g,f=decode_record(item)
   gg=g&f;graph=masks_to_paths(gg);radius=ndi.distance_transform_edt(gg);thin=graph[0]&(radius<=1.5);nt=int(thin.sum())
   require(nt>0,'Thin skeleton missing')
   for a in ARMS:
    q=cache[a][i];m=structural_measure(q,g,f,graph);p=(q>=128)&f
    m.update(thin_skeleton_points=nt,thin_skeleton_detected=int((thin&p).sum()),thin_skeleton_recall=float((thin&p).sum())/nt)
    old=prior.get((a,seed,item['file']))
    if old is not None:
     compare=('dice','precision','recall','thin_skeleton_recall') if dataset=='VAL' else tuple(k for k in m if k in old)
     require(all(abs(float(old[k])-m[k])<1e-12 for k in compare),'Archived per-image metrics differ:'+dataset+':'+a+':'+item['file'])
    row=dict(dataset=dataset,arm=a,seed=seed,file=item['file'],disease=item['disease'],group='external' if dataset=='HRF' else ('bad' if int(item['any_bad']) else 'good'),
     **{k:item.get(k,'') for k in ('IC','Blur','LC','any_bad')},**m)
    allrows.append(row)
  del cache;gc.collect();progress('METRICS_COMPUTED',dataset=dataset,seed=seed,rows=len(allrows))
 return allrows

def statistics(data,cohort,dataset):
 names=sorted(x['file'] for x in cohort);meta={x['file']:x for x in cohort};n=len(names);na=len(ARMS);nm=len(METRICS)
 ix={(x['arm'],x['seed'],x['file']):x for x in data};require(len(data)==len(ix)==n*na*3,'Incomplete model-image matrix')
 values=np.array([[[[ix[a,s,name][k] for k in METRICS] for a in ARMS] for s in SEEDS] for name in names],float);require(np.isfinite(values).all(),'Nonfinite endpoint')
 means=values.mean(1);disease=np.array([meta[x]['disease'] for x in names]);external=dataset=='HRF'
 groups={'all':np.ones(n,bool)};labels=disease
 for d in sorted(set(disease)):groups[d]=disease==d
 if not external:
  bad=np.array([int(meta[x]['any_bad']) for x in names]);labels=np.array([d+'|'+str(q) for d,q in zip(disease,bad)])
  groups.update(bad=bad==1,good=bad==0)
  for d in ('A','D','G','N'):
   for q in (0,1):groups[d+'|'+str(q)]=(disease==d)&(bad==q)
  for k in ('IC','Blur','LC'):groups[k+'_defect']=np.array([int(meta[x][k])==0 for x in names])
 desc=[];effects=[];standardized=[];interaction=[]
 for group,mask in groups.items():
  count=int(mask.sum())
  if not count:continue
  ob,dr,sz=bootstrap_cells(means[mask].reshape(count,-1),labels[mask],n=10000,seed=20261201,batch=128)
  point,draw=combine_cells(ob,dr,sz);point=point.reshape(na,nm);draw=draw.reshape(10000,na,nm)
  for i,a in enumerate(ARMS):
   for j,k in enumerate(METRICS):
    sm=values[mask,:,i,j].mean(0);desc.append(dict(group=group,arm=a,metric=k,n_images=count,mean=float(point[i,j]),seed_means=sm.tolist(),seed_SD=float(sm.std(ddof=1))))
  for a,b in CONTRASTS:
   ia,ib=ARMS.index(a),ARMS.index(b)
   for j,k in enumerate(METRICS):
    sm=(values[mask,:,ia,j]-values[mask,:,ib,j]).mean(0);delta=draw[:,ia,j]-draw[:,ib,j]
    effects.append(dict(group=group,contrast=a+'-'+b,metric=k,n_images=count,estimate=float(point[ia,j]-point[ib,j]),ci_low=float(np.quantile(delta,.025)) if count>1 else None,ci_high=float(np.quantile(delta,.975)) if count>1 else None,seed_effects=sm.tolist(),seed_effect_SD=float(sm.std(ddof=1)),seeds_positive=int((sm>0).sum()),seeds_negative=int((sm<0).sum()),cell_counts=sz,sparse_cell_warning=min(sz.values())<10))
 if not external:
  ob,dr,sz=bootstrap_cells(means.reshape(n,-1),labels,n=10000,seed=20261201,batch=128)
  for q in (0,1):
   cells=[d+'|'+str(q) for d in ('A','D','G','N')]
   if not all(c in sz for c in cells):
    standardized.append(dict(quality=q,available=False,missing_cells=[c for c in cells if c not in sz]));continue
   pt,dd=combine_cells(ob,dr,sz,cells,equal=True);pt=pt.reshape(na,nm);dd=dd.reshape(10000,na,nm)
   for a,b in CONTRASTS:
    ia,ib=ARMS.index(a),ARMS.index(b)
    for k in ('dice','precision','cldice','thin_skeleton_recall'):
     j=METRICS.index(k);delta=dd[:,ia,j]-dd[:,ib,j]
     standardized.append(dict(quality=q,available=True,contrast=a+'-'+b,metric=k,estimate=float(pt[ia,j]-pt[ib,j]),ci_low=float(np.quantile(delta,.025)),ci_high=float(np.quantile(delta,.975)),cell_counts={c:sz[c] for c in cells}))
  qp={q:combine_cells(ob,dr,sz,[c for c in sz if c.endswith('|'+str(q))]) for q in (0,1)}
  pt=(qp[1][0]-qp[0][0]).reshape(na,nm);dd=(qp[1][1]-qp[0][1]).reshape(10000,na,nm)
  for a,b in CONTRASTS:
   ia,ib=ARMS.index(a),ARMS.index(b)
   for k in ('dice','precision','thin_skeleton_recall'):
    j=METRICS.index(k);delta=dd[:,ia,j]-dd[:,ib,j]
    interaction.append(dict(contrast=a+'-'+b,metric=k,quantity='delta_bad_minus_delta_good',estimate=float(pt[ia,j]-pt[ib,j]),ci_low=float(np.quantile(delta,.025)),ci_high=float(np.quantile(delta,.975))))
 return dict(dataset=dataset,n_images=n,arms=list(ARMS),seeds=list(SEEDS),metrics=list(METRICS),descriptive=desc,effects=effects,disease_standardized=standardized,quality_interaction=interaction,
  exploratory=True,confirmatory_p_values=False,bootstrap_replicates=10000,bootstrap_seed=20261201,
  uncertainty='Paired images within disease x quality (FIVES) or disease (HRF); seed metrics averaged per image first. Conditional pointwise CIs; no future-seed/patient clustering/multiplicity coverage.')

def main():
 started=time.monotonic();torch.set_num_threads(2);cv2.setNumThreads(1)
 torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
 checks=dict(local=local_checks(),structural=structural_checks());records=configure()
 require(torch.cuda.is_available() and torch.cuda.mem_get_info()[0]>3*1024**3,'CUDA margin insufficient')
 cohorts={'VAL':read(VAL/'COHORTS.json')}
 for ds in ('FIVES','HRF'):
  cohort,files=cohort_records(ds);cohorts[ds]=cohort
  for p,h in files.items():bind(p,h)
 require([len(cohorts[k]) for k in ('VAL','FIVES','HRF')]==[120,200,45],'Cohort size differs')
 require(sum(int(x['any_bad']) for x in cohorts['VAL'])==28,'VAL quality counts differ')
 require(sum(int(x['any_bad']) for x in cohorts['FIVES'] if x['file'] not in ('23_A.png','48_A.png'))==67,'FIVES198 quality counts differ')
 oldval=read(VAL/'INFERENCE.json');oldtest=read(PRIOR/'INFERENCE.json')
 require(len(oldval)==12 and len(oldtest)==63,'Prediction archive incomplete')
 OUT.mkdir();(OUT/'predictions').mkdir()
 plan=read(HERE/'PLAN.json');plan.update(started_utc=datetime.now(timezone.utc).isoformat(),selfchecks=checks)
 write(OUT/'PLAN.json',plan);write(OUT/'REGISTRY.json',records);write(OUT/'COHORTS.json',cohorts)
 progress('INPUTS_AND_TRAINING_VERIFIED',new_training_runs=0,models=12)
 receipts=[];runtime=environment('cuda');replays=[]
 for r in records:
  a,s=r['arm'],r['seed']
  old=next(x for x in oldval if (x['arm'],x['seed'])==(a,s))
  receipts.append(reuse(old,r,[x['file'] for x in cohorts['VAL']],'VAL'))
  for ds in ('FIVES','HRF'):
   if a=='baseline':
    old=next(x for x in oldtest if x['cohort']==ds and x['arm']==a and x['seed']==s)
    receipt=reuse(old,r,[x['file'] for x in cohorts[ds]],ds);receipts.append(receipt)
    if s==23:replays.append(replay_baseline(r,cohorts[ds],receipt,runtime))
   else:
    receipts.append(predict_test(r,ds,cohorts[ds],runtime))
    progress('NEW_PREDICTIONS_WRITTEN',dataset=ds,arm=a,seed=s)
 require(len(receipts)==36,'Expected12 models x3datasets')
 write(OUT/'BASELINE_REPLAY.json',dict(status='PASS',checks=replays,additional_existing_baseline_forwards=2))
 write(OUT/'INFERENCE.json',receipts)
 data=[]
 for ds in ('VAL','FIVES','HRF'):data+=table(ds,cohorts[ds],receipts)
 require(len(data)==4380,'Expected365x12 unique model/image rows')
 csvwrite(OUT/'per_image.csv',data)
 for ds in ('VAL','FIVES198','FIVES200','HRF'):
  source='FIVES' if ds.startswith('FIVES') else ds
  cohort=[x for x in cohorts[source] if ds!='FIVES198' or x['file'] not in ('23_A.png','48_A.png')]
  names={x['file'] for x in cohort};part=[x for x in data if x['dataset']==source and x['file'] in names]
  require(len(names)==dict(VAL=120,FIVES198=198,FIVES200=200,HRF=45)[ds],'Analysis cohort differs')
  result=statistics(part,cohort,ds)
  if ds=='VAL':
   old=read(VAL/'RESULTS.json')
   for key in ('descriptive','effects','disease_standardized','quality_interaction'):require(result[key]==old[key],'Archived validation statistics differ:'+key)
  folder=OUT/ds;folder.mkdir();write(folder/'RESULTS.json',result)
  csvwrite(folder/'descriptive.csv',[{**r,'seed_means':json.dumps(r['seed_means'])} for r in result['descriptive']])
  csvwrite(folder/'effects.csv',[{**r,'seed_effects':json.dumps(r['seed_effects']),'cell_counts':json.dumps(r['cell_counts'])} for r in result['effects']])
  progress('COHORT_ANALYZED',dataset=ds)
 write(OUT/'RESULTS.json',dict(status='COMPLETE_PENDING_AUDIT',models=12,unique_image_model_rows=4380,new_training_runs=0,optimizer_steps=0,new_validation_image_forwards=0,new_FIVES_test_image_forwards=1800,new_HRF_image_forwards=405,additional_baseline_replay_forwards=2,TTA=False,official_test=True,HRF=True,prior_test_exposure=True,elapsed_seconds=time.monotonic()-started))
 write(OUT/'INPUTS.json',dict(protected_before=PROTECTED))
 for p,h in PROTECTED.items():require(sha(p)==h,'Protected input changed:'+p)
 write(OUT/'VERIFICATION.json',dict(status='PASS',models=12,rows=4380,all9_new_trainings_full70_checked=True,initialization_and70epoch_trace_pairing=True,best_final_journal_alias_hashes=True,baseline_byte_replay=True,archived_validation_statistics_reproduced=True,protected_inputs_unchanged=len(PROTECTED),checks=checks,output_sha256={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and p.name!='STATUS.json'}))
 progress('COMPLETE_PENDING_INDEPENDENT_AUDIT',rows=4380,elapsed_seconds=time.monotonic()-started)
if __name__=='__main__':
 try:main()
 except Exception as e:
  if OUT.exists():progress('FAILED',error=repr(e))
  raise
