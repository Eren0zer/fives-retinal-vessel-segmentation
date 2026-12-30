"""Frozen six-model normalization evaluation: FIVES200/198 and HRF45, no tuning or training."""
from pathlib import Path
from datetime import datetime,timezone
import json,csv,time,gc,math,hashlib
import numpy as np,cv2,torch
from scipy import ndimage as ndi
from ruamel.yaml import YAML
from research.normalization_selection_v1.data import transform
from research.normalization_selection_v1.common import verify_files
from research.quality_conditioning_v1.architecture_validation_v1.model import QualityUnetPlusPlus
from research.quality_conditioning_v1.architecture_evaluation_v1.evaluation import cohort_records,decode_record,source_binding
from research.quality_conditioning_v1.architecture_evaluation_v1.contract import PROTOCOL,verify_protocol
from research.branch_interval_diagnostic_v1.diagnose import masks_to_paths
from research.branch_interval_test_v1.evaluate import measure,checks as structural_checks
from research.normalization_test_v1.statistics import statistics,METRICS
from utils.training_state import environment
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent
OUT=ROOT/'artifacts/normalization_test_v1_2026-12-04';VAL=ROOT/'artifacts/normalization_selection_v1_2026-12-03/validation_comparison'
TRAIN=ROOT/'research/normalization_selection_v1';PROTECTED={}
ARMS=('raw','imagenet');SEEDS=(23,42,7)

def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(4194304),b''):h.update(b)
 return h.hexdigest()
def require(c,t):
 if not c:raise ValueError(t)
def write(p,d):
 with Path(p).open('x',encoding='utf-8') as f:json.dump(d,f,indent=2,ensure_ascii=False,allow_nan=False)
def csvwrite(p,rows):
 with Path(p).open('x',encoding='utf-8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def bind(p,expected=None):
 p=Path(p).resolve();key=str(p);actual=PROTECTED.get(key)
 if actual is None:actual=sha(p);PROTECTED[key]=actual
 require(expected is None or actual==expected,'Protected input differs: '+key)
 return actual

def progress(stage,**extra):
 state=dict(stage=stage,updated_utc=datetime.now(timezone.utc).isoformat(),**extra)
 p=OUT/'STATUS.json';temp=OUT/'STATUS.tmp';temp.write_text(json.dumps(state,indent=2),encoding='utf-8');temp.replace(p)
 print(json.dumps(state),flush=True)

def input_array(item,arm):
 x,g,f=decode_record(item)
 transformed=transform(torch.from_numpy(x),arm).numpy()
 array=np.empty_like(x,order='K');array[...]=transformed
 require(array.dtype==np.float32 and array.shape==(3,512,512) and array.strides==x.strides,'Input layout/type changed')
 require(np.isfinite(array).all(),'Nonfinite normalized image')
 if arm=='raw':require(np.array_equal(array,x),'Raw branch changed')
 return array,g,f

def registry():
 v=read(VAL/'INDEPENDENT_VERIFICATION.json');require(v['status']=='PASS_INDEPENDENT_VALIDATION_AUDIT','Validation audit incomplete')
 bind(VAL/'INDEPENDENT_VERIFICATION.json')
 for p,h in v['sources_and_inputs'].items():bind(p,h)
 bind(VAL/'RESULTS.json');bind(TRAIN/'prepared/MATRIX.json');matrix=read(TRAIN/'prepared/MATRIX.json');require(sha(TRAIN/'PLAN.json')==matrix['plan_sha256'],'Training plan changed');bind(TRAIN/'PLAN.json')
 for p,h in matrix['sources'].items():bind(p,h)
 records=[]
 for rec in [x for x in matrix['records'] if x['kind']=='full']:
  run=Path(rec['run']);cfg=YAML(typ='safe').load((run/'config.yaml').read_text());identity=read(run/'run_identity.json');summary=read(run/'training_summary.json');selected=read(run/'selected_validation.json')
  require(cfg==identity['config'] and identity['schema_version']==3,'Run identity/config mismatch')
  require(summary['status']=='NORMAL_COMPLETION' and summary['last_epoch']==70 and summary['optimizer_totals']['attempts']==8400,'Run budget incomplete')
  require(cfg['study']['arm']==rec['arm'] and cfg['seed']==rec['seed'],'Arm/seed differs')
  require(cfg['study']['normalization']==({'mean':[.485,.456,.406],'std':[.229,.224,.225]} if rec['arm']=='imagenet' else None),'Normalization differs')
  folder=run/'FIVES/CE_DiceLoss';pointer=read(folder/'resume.json');best=pointer['best'];last=pointer['last']
  require(best['epoch']==summary['best_epoch']==selected['epoch'] and last['epoch']==70,'Checkpoint selection differs')
  require(bind(run/'run_identity.json')==pointer['run_identity_sha256'],'Identity binding differs')
  checkpoint=folder/'checkpoint-best.pth';bind(checkpoint,best['sha256']);bind(folder/best['file'],best['sha256']);bind(folder/'checkpoint-epoch70.pth',last['sha256']);bind(folder/last['file'],last['sha256'])
  for name in ('config.yaml','training_summary.json','selected_validation.json','val_metrics.csv','optimizer_steps.csv'):bind(run/name)
  notice=cfg['study'].get('notice')
  if notice:bind(notice['path'],notice['sha256'])
  records.append(dict(arm=rec['arm'],seed=rec['seed'],run=str(run),checkpoint=str(checkpoint),checkpoint_sha256=best['sha256'],best_epoch=best['epoch'],best_validation_macro_dice=selected['macro_dice'],normalization=cfg['study']['normalization']))
 require(len(records)==6 and {(r['arm'],r['seed']) for r in records}=={(a,s) for a in ARMS for s in SEEDS},'Six-model matrix incomplete')
 return records

def prepare_inputs():
 require(not OUT.exists(),'Fresh test output required')
 for p in HERE.iterdir():
  if p.is_file():bind(p)
 records=registry();verify_protocol()
 for p,h in source_binding().items():bind(p,h)
 freeze=read(PROTOCOL/'FREEZE.json')
 for key in ('files','original_source_files','external_files'):
  for p,h in freeze[key].items():bind(p,h)
 cohorts={}
 for dataset in ('FIVES','HRF'):
  cohort,files=cohort_records(dataset);cohorts[dataset]=cohort
  for p,h in files.items():bind(p,h)
 require(len(cohorts['FIVES'])==200 and len(cohorts['HRF'])==45,'Cohort size changed')
 require(sum(int(x['any_bad']) for x in cohorts['FIVES'] if x['file'] not in ('23_A.png','48_A.png'))==67,'Low quality membership changed')
 return records,cohorts

def selfchecks(cohorts):
 result=structural_checks()
 from munch import Munch
 from research.normalization_selection_v1.data import NormalizationFIVES
 from research.quality_conditioning_v1.prototype_v1.metadata import load_frozen_contract
 contract=load_frozen_contract(ROOT);names=list(contract.val_names[:2]);images=[str(ROOT/'data/FIVES/train/Original'/n) for n in names];masks=[str(ROOT/'data/FIVES/train/Ground truth'/n) for n in names]
 for arm in ARMS:
  cfg=Munch.fromDict(dict(size=512,clahe=False,quality_aug=False,study=dict(arm=arm)))
  data=NormalizationFIVES(cfg,images,masks,contract,mode='val')
  for i,n in enumerate(names):
   item=dict(image=images[i],gt=masks[i],fov=None);array,g,f=input_array(item,arm);actual=data[i]
   require(torch.equal(torch.from_numpy(array),actual['image']),'Training/evaluation normalization differs')
   require(np.array_equal(g,actual['mask'][0].numpy()>.5),'Evaluation target differs')
 for dataset in ('FIVES','HRF'):
  raw,_,_=input_array(cohorts[dataset][0],'raw');norm,_,_=input_array(cohorts[dataset][0],'imagenet')
  require(raw.strides==norm.strides and not np.array_equal(raw,norm),'Branch transformation missing')
 result.update(training_inference_transform_exact_pairs=4,test_layout_pairs=2,status='PASS')
 return result

def load_model(record,runtime):
 state=torch.load(record['checkpoint'],map_location='cpu',weights_only=False,mmap=True)
 require(state['schema_version']==3 and state['epoch']==record['best_epoch']==state['best_epoch'],'Selected checkpoint epoch/schema differs')
 require(state['selection']=='unrounded per-image validation macro Dice; strict greater-than; earliest tie','Selection policy changed')
 require(state['best_score']==record['best_validation_macro_dice'],'Checkpoint score differs')
 require(state['config']['study']['arm']==record['arm'] and state['config']['seed']==record['seed'],'Checkpoint arm/seed differs')
 require(all(state['environment'][k]==runtime[k] for k in ('python','torch','numpy','packages')),'Runtime dependency versions changed')
 model=QualityUnetPlusPlus('A2');model.load_state_dict(state['state_dict'],strict=True);del state
 return model.cuda().eval()

def predict(model,record,dataset,cohort):
 started=time.monotonic();probabilities=[];strides=None
 with torch.inference_mode():
  for item in cohort:
   array,_,_=input_array(item,record['arm']);tensor=torch.from_numpy(array[None]).cuda()
   with torch.autocast(device_type='cuda',enabled=True):prob=model(tensor).sigmoid()
   a=prob[0,0].float().cpu().numpy();require(a.shape==(512,512) and np.isfinite(a).all(),'Invalid model probability')
   q=np.rint(a*255).astype(np.uint8);require(np.array_equal(q>=128,a>=.5),'Probability quantization changed decisions');probabilities.append(q)
   strides=list(tensor.stride())
 path=OUT/'predictions'/f'{dataset}_{record["arm"]}_seed{record["seed"]}.npz'
 with path.open('xb') as f:np.savez_compressed(f,files=np.array([x['file'] for x in cohort]),probabilities=np.stack(probabilities))
 return dict(cohort=dataset,arm=record['arm'],seed=record['seed'],best_epoch=record['best_epoch'],checkpoint_sha256=record['checkpoint_sha256'],prediction_path=str(path),prediction_sha256=sha(path),images=len(cohort),
  normalization=record['normalization'],batch_size=1,AMP=True,threshold=.5,TTA=False,input_cuda_strides=strides,input_layout='Identical archive-derived CHW physical layout for both arms',elapsed_seconds=time.monotonic()-started)

def baseline_replay(cohorts,runtime):
 from research.cross_section_test_v2.evaluate import replay_baseline
 provenance=read(HERE/'REUSE_PROVENANCE.json');bind(replay_baseline.__code__.co_filename,provenance['statistics_source_sha256'])
 path=ROOT/'artifacts/cross_section_test_v2_2026-12-02/INFERENCE.json';bind(path);archive=read(path);result=[]
 registry_path=ROOT/'artifacts/cross_section_test_v2_2026-12-02/REGISTRY.json';bind(registry_path)
 record=next(x for x in read(registry_path) if x['arm']=='baseline' and x['seed']==23)
 for dataset in ('FIVES','HRF'):
  receipt=next(x for x in archive if x['arm']=='baseline' and x['seed']==23 and x.get('cohort')==dataset)
  bind(receipt['prediction_path'],receipt['prediction_sha256']);bind(record['checkpoint'],record['checkpoint_sha256'])
  result.append(replay_baseline(record,cohorts[dataset],receipt,runtime))
 return dict(status='PASS',checks=result,additional_forward_passes=2,not_new_training=True)

def measure_all(cohorts,receipts):
 allrows=[]
 for dataset,cohort in cohorts.items():
  for seed in SEEDS:
   cache={}
   for receipt in receipts:
    if receipt['cohort']!=dataset or receipt['seed']!=seed:continue
    require(sha(receipt['prediction_path'])==receipt['prediction_sha256'],'Prediction artifact changed')
    with np.load(receipt['prediction_path'],allow_pickle=False) as z:
     require(z['files'].tolist()==[x['file'] for x in cohort] and z['probabilities'].dtype==np.uint8,'Prediction cohort/type changed');cache[receipt['arm']]=z['probabilities'].copy()
   require(set(cache)==set(ARMS),'Missing prediction arm')
   for i,item in enumerate(cohort):
    _,g,f=decode_record(item);gg=g&f;graph=masks_to_paths(gg);radius=ndi.distance_transform_edt(gg);thin=graph[0]&(radius<=1.5);nt=int(thin.sum());require(nt>0,'Empty thin-skeleton support')
    for arm in ARMS:
     prob=cache[arm][i];metrics=measure(prob,g,f,graph);p=(prob>=128)&f
     metrics.update(thin_skeleton_points=nt,thin_skeleton_detected=int((thin&p).sum()),thin_skeleton_recall=int((thin&p).sum())/nt)
     allrows.append(dict(dataset=dataset,arm=arm,seed=seed,file=item['file'],disease=item['disease'],group='external' if dataset=='HRF' else ('bad' if int(item['any_bad']) else 'good'),**{k:item.get(k,'') for k in ('IC','Blur','LC','any_bad')},**metrics))
   del cache;gc.collect();progress('METRICS_COMPUTED',dataset=dataset,seed=seed,rows=len(allrows))
 require(len(allrows)==1470,'Model/image matrix incomplete')
 return allrows

def main():
 started=time.monotonic();torch.set_num_threads(2);cv2.setNumThreads(1);torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
 records,cohorts=prepare_inputs();checks=selfchecks(cohorts)
 require(torch.cuda.is_available() and torch.cuda.mem_get_info()[0]>3*2**30,'Insufficient CUDA margin')
 OUT.mkdir();(OUT/'predictions').mkdir();plan=read(HERE/'PLAN.json');plan.update(started_utc=datetime.now(timezone.utc).isoformat(),selfchecks=checks)
 write(OUT/'PLAN.json',plan);write(OUT/'REGISTRY.json',records);write(OUT/'COHORTS.json',cohorts)
 progress('PRECHECKS_PASSED',models=6,planned_model_image_forwards=1470,new_training_runs=0)
 runtime=environment('cuda');write(OUT/'RUNTIME.json',runtime)
 replay=baseline_replay(cohorts,runtime);write(OUT/'BASELINE_REPLAY.json',replay);receipts=[]
 for record in records:
  model=load_model(record,runtime)
  for dataset in ('FIVES','HRF'):
   receipts.append(predict(model,record,dataset,cohorts[dataset]));progress('PREDICTIONS_WRITTEN',dataset=dataset,arm=record['arm'],seed=record['seed'])
  del model;gc.collect();torch.cuda.empty_cache()
 require(len(receipts)==12,'Prediction bundles incomplete');write(OUT/'INFERENCE.json',receipts)
 table=measure_all(cohorts,receipts);csvwrite(OUT/'per_image.csv',table)
 for dataset in ('FIVES198','FIVES200','HRF'):
  source='FIVES' if dataset.startswith('FIVES') else dataset
  cohort=[x for x in cohorts[source] if dataset!='FIVES198' or x['file'] not in ('23_A.png','48_A.png')]
  names={x['file'] for x in cohort};selected=[x for x in table if x['dataset']==source and x['file'] in names]
  result=statistics(selected,cohort,dataset);directory=OUT/dataset;directory.mkdir();write(directory/'RESULTS.json',result)
  csvwrite(directory/'summary.csv',result['descriptive']);csvwrite(directory/'effects.csv',result['effects']);progress('STATISTICS_WRITTEN',dataset=dataset)
 for p,h in PROTECTED.items():require(sha(p)==h,'Protected input changed during evaluation: '+p)
 write(OUT/'INPUTS.json',dict(protected_before=PROTECTED))
 outputs={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and p.name!='STATUS.json'}
 write(OUT/'VERIFICATION.json',dict(status='PASS',models=6,model_image_rows=1470,new_model_image_forwards=1470,baseline_replay_forwards=2,prediction_bundles=12,
  preprocessing_checks=checks,all_protected_inputs_unchanged=True,output_sha256=outputs,elapsed_seconds=time.monotonic()-started,new_training_runs=0,optimizer_steps=0,TTA=False))
 progress('READY_FOR_INDEPENDENT_AUDIT',elapsed_seconds=time.monotonic()-started)
if __name__=='__main__':main()
