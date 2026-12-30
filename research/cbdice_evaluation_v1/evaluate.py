"""Append-only cbDice completion, validation and exploratory FIVES/HRF evaluation."""
from pathlib import Path
import sys,json,csv,time,gc,hashlib,ctypes
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'benchmark'))
import numpy as np,cv2,torch
from scipy import ndimage as ndi
from research.validation_error_localization_v1.analyze import read,sha,csvread,write,csvwrite,require,selfcheck as local_checks
from research.quality_conditioning_v1.prototype_v1.metadata import load_frozen_contract
from research.quality_conditioning_v1.architecture_evaluation_v1.evaluation import cohort_records,decode_record,source_binding
from research.quality_conditioning_v1.architecture_evaluation_v1.contract import PROTOCOL,verify_protocol
from research.quality_conditioning_v1.architecture_validation_v1.model import QualityUnetPlusPlus
from research.branch_interval_diagnostic_v1.diagnose import masks_to_paths
from research.branch_interval_test_v1.evaluate import measure as structural_measure,checks as structural_checks
from research.final_eval_v1.statistics import bootstrap_cells,combine_cells
from research.six_loss_three_seed_validation_v1 import evaluate as val_module
from utils.training_state import environment
HERE=Path(__file__).resolve().parent
OUT=ROOT/'artifacts/cbdice_evaluation_v1_2026-12-01'
OLDVAL=ROOT/'artifacts/six_loss_three_seed_validation_v1_2026-11-30'
OLDTEST=ROOT/'artifacts/branch_interval_test_v1_2026-11-28'
ARMS=('baseline','clce','scnp_joint','branch_point','branch_interval','pair_rank','cbdice')
SEEDS=(23,42,7)
METRICS=('dice','precision','recall','cldice','thin_skeleton_recall','long_missed_fraction_ge8',
 'fp_component_merge_proxy','component_count_abs_error','hole_count_abs_error',
 'long_missed_fraction_ge3','long_missed_fraction_ge16','full_frame_dice','full_frame_cldice')
CONTRASTS=tuple((a,'baseline') for a in ARMS[1:])+tuple((a,'cbdice') for a in ARMS[1:-1])+(('branch_interval','branch_point'),)
PROTECTED={}
def bind(p,expected=None):
 p=Path(p).resolve();key=str(p)
 actual=PROTECTED.get(key)
 if actual is None:actual=sha(p);PROTECTED[key]=actual
 require(expected is None or actual==expected,'Changed protected input:'+key)
 return actual
def progress(stage,**extra):
 value=dict(stage=stage,updated_utc=datetime.now(timezone.utc).isoformat(),**extra)
 tmp=OUT/'STATUS.tmp';tmp.write_text(json.dumps(value,indent=2),encoding='utf-8');tmp.replace(OUT/'STATUS.json')
 print(json.dumps(value),flush=True)
def registry():
 old=read(OLDVAL/'REGISTRY.json')
 require(len(old)==18 and {(r['arm'],r['seed']) for r in old}=={(a,s) for a in ARMS[:-1] for s in SEEDS},'Incomplete old controls')
 statuspath=ROOT/'operations/cbdice_reference_v1_2026-11-30/STATUS.json';status=read(statuspath);bind(statuspath)
 require(status['state']=='TRAININGS_COMPLETE_PENDING_VALIDATION' and len(status['completed'])==3,'cbDice series incomplete')
 entries=[dict(r) for r in old]
 for r in status['completed']:
  entries.append(dict(arm='cbdice',seed=r['seed'],run=r['run'],
   checkpoint=str(Path(r['run'])/'FIVES/BranchObjective/checkpoint-best.pth'),
   checkpoint_sha256=r['best_sha256'],best_epoch=r['best_epoch'],summary_sha256=r['summary_sha256']))
 records=[]
 for r in entries:
  run=Path(r['run']);summary=read(run/'training_summary.json');identity=read(run/'run_identity.json');cfg=identity['config']
  val=csvread(run/'val_metrics.csv');opt=csvread(run/'optimizer_steps.csv')
  require(summary['status']=='NORMAL_COMPLETION' and summary['normal_exit']==0 and summary['last_epoch']==70,'Training did not finish normally')
  require(all([int(x['epoch']) for x in a]==list(range(1,71)) for a in (val,opt)),'CSV epoch sequence differs')
  totals={k:sum(int(x[k]) for x in opt) for k in ('attempts','successful_updates','amp_skipped')}
  require(totals==summary.get('optimizer_totals',summary.get('optimizer_step_totals')),'Summary counters differ')
  require(totals['attempts']==8400 and all(int(x['attempts'])==int(x['planned_attempts'])==120 and int(x['successful_updates'])+int(x['amp_skipped'])==120 for x in opt),'Optimizer budget differs')
  require(cfg['seed']==r['seed'] and cfg['random_seed']==55 and cfg['size']==512 and cfg['batch_size']==4 and cfg['epochs']==70 and cfg['amp'] and not cfg['clahe'] and not cfg['tta'],'Training configuration differs')
  require(cfg['optimizer']==dict(type='Adam',args=dict(lr=.0001,weight_decay=.00001)) and cfg['lr_scheduler']==dict(type='CosineAnnealingLR',args=dict(T_max=70)),'Optimizer or scheduler differs')
  require(Path(cfg['dataset']['path']).resolve()==(ROOT/'data/FIVES').resolve() and cfg['model']['type']=='QualityUnetPlusPlus','Dataset or model differs')
  base=next(x for x in old if x['arm']=='baseline' and x['seed']==r['seed'])
  bv=csvread(Path(base['run'])/'val_metrics.csv');bs=read(Path(base['run'])/'training_summary.json')
  require(all(int(x['draws'])==480 and x['draw_order_sha256']==b['draw_order_sha256'] and x['geometry_sha256']==b['geometry_sha256'] for x,b in zip(val,bv)),'Training order/geometry differ')
  init=summary.get('initialization_sha256',summary.get('base_initialization_sha256'))
  require(init==bs['base_initialization_sha256'] and summary['post_initialization_rng_sha256']==bs['post_initialization_rng_sha256'],'Seed initialization/RNG pairing differs')
  ck=Path(r['checkpoint']).parent;pointer=read(ck/'resume.json')
  require(pointer['best']['epoch']==summary['best_epoch']==r['best_epoch'] and pointer['last']['epoch']==70,'Checkpoint pointers differ')
  bind(r['checkpoint'],r['checkpoint_sha256'])
  for role,alias in [('best','checkpoint-best.pth'),('last','checkpoint-epoch70.pth')]:
   bind(ck/pointer[role]['file'],pointer[role]['sha256']);bind(ck/alias,pointer[role]['sha256'])
  for p in [run/'config.yaml',run/'run_identity.json',run/'training_summary.json',run/'val_metrics.csv',run/'optimizer_steps.csv',ck/'resume.json']:bind(p)
  if 'summary_sha256' in r:bind(run/'training_summary.json',r['summary_sha256'])
  for p,h in cfg.get('branch',{}).get('sources',{}).items():bind(p,h)
  chosen=next(x for x in val if int(x['epoch'])==r['best_epoch'])
  require(float(chosen['F1'])==summary['best_validation_F1'] and r['best_epoch']==next(int(x['epoch']) for x in val if float(x['F1'])==max(float(y['F1']) for y in val)),'Legacy best checkpoint selection differs')
  if r['arm']=='cbdice':
   b=cfg['branch'];require(b['official_commit']=='e794eba2f2a05f61f6861920e204805470599b46' and b['alpha']==b['beta']==1 and b['coefficient']==.25 and b['topology_preserving'] and b['EDT_backend']=='SciPy_CPU_per_image_exact','cbDice loss version differs')
  records.append(dict(arm=r['arm'],seed=r['seed'],run=str(run),checkpoint=r['checkpoint'],checkpoint_sha256=r['checkpoint_sha256'],best_epoch=r['best_epoch'],legacy_F1=float(chosen['F1']),selected_validation_row=chosen,optimizer_totals=totals))
 return records
def checked_old(folder):
 v=read(folder/'VERIFICATION.json');require(v['status']=='PASS','Prior evaluation not verified')
 audit=read(folder/'INDEPENDENT_VERIFICATION.json');require(audit['status']=='PASS','Prior independent audit missing')
 for name in ('REGISTRY.json','RESULTS.json','per_image.csv'):
  bind(folder/name,v['output_sha256'][name])
 bind(folder/'VERIFICATION.json');bind(folder/'INDEPENDENT_VERIFICATION.json')
 return read(folder/'RESULTS.json')['inference']
def reuse(receipt,record,names,dataset,folder):
 require(receipt['checkpoint_sha256']==record['checkpoint_sha256'] and receipt['best_epoch']==record['best_epoch'],'Reused checkpoint differs')
 p=Path(receipt['prediction_path']);relative=str(p.relative_to(folder)) if p.is_relative_to(folder) else None
 if relative:require(read(folder/'VERIFICATION.json')['output_sha256'][relative]==receipt['prediction_sha256'],'Archive provenance differs')
 bind(p,receipt['prediction_sha256'])
 with np.load(p,allow_pickle=False) as z:
  require(z['files'].tolist()==names and z['probabilities'].shape==(len(names),512,512) and z['probabilities'].dtype==np.uint8,'Prediction membership/grid/type differs')
 return dict(**receipt,cohort=dataset,reused=True)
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
 started=time.monotonic();require(not OUT.exists(),'Fresh output required')
 torch.set_num_threads(2);cv2.setNumThreads(1);torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
 checks=dict(local=local_checks(),structural=structural_checks())
 verify_protocol();records=registry();valreceipts=checked_old(OLDVAL);testreceipts=checked_old(OLDTEST)
 for p,h in source_binding().items():bind(p,h)
 freeze=read(PROTOCOL/'FREEZE.json')
 for k in ('files','original_source_files','external_files'):
  for p,h in freeze[k].items():bind(p,h)
 for p in HERE.glob('*'):
  if p.is_file():bind(p)
 for p in [ROOT/'data/quality.csv',ROOT/'data/splits/A_raw_seed23_split55/split.json',ROOT/'data/splits/A_raw_seed23_split55/dataset_order.csv']:bind(p)
 require(torch.cuda.is_available() and torch.cuda.mem_get_info()[0]>3*1024**3,'CUDA memory insufficient')
 OUT.mkdir();(OUT/'predictions').mkdir();(OUT/'validation_new').mkdir();(OUT/'validation_new/predictions').mkdir()
 plan=read(HERE/'PLAN.json');plan.update(frozen_utc=datetime.now(timezone.utc).isoformat(),selfchecks=checks,script_sha256=sha(__file__))
 write(OUT/'PLAN.json',plan);write(OUT/'REGISTRY.json',records)
 progress('PREFLIGHT_PASS',models=21,new_validation_models=3,new_test_models=6)
 contract=load_frozen_contract(ROOT);meta={r['file']:r for r in csvread(ROOT/'data/quality.csv') if r['split']=='train'}
 frozen={r['file']:r for r in csvread(ROOT/'data/splits/A_raw_seed23_split55/dataset_order.csv')}
 valnames=sorted(contract.val_names);cohorts={'VAL':[]}
 for n in valnames:
  image=ROOT/'data/FIVES/train/Original'/n;gt=ROOT/'data/FIVES/train/Ground truth'/n
  bind(image,frozen[n]['image_sha256']);bind(gt,frozen[n]['mask_sha256'])
  cohorts['VAL'].append(dict(meta[n],image=str(image),gt=str(gt),fov=None))
 for dataset in ('FIVES','HRF'):
  cohort,files=cohort_records(dataset);cohorts[dataset]=cohort
  for p,h in files.items():bind(p,h)
 require(len(cohorts['VAL'])==120 and len(cohorts['FIVES'])==200 and len(cohorts['HRF'])==45,'Unexpected cohort')
 write(OUT/'COHORTS.json',cohorts)
 receipts=[];runtime=environment('cuda');val_module.OUT=OUT/'validation_new'
 for record in records:
  a,s=record['arm'],record['seed']
  if a!='cbdice':
   old=next(r for r in valreceipts if (r['arm'],r['seed'])==(a,s))
   require(old.get('input_memory_format')=='contiguous_NCHW','Reused validation layout differs')
   receipts.append(reuse(old,record,valnames,'VAL',OLDVAL))
  else:
   predictions,r=val_module.predict(record,contract,valnames,runtime);del predictions
   receipts.append(dict(**r,cohort='VAL',reused=False))
   progress('VALIDATION_PREDICTED',arm=a,seed=s)
  for dataset in ('FIVES','HRF'):
   names=[x['file'] for x in cohorts[dataset]]
   if a in ARMS[:5]:
    old=next(r for r in testreceipts if (r['dataset'],r['arm'],r['seed'])==(dataset,a,s))
    receipts.append(reuse(old,record,names,dataset,OLDTEST))
   else:
    receipts.append(predict_test(record,dataset,cohorts[dataset],runtime));progress('TEST_PREDICTED',dataset=dataset,arm=a,seed=s)
 write(OUT/'INFERENCE.json',receipts);write(OUT/'INPUTS.json',dict(protected_before=PROTECTED))
 data=[]
 for dataset in ('VAL','FIVES','HRF'):data+=table(dataset,cohorts[dataset],receipts)
 require(len(data)==7665,'Expected365x21 unique rows');csvwrite(OUT/'per_image.csv',data)
 results={}
 for dataset in ('VAL','FIVES198','FIVES200','HRF'):
  source='FIVES' if dataset.startswith('FIVES') else dataset
  cohort=[x for x in cohorts[source] if dataset!='FIVES198' or x['file'] not in ('23_A.png','48_A.png')]
  names={x['file'] for x in cohort};part=[x for x in data if x['dataset']==source and x['file'] in names]
  require(len(names)=={'VAL':120,'FIVES198':198,'FIVES200':200,'HRF':45}[dataset],'Primary/sensitivity cohort differs')
  if dataset in ('VAL','FIVES198'):require(sum(int(x['any_bad']) for x in cohort)=={'VAL':28,'FIVES198':67}[dataset],'Quality counts differ')
  result=statistics(part,cohort,dataset);results[dataset]=result
  folder=OUT/dataset;folder.mkdir();write(folder/'RESULTS.json',result)
  csvwrite(folder/'descriptive.csv',[{**r,'seed_means':json.dumps(r['seed_means'])} for r in result['descriptive']])
  csvwrite(folder/'effects.csv',[{**r,'seed_effects':json.dumps(r['seed_effects']),'cell_counts':json.dumps(r['cell_counts'])} for r in result['effects']])
  progress('COHORT_ANALYZED',cohort=dataset)
 write(OUT/'RESULTS.json',dict(status='COMPLETE_PENDING_AUDIT',models=21,unique_image_model_rows=len(data),new_validation_image_forwards=360,new_FIVES_test_image_forwards=1200,new_HRF_image_forwards=270,new_training_runs=0,optimizer_steps=0,TTA=False,elapsed_seconds=time.monotonic()-started,inference=receipts))
 for p,h in PROTECTED.items():require(sha(p)==h,'Protected input changed during evaluation:'+p)
 write(OUT/'VERIFICATION.json',dict(status='PASS',models=21,rows=len(data),training_full70_checked=21,training_trace_pairing=True,initialization_rng_pairing=True,best_final_and_alias_hashes=True,protected_files_unchanged=len(PROTECTED),legacy_F1_and_image_Dice_replay_new_models=3,prior_control_metrics_reproduced=True,checks=checks,
  output_sha256={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and p.name!='STATUS.json'}))
 progress('COMPLETE_PENDING_INDEPENDENT_AUDIT',rows=len(data),elapsed_seconds=time.monotonic()-started)
if __name__=='__main__':
 try:
  ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
  main()
 except Exception as e:
  if OUT.exists():progress('FAILED',error=repr(e))
  raise
 finally:ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
