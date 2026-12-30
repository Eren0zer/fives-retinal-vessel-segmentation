"""Automatic validation-only completion; all seven prior loss references retained."""
from pathlib import Path
import sys,json,csv,time,gc,hashlib
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'benchmark'))
import numpy as np,torch,cv2
from research.cross_section_training_v1.training import OPS,read,sha,require
HERE=Path(__file__).resolve().parent
from research.quality_conditioning_v1.architecture_validation_v1.model import QualityUnetPlusPlus
from research.cbdice_evaluation_v1 import evaluate as metrics
from utils.training_state import environment
from utils.metrics import AverageMeter
OLD=ROOT/'artifacts/cbdice_evaluation_v1_2026-12-01'
OUT=ROOT/'artifacts/cross_section_validation_v1_2026-12-02'
SEEDS=(23,42,7);NEW=('section_bce','section_mass','section_cumulative');ARMS=('baseline',)+NEW
PROTECTED={}
def bind(p,h=None):
 p=Path(p).resolve();key=str(p);digest=PROTECTED.get(key)
 if digest is None:digest=sha(p);PROTECTED[key]=digest
 require(h is None or digest==h,'Changed input:'+key);return digest
def write(p,data):
 with Path(p).open('x',encoding='utf-8') as f:json.dump(data,f,indent=2,ensure_ascii=False,allow_nan=False)
def csvread(p):return list(csv.DictReader(Path(p).open(encoding='utf-8-sig',newline='')))
def status(stage,**extra):
 tmp=OUT/'STATUS.tmp';tmp.write_text(json.dumps(dict(stage=stage,updated_utc=datetime.now(timezone.utc).isoformat(),**extra),indent=2),encoding='utf-8');tmp.replace(OUT/'STATUS.json')
 print(json.dumps(dict(stage=stage,**extra)),flush=True)
def typed(r):
 strings={'dataset','arm','file','disease','group'}
 return {k:(v if k in strings else None if v=='' else int(v) if v.lstrip('-').isdigit() else float(v)) for k,v in r.items()}
def registry():
 s=read(OPS/'STATUS.json')
 require(s['state']=='TRAINING_COMPLETE_VALIDATION_COMPARISON_PENDING' and len(s['completed'])==9,'Nine full runs required')
 oldv=read(OLD/'FINAL_VERIFICATION.json');require(oldv['status']=='VERIFIED_COMPLETE','Previous evaluation not verified')
 for p,h in oldv['all_output_sha256'].items():bind(OLD/p,h)
 bind(OLD/'FINAL_VERIFICATION.json')
 for p,h in read(OLD/'INPUTS.json')['protected_before'].items():bind(p,h)
 oldrecords=read(OLD/'REGISTRY.json')
 baseline=[r for r in oldrecords if r['arm']=='baseline'];require(len(baseline)==3,'Baseline seed matrix missing')
 matrixpath=ROOT/'research/cross_section_training_v1/prepared/MATRIX.json';bind(matrixpath,'5d5f4c278b55d077169bcc5bb3d51196242fac61e428e7b55237479c6fe2cd69');matrix=read(matrixpath)
 require({(r['arm'],r['seed']) for r in s['completed']}=={(a,z) for a in NEW for z in SEEDS},'New run matrix differs')
 records=list(baseline)
 for r in s['completed']:
  run=Path(r['run']);summary=read(run/'training_summary.json');val=csvread(run/'val_metrics.csv');opt=csvread(run/'optimizer_steps.csv');cfg=read(run/'run_identity.json')['config']
  prepared=next(x for x in matrix['records'] if (x['arm'],x['seed'])==(r['arm'],r['seed']))
  require(run==Path(prepared['run']) and sha(prepared['config'])==prepared['sha256'],'Prepared run identity differs')
  require(summary['normal_exit']==0 and summary['status']=='NORMAL_COMPLETION' and summary['last_epoch']==70,'Non-normal completion')
  require(all([int(x['epoch']) for x in a]==list(range(1,71)) for a in (val,opt)),'CSV sequence differs')
  totals={k:sum(int(x[k]) for x in opt) for k in ('attempts','successful_updates','amp_skipped')}
  require(totals==summary['optimizer_totals'] and totals['attempts']==8400 and all(int(x['attempts'])==int(x['planned_attempts'])==120 and int(x['successful_updates'])+int(x['amp_skipped'])==120 for x in opt),'Optimizer counter mismatch')
  base=next(x for x in baseline if x['seed']==r['seed']);bcfg=read(Path(base['run'])/'run_identity.json')['config'];bs=read(Path(base['run'])/'training_summary.json')
  for k in ('seed','random_seed','split_manifest_sha256','dataset_provenance','size','batch_size','num_workers','epochs','amp','optimizer','lr_scheduler','threshold','clahe','tta','preprocessing_id','preprocessing_spec'):
   require(cfg.get(k)==bcfg.get(k),'Shared setting differs:'+k)
  require(cfg['model']==bcfg['model'] and cfg['model']['type']=='QualityUnetPlusPlus','Model differs')
  for k in ('dataset','split_manifest'):
   x=cfg[k]['path'] if k=='dataset' else cfg[k];y=bcfg[k]['path'] if k=='dataset' else bcfg[k]
   require(Path(x).resolve()==Path(y).resolve(),'Dataset/split path differs')
  b=cfg['branch'];require(b['arm']==r['arm'] and b['coefficient']==.005 and b['execution_gate']=='notified_execution','Objective differs')
  require(summary['initialization_sha256']==bs['base_initialization_sha256'] and summary['post_initialization_rng_sha256']==bs['post_initialization_rng_sha256'],'Initialization/RNG pairing differs')
  bv=csvread(Path(base['run'])/'val_metrics.csv')
  require(all(int(x['draws'])==480 and x['draw_order_sha256']==y['draw_order_sha256'] and x['geometry_sha256']==y['geometry_sha256'] for x,y in zip(val,bv)),'All70 data/geometry traces differ')
  cp=run/'FIVES/BranchObjective';ptr=read(cp/'resume.json')
  require(ptr['last']['epoch']==70 and ptr['best']['epoch']==summary['best_epoch'] and ptr['best']['sha256']==summary['best_sha256']==r['best_sha256'] and ptr['last']['sha256']==summary['final_sha256']==r['final_sha256'],'Pointer/hash mismatch')
  bind(run/'run_identity.json',ptr['run_identity_sha256'])
  bind(run/'training_summary.json',r['summary_sha256'])
  for role,alias in [('best','checkpoint-best.pth'),('last','checkpoint-epoch70.pth')]:
   bind(cp/alias,ptr[role]['sha256']);bind(cp/ptr[role]['file'],ptr[role]['sha256'])
  for p in (run/'config.yaml',run/'val_metrics.csv',run/'optimizer_steps.csv',cp/'resume.json'):bind(p)
  for p,h in b['sources'].items():bind(p,h)
  selected=next(x for x in val if int(x['epoch'])==summary['best_epoch'])
  require(float(selected['F1'])==summary['best_validation_F1'] and int(selected['epoch'])==next(int(x['epoch']) for x in val if float(x['F1'])==max(float(a['F1']) for a in val)),'Checkpoint reselection detected')
  records.append(dict(arm=r['arm'],seed=r['seed'],run=str(run),checkpoint=str(cp/'checkpoint-best.pth'),checkpoint_sha256=summary['best_sha256'],best_epoch=summary['best_epoch'],legacy_F1=float(selected['F1']),selected_validation_row=selected,optimizer_totals=totals))
 for p in HERE.glob('*'):
  if p.is_file():bind(p)
 return records

def predict(r,cohort,runtime):
 names=[x['file'] for x in cohort];state=torch.load(r['checkpoint'],map_location='cpu',weights_only=False,mmap=True)
 require(state['epoch']==r['best_epoch'] and all(state['environment'][k]==runtime[k] for k in ('python','torch','numpy','packages')),'Checkpoint epoch/dependency changed')
 model=QualityUnetPlusPlus('A2');model.load_state_dict(state['state_dict'],strict=True);del state;model=model.cuda().eval()
 gen=torch.Generator().manual_seed(56)
 for _ in range(r['best_epoch']):perm=torch.randperm(120,generator=gen).tolist()
 ordered=[names[0]]*120
 # Frozen contract order is not alphabetic order.
 from research.quality_conditioning_v1.prototype_v1.metadata import load_frozen_contract
 contract=load_frozen_contract(ROOT);ordered=[contract.val_names[i] for i in perm]
 meta={x['file']:x for x in cohort};probabilities={};image_scores={};meter=AverageMeter()
 with torch.inference_mode():
  for start in range(0,120,4):
   batch=ordered[start:start+4];images=[];masks=[]
   for n in batch:
    x=cv2.cvtColor(cv2.imread(meta[n]['image']),cv2.COLOR_BGR2RGB);x=cv2.resize(x,(512,512),interpolation=cv2.INTER_NEAREST)
    images.append((x/255.).transpose(2,0,1).astype(np.float32));masks.append(cv2.resize(cv2.imread(meta[n]['gt'],0),(512,512),interpolation=cv2.INTER_NEAREST)>127)
   x=torch.stack([torch.from_numpy(a) for a in images]).cuda();require(x.is_contiguous(),'NCHW expected')
   with torch.autocast(device_type='cuda',enabled=True):z=model(x).sigmoid()
   a=z.float().cpu().numpy()[:,0];require(np.isfinite(a).all(),'Nonfinite prediction');q=np.rint(a*255).astype(np.uint8);p=q>=128;g=np.stack(masks)
   require(np.array_equal(p,a>=.5),'Quantized threshold differs')
   tp=int((p&g).sum());fp=int((p&~g).sum());fn=int((~p&g).sum());pre=tp/max(1,tp+fp);rec=tp/max(1,tp+fn)
   meter.update(float(np.round(2*pre*rec/(pre+rec) if pre+rec else 0.,4)))
   for n,pp,gg in zip(batch,p,g):
    t=int((pp&gg).sum());f=int((pp&~gg).sum());m=int((~pp&gg).sum());image_scores[n]=2*t/max(1,2*t+f+m)
   probabilities.update(zip(batch,q))
 require(float(meter.average)==r['legacy_F1'],'Legacy F1 replay differs')
 for group,key in [('all','image_dice'),('bad','image_bad_dice'),('good','image_good_dice')]:
  selected=[n for n in names if group=='all' or bool(int(meta[n]['any_bad']))==(group=='bad')]
  require(abs(float(np.mean([image_scores[n] for n in selected]))-float(r['selected_validation_row'][key]))<1e-12,'Image Dice training replay differs')
 path=OUT/'predictions'/f'{r["arm"]}_seed{r["seed"]}.npz'
 with path.open('xb') as f:np.savez_compressed(f,files=np.array(names),probabilities=np.stack([probabilities[n] for n in names]))
 receipt=dict(**r,cohort='VAL',prediction_path=str(path),prediction_sha256=sha(path),reused=False,legacy_F1_reproduced=True,image_Dice_reproduced=True,input_memory_format='contiguous_NCHW',batch_size=4,eval_mode=True)
 del model,x,z;gc.collect();torch.cuda.empty_cache();return receipt
def main():
 start=time.monotonic();require(not OUT.exists(),'Fresh validation destination required')
 torch.set_num_threads(2);cv2.setNumThreads(1);torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
 records=registry();cohort=read(OLD/'COHORTS.json')['VAL'];names=[x['file'] for x in cohort];require(names==sorted(names) and len(names)==120,'Validation cohort changed')
 for x in cohort:bind(x['image']);bind(x['gt'])
 oldreceipt=[r for r in read(OLD/'INFERENCE.json') if r['cohort']=='VAL' and r['arm']=='baseline'];require(len(oldreceipt)==3,'Baseline prediction matrix missing')
 for r in oldreceipt:bind(r['prediction_path'],r['prediction_sha256'])
 OUT.mkdir();(OUT/'predictions').mkdir()
 write(OUT/'PLAN.json',read(HERE/'PLAN.json'))
 write(OUT/'REGISTRY.json',records);write(OUT/'COHORTS.json',cohort);status('VALIDATION_INPUTS_VERIFIED')
 receipts=[dict(r,reused=True) for r in oldreceipt];runtime=environment('cuda')
 for r in records:
  if r['arm'] not in NEW:continue
  receipts.append(predict(r,cohort,runtime));status('NEW_MODEL_PREDICTED',seed=r['seed'])
 write(OUT/'INFERENCE.json',receipts)
 data=[typed(r) for r in csvread(OLD/'per_image.csv') if r['dataset']=='VAL' and r['arm']=='baseline'];require(len(data)==360,'Baseline rows missing')
 for receipt in receipts:
  if receipt['arm'] not in NEW:continue
  with np.load(receipt['prediction_path'],allow_pickle=False) as z:
   require(z['files'].tolist()==names,'Prediction order differs');probs=z['probabilities'].copy()
  for item,q in zip(cohort,probs):
   g=cv2.resize(cv2.imread(item['gt'],0),(512,512),interpolation=cv2.INTER_NEAREST)>127;f=np.ones_like(g);graph=metrics.masks_to_paths(g)
   measured=metrics.structural_measure(q,g,f,graph);thin=graph[0]&(metrics.ndi.distance_transform_edt(g)<=1.5);n=int(thin.sum());require(n>0,'Thin skeleton undefined')
   measured.update(thin_skeleton_points=n,thin_skeleton_detected=int((thin&(q>=128)).sum()),thin_skeleton_recall=float((thin&(q>=128)).sum())/n)
   data.append(dict(dataset='VAL',arm=receipt['arm'],seed=receipt['seed'],file=item['file'],disease=item['disease'],group='bad' if int(item['any_bad']) else 'good',**{k:item[k] for k in ('IC','Blur','LC','any_bad')},**measured))
  del probs;status('NEW_METRICS_COMPUTED',seed=receipt['seed'])
 require(len(data)==1440,'Expected12models x120')
 metrics.ARMS=ARMS;metrics.CONTRASTS=tuple((a,'baseline') for a in NEW)+(('section_cumulative','section_bce'),('section_cumulative','section_mass'))
 result=metrics.statistics(data,cohort,'VAL')
 result.update(status='COMPLETE_PENDING_AUDIT',n_models=12,new_objective_training_runs=9,new_validation_image_forwards=1080,official_test=False,HRF=False,TTA=False,elapsed_seconds=time.monotonic()-start)
 write(OUT/'RESULTS.json',result);metrics.csvwrite(OUT/'per_image.csv',data);write(OUT/'INPUTS.json',dict(protected_before=PROTECTED))
 metrics.csvwrite(OUT/'effects.csv',[{**r,'seed_effects':json.dumps(r['seed_effects']),'cell_counts':json.dumps(r['cell_counts'])} for r in result['effects']])
 for p,h in PROTECTED.items():require(sha(p)==h,'Protected file changed:'+p)
 write(OUT/'VERIFICATION.json',dict(status='PASS',rows=1440,new_models=9,total_models=12,all70_trace_parity=True,shared_settings_with_archived_baseline=True,best_final_journal_alias_hashes=True,legacyF1_and_imageDice_replay=True,protected_files_unchanged=len(PROTECTED),output_sha256={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and p.name!='STATUS.json'}))
 status('COMPLETE_PENDING_INDEPENDENT_AUDIT',rows=1440)
if __name__=='__main__':
 try:main()
 except Exception as error:
  if OUT.exists():status('FAILED',error=repr(error))
  raise
