"""Three fixed seed comparison; new validation inference only, no training."""
from pathlib import Path
import sys,json,csv,time,gc
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'benchmark'))
import numpy as np,cv2,torch
from research.validation_error_localization_v1.analyze import read,sha,csvread,write,csvwrite,require,geometry,measure
from research.interval_collar_validation_v2.evaluate import typed
from research.quality_conditioning_v1.prototype_v1.metadata import load_frozen_contract
from research.quality_conditioning_v1.architecture_validation_v1.model import QualityUnetPlusPlus
from research.final_eval_v1.statistics import bootstrap_cells,combine_cells
from utils.training_state import environment
from utils.metrics import AverageMeter
HERE=Path(__file__).resolve().parent
OUT=ROOT/'artifacts/six_loss_three_seed_validation_v1_2026-11-30'
ARMS=('baseline','clce','scnp_joint','branch_point','branch_interval','pair_rank')
SEEDS=(23,42,7)
METRICS=('dice','precision','recall','thin_skeleton_recall','FP_per1000_background','near_FP_per1000_background','far_FP_per1000_background','isolated_FP_per1000_background')

def predict(record,contract,names,runtime):
 state=torch.load(record['checkpoint'],map_location='cpu',weights_only=False,mmap=True)
 require(state['epoch']==record['best_epoch'],'Frozen checkpoint epoch differs')
 require(all(state['environment'][k]==runtime[k] for k in ('python','torch','numpy','packages')),'Checkpoint dependency versions changed')
 model=QualityUnetPlusPlus('A2');model.load_state_dict(state['state_dict'],strict=True);del state
 model=model.cuda().eval()
 # The training validation sampler is independent of the fit RNG and advances once per epoch.
 gen=torch.Generator().manual_seed(56)
 for _ in range(record['best_epoch']):permutation=torch.randperm(120,generator=gen).tolist()
 ordered=[contract.val_names[i] for i in permutation]
 byname={};batch_F1=AverageMeter();image_scores={}
 with torch.inference_mode():
  for start in range(0,120,4):
   batchnames=ordered[start:start+4];images=[];masks=[]
   for n in batchnames:
    rgb=cv2.cvtColor(cv2.imread(str(ROOT/'data/FIVES/train/Original'/n)),cv2.COLOR_BGR2RGB)
    rgb=cv2.resize(rgb,(512,512),interpolation=cv2.INTER_NEAREST)
    images.append((rgb/255.).transpose(2,0,1).astype(np.float32))
    masks.append(cv2.resize(cv2.imread(str(ROOT/'data/FIVES/train/Ground truth'/n),0),(512,512),interpolation=cv2.INTER_NEAREST)>127)
   x=torch.stack([torch.from_numpy(image) for image in images]).cuda()
   require(x.is_contiguous() and not x.is_contiguous(memory_format=torch.channels_last),'Expected DataLoader-compatible NCHW')
   with torch.autocast(device_type='cuda',enabled=True):prob=model(x).sigmoid()
   a=prob.float().cpu().numpy()[:,0];require(np.isfinite(a).all(),'Nonfinite probability')
   quant=np.rint(a*255).astype(np.uint8);p=quant>=128;g=np.stack(masks)
   require(np.array_equal(p,a>=.5),'Quantization changed fixed binary threshold')
   tp=int((p&g).sum());fp=int((p&~g).sum());fn=int((~p&g).sum())
   pre=tp/max(1,tp+fp);rec=tp/max(1,tp+fn)
   batch_F1.update(float(np.round(2*pre*rec/(pre+rec) if pre+rec else 0.,4)))
   for n,pred,target in zip(batchnames,p,g):
    t=int((pred&target).sum());f=int((pred&~target).sum());miss=int((~pred&target).sum())
    image_scores[n]=2*t/max(1,2*t+f+miss)
   byname.update(zip(batchnames,quant))
 replay=float(batch_F1.average)
 for group,key in [('all','image_dice'),('bad','image_bad_dice'),('good','image_good_dice')]:
  if key not in record['selected_validation_row']:continue
  numbers=[image_scores[n] for n in names if group=='all' or (any(contract.defects[n])==(group=='bad'))]
  require(abs(float(np.mean(numbers))-float(record['selected_validation_row'][key]))<1e-12,'Per-model exact training Dice replay mismatch:'+record['arm']+':'+key)
 require(replay==record['legacy_F1'],'Legacy validationF1 replay mismatch')
 predictions=np.stack([byname[n] for n in names])
 path=OUT/'predictions'/(record['arm']+'_seed'+str(record['seed'])+'.npz')
 with path.open('xb') as f:np.savez_compressed(f,files=np.array(names),probabilities=predictions)
 del model,x,prob;gc.collect();torch.cuda.empty_cache()
 receipt=dict(**record,prediction_path=str(path),prediction_sha256=sha(path),legacy_F1_reproduced=replay,validation_sampler_replayed=True,input_memory_format='contiguous_NCHW',training_image_Dice_reproduced=True if 'image_dice' in record['selected_validation_row'] else None,
  validation_order_sha256=__import__('hashlib').sha256(json.dumps(ordered,separators=(',',':')).encode()).hexdigest())
 return predictions,receipt

def status(stage,**extra):
 data=dict(stage=stage,updated_utc=datetime.now(timezone.utc).isoformat(),**extra)
 tmp=OUT/'STATUS.tmp';tmp.write_text(json.dumps(data,indent=2),encoding='utf-8');tmp.replace(OUT/'STATUS.json')
 print(json.dumps(data),flush=True)

def registry():
 contract=load_frozen_contract(ROOT);names=sorted(contract.val_names)
 previous=ROOT/'artifacts/interval_collar_validation_v2_2026-11-30'
 require(read(previous/'FINAL_VERIFICATION.json')['status']=='VERIFIED_COMPLETE','Seed23 evaluation incomplete')
 verify=read(previous/'VERIFICATION.json')
 for p,h in verify['output_sha256'].items():require(sha(previous/p)==h,'Verified seed23 output changed:'+p)
 old=ROOT/'artifacts/branch_interval_validation_v1_2026-11-28/REGISTRY.json'
 pair=ROOT/'artifacts/branch_pair_rank_validation_v1_2026-11-29/REGISTRY.json'
 entries=read(old)+[dict(arm='pair_rank',**r) for r in read(pair)]
 require({(r['arm'],r['seed']) for r in entries}=={(a,s) for a in ARMS for s in SEEDS},'Incomplete18 controls')
 protected={}
 def bind(p,h=None):
  digest=sha(p);require(h is None or digest==h,'Protected file changed:'+str(p));protected[str(Path(p).resolve())]=digest
 for p in [HERE/'PLAN.json',HERE/'evaluate.py',HERE/'audit.py',old,pair,previous/'RESULTS.json',previous/'VERIFICATION.json',previous/'INDEPENDENT_VERIFICATION.json',previous/'FINAL_VERIFICATION.json',previous/'per_image.csv',
  ROOT/'data/quality.csv',ROOT/'data/splits/A_raw_seed23_split55/split.json',ROOT/'data/splits/A_raw_seed23_split55/dataset_order.csv',
  ROOT/'research/final_eval_v1/statistics.py',ROOT/'research/validation_error_localization_v1/analyze.py',
  ROOT/'research/interval_collar_validation_v2/evaluate.py']:bind(p)
 frozen={r['file']:r for r in csvread(ROOT/'data/splits/A_raw_seed23_split55/dataset_order.csv')}
 for n in names:
  bind(ROOT/'data/FIVES/train/Original'/n,frozen[n]['image_sha256']);bind(ROOT/'data/FIVES/train/Ground truth'/n,frozen[n]['mask_sha256'])
 old_receipts=read(previous/'RESULTS.json')['inference'];records=[]
 for r in entries:
  run=Path(r['run']);s=read(run/'training_summary.json')
  require(s['normal_exit']==0 and s['last_epoch']==70,'Archived full run incomplete')
  val=csvread(run/'val_metrics.csv');opt=csvread(run/'optimizer_steps.csv')
  require(all([int(x['epoch']) for x in data]==list(range(1,71)) for data in (val,opt)),'Archived CSV epochs incomplete')
  require(sum(int(x['attempts']) for x in opt)==8400 and all(int(x['attempts'])==120 and int(x['successful_updates'])+int(x['amp_skipped'])==120 for x in opt),'Optimizer budget differs')
  identity=read(run/'run_identity.json');cfg=identity['config']
  require(cfg['seed']==r['seed'] and cfg['random_seed']==55 and cfg['epochs']==70 and cfg['size']==512 and cfg['batch_size']==4 and not cfg['clahe'] and not cfg['tta'],'Control identity differs')
  for p,h in cfg.get('branch',{}).get('sources',{}).items():bind(p,h)
  bind(r['checkpoint'],r['checkpoint_sha256'])
  for p in [run/'config.yaml',run/'run_identity.json',run/'training_summary.json',run/'val_metrics.csv',run/'optimizer_steps.csv']:bind(p)
  chosen=next(x for x in val if int(x['epoch'])==r['best_epoch'])
  record=dict(arm=r['arm'],seed=r['seed'],run=str(run),checkpoint=r['checkpoint'],checkpoint_sha256=r['checkpoint_sha256'],
   best_epoch=r['best_epoch'],legacy_F1=float(chosen['F1']),selected_validation_row=chosen)
  if r['seed']==23:
   receipt=next(x for x in old_receipts if x['arm']==r['arm'])
   require(receipt['checkpoint_sha256']==r['checkpoint_sha256'] and receipt['input_memory_format']=='contiguous_NCHW','Seed23 checkpoint/layout mismatch')
   bind(receipt['prediction_path'],receipt['prediction_sha256']);record['reused_prediction']=receipt
  records.append(record)
 meta={r['file']:r for r in csvread(ROOT/'data/quality.csv') if r['split']=='train'}
 return contract,names,meta,records,protected,previous

def summarize(data,names,meta):
 ix={(r['arm'],int(r['seed']),r['file']):r for r in data};require(len(ix)==2160,'Expected120x3x6 rows')
 values=np.array([[[[ix[(a,s,n)][k] for k in METRICS] for a in ARMS] for s in SEEDS] for n in names],float)
 require(np.isfinite(values).all(),'Undefined requested endpoint')
 averaged=values.mean(1);disease=np.array([meta[n]['disease'] for n in names]);bad=np.array([int(meta[n]['any_bad']) for n in names])
 labels=np.array([d+'|'+str(q) for d,q in zip(disease,bad)])
 groups=dict(all=np.ones(120,bool),bad=bad==1,good=bad==0)
 for d in ('A','D','G','N'):
  groups[d]=disease==d
  for q in (0,1):groups[d+'|'+str(q)]=(disease==d)&(bad==q)
 for k in ('IC','Blur','LC'):groups[k+'_defect']=np.array([int(meta[n][k])==0 for n in names])
 contrasts=[(a,'baseline') for a in ARMS[1:]]+[('branch_interval',a) for a in ('branch_point','clce','scnp_joint')]+[('pair_rank','branch_interval')]
 desc=[];effects=[];standardized=[]
 for group,mask in groups.items():
  count=int(mask.sum())
  if not count:continue
  ob,dr,sizes=bootstrap_cells(averaged[mask].reshape(count,-1),labels[mask],n=10000,seed=20261130,batch=128)
  pt,draw=combine_cells(ob,dr,sizes);pt=pt.reshape(6,len(METRICS));draw=draw.reshape(10000,6,len(METRICS))
  for i,arm in enumerate(ARMS):
   for j,k in enumerate(METRICS):
    sm=values[mask,:,i,j].mean(0)
    desc.append(dict(arm=arm,group=group,metric=k,n_images=count,seeds=list(SEEDS),mean=float(pt[i,j]),seed_means=sm.tolist(),seed_SD=float(sm.std(ddof=1))))
  for a,b in contrasts:
   ia=ARMS.index(a);ib=ARMS.index(b)
   for j,k in enumerate(METRICS):
    delta=draw[:,ia,j]-draw[:,ib,j];sm=(values[mask,:,ia,j]-values[mask,:,ib,j]).mean(0)
    effects.append(dict(contrast=a+'-'+b,group=group,metric=k,n_images=count,estimate=float(pt[ia,j]-pt[ib,j]),ci_low=float(np.quantile(delta,.025)) if count>1 else None,
     ci_high=float(np.quantile(delta,.975)) if count>1 else None,seed_effects=sm.tolist(),seed_effect_SD=float(sm.std(ddof=1)),
     seeds_positive=int((sm>0).sum()),seeds_negative=int((sm<0).sum()),strata_counts=sizes,sparse_stratum_warning=min(sizes.values())<10))
  if group in ('bad','good'):
   q=1 if group=='bad' else 0;cells=[d+'|'+str(q) for d in ('A','D','G','N')]
   available=all(c in sizes for c in cells)
   if available:
    point,boot=combine_cells(ob,dr,sizes,cells,equal=True);point=point.reshape(6,len(METRICS));boot=boot.reshape(10000,6,len(METRICS))
    for a,b in contrasts:
     ia=ARMS.index(a);ib=ARMS.index(b)
     for j,k in enumerate(METRICS):
      delta=boot[:,ia,j]-boot[:,ib,j]
      standardized.append(dict(contrast=a+'-'+b,group=group,metric=k,estimate=float(point[ia,j]-point[ib,j]),ci_low=float(np.quantile(delta,.025)),ci_high=float(np.quantile(delta,.975)),all_four_diseases_present=True))
   else:standardized.append(dict(group=group,all_four_diseases_present=False,estimate=None,note='No equal-disease estimate for missing cells'))
 return desc,effects,standardized

def report(result):
 desc=result['descriptive'];effects=result['effects']
 def mean(a,g,k):return next(x['mean'] for x in desc if x['arm']==a and x['group']==g and x['metric']==k)
 lines=['# Üç seed: altı tamamlanmış kayıp kolunun validation özeti','','30 Kasım 2026. Aynı U-Net++/ResNet34, aynı split55 ve480/120 ayrımı, aynı512 nearest girdi ve70epoch bütçesi. Tüm çıkarımlar eğitimdeki bitişik NCHW biçiminde. Yeni eğitim yok.','',
  'Bu rapor yalnız altı kayıp kolu×üç seed=18 mevcut modeli kapsar. Yeni coupled/decoupled adayları yalnız seed23 üzerinde sınandı ve2/5 eleme koşulunu geçti; aşağıdaki üç-seed tabloya katılmadı.','',
  '| Kol | Genel Dice (%) | Düşük kalite Dice (%) | Düşük kalite precision (%) | Düşük kalite ince iskelet recall (%) |',
  '|---|---:|---:|---:|---:|']
 for a in ARMS:
  lines.append('| '+a+' | '+' | '.join(f'{100*mean(a,g,k):.4f}' for g,k in [('all','dice'),('bad','dice'),('bad','precision'),('bad','thin_skeleton_recall')])+' |')
 lines+=['','## Baseline karşısındaki düşük kalite farkları','',
  '| Kol | Dice farkı [koşullu %95 GA], yüzde puan | Precision farkı, yüzde puan | İnce recall farkı [GA], yüzde puan | İnce recall artan seed |','|---|---:|---:|---:|---:|']
 for a in ARMS[1:]:
  def ef(k):return next(e for e in effects if e['contrast']==a+'-baseline' and e['group']=='bad' and e['metric']==k)
  d,p,t=ef('dice'),ef('precision'),ef('thin_skeleton_recall')
  lines.append('| '+a+f" | {100*d['estimate']:+.4f} [{100*d['ci_low']:+.4f},{100*d['ci_high']:+.4f}] | {100*p['estimate']:+.4f} | {100*t['estimate']:+.4f} [{100*t['ci_low']:+.4f},{100*t['ci_high']:+.4f}] | {t['seeds_positive']}/3 |")
 lines+=['','## Kararın kapsamı','',
  'En yüksek ortalama puan tek başına kazanan yöntem kanıtı değildir. Bütün karşılaştırmalar eşlenmiş görüntü farklarıyla ve üç seed etkileriyle birlikte verilmiştir. Genel ve düşük kalite gruplarının ortak yönü ile precision/recall ödünleşmesi ayrı yorumlanmalıdır.',
  'Bootstrap birimi görüntüdür: üç seed önce her görüntü içinde ortalanır.120 görüntü360 bağımsız görüntü gibi sayılmaz. Hastalık×kalite içinde10,000 örnekleme kullanıldı; aralıklar bu üç sabit eğitime koşulludur. Yeni eğitim seed’lerinin, hasta kümelenmesinin ve çoklu karşılaştırmanın belirsizliği kapsanmaz. Yeni p-değeri veya doğrulayıcı üstünlük iddiası yoktur.',
  'İnce iskelet radius≤1.5 grid pikselidir; fiziksel damar çapı değildir. Legacy bestF1 checkpoint’leri ve128 uint8 eşiği değiştirilmedi.',
  'Bu tablo önceki bütün proje kollarını tek deneymiş gibi birleştirmez. Farklı mimari/ön işleme/kalite modülü deneyleri ayrı karşılaştırma aileleri olarak tutulmalıdır.',
  'Yeni coupled adayının kalan seed42/7 eğitimleri otomatik başlatılmayacak. Sonuçlar yeni algoritmanın daha yüksek Dice sağladığı iddiasını tek başına kurmaz. Yakın literatür ve eksik yayımlanmış kontroller konusu ayrıca değerlendirilmelidir.',
  'Resmî test, HRF, TTA ve yeniden eğitim yapılmadı. Eski kayıtlar korunur; bağımsız sayım denetimi ayrı dosyadadır.','']
 with (OUT/'RAPOR.md').open('x',encoding='utf-8') as f:f.write('\n'.join(lines))

def main():
 started=time.monotonic();require(not OUT.exists(),'Fresh evaluation output required')
 torch.set_num_threads(2);cv2.setNumThreads(1);torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
 contract,names,meta,records,protected,previous=registry()
 OUT.mkdir();(OUT/'predictions').mkdir();write(OUT/'PLAN.json',read(HERE/'PLAN.json'));write(OUT/'REGISTRY.json',records);write(OUT/'INPUTS.json',dict(names=names,protected_before=protected))
 data=[typed(r) for r in csvread(previous/'per_image.csv') if r['arm'] in ARMS]
 require(len(data)==720,'Expected six seed23 rows per image')
 receipts=[];runtime=environment('cuda')
 status('INPUTS_AND_18_CHECKPOINTS_VERIFIED',new_inference_models=12)
 for r in records:
  if r['seed']==23:
   receipts.append(r['reused_prediction']);continue
  predictions,receipt=predict(r,contract,names,runtime);receipts.append(receipt);del predictions
  status('CHECKPOINT_PREDICTIONS_SAVED',arm=r['arm'],seed=r['seed'],new_models_done=sum(x['seed']!=23 for x in receipts))
 for seed in (42,7):
  cache={}
  for r in receipts:
   if r['seed']!=seed:continue
   with np.load(r['prediction_path'],allow_pickle=False) as z:
    require(z['files'].tolist()==names,'Prediction membership differs');cache[r['arm']]=z['probabilities'].copy()
  for i,n in enumerate(names):
   gt=cv2.resize(cv2.imread(str(ROOT/'data/FIVES/train/Ground truth'/n),0),(512,512),interpolation=cv2.INTER_NEAREST)>127
   geom=geometry(gt);base=cache['baseline'][i]>=128
   for a in ARMS:data.append(dict(arm=a,seed=seed,file=n,group='bad' if any(contract.defects[n]) else 'good',disease=meta[n]['disease'],**measure(cache[a][i],geom,base)))
  del cache;gc.collect();status('IMAGE_METRICS_COMPUTED',seed=seed,rows=len(data))
 csvwrite(OUT/'per_image.csv',data);desc,effects,standardized=summarize(data,names,meta)
 result=dict(status='COMPLETE',n_images=120,bad_images=28,good_images=92,arms=list(ARMS),seeds=list(SEEDS),n_models=18,
  reused_seed23_models=6,new_image_forward_passes=1440,new_training_runs=0,optimizer_steps=0,official_test_pixel_reads=0,HRF_pixel_reads=0,TTA=False,
  descriptive=desc,effects=effects,disease_standardized=standardized,inference=receipts,
  single_seed_candidate_gate='FAILED2_OF5; no new seed expansion',elapsed_seconds=time.monotonic()-started)
 write(OUT/'RESULTS.json',result);csvwrite(OUT/'effects.csv',[{**x,'seed_effects':json.dumps(x['seed_effects']),'strata_counts':json.dumps(x['strata_counts'])} for x in effects]);report(result)
 for p,h in protected.items():require(sha(p)==h,'Protected input changed:'+p)
 write(OUT/'VERIFICATION.json',dict(status='PASS',rows=2160,protected_files=len(protected),protected_files_unchanged=True,
  new_training_runs=0,optimizer_steps=0,new_validation_image_forward_passes=1440,official_test_pixel_reads=0,HRF_pixel_reads=0,
  output_sha256={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and p.name!='STATUS.json'}))
 status('COMPLETE_PENDING_INDEPENDENT_AUDIT',rows=2160)
 print(json.dumps(dict(status='COMPLETE',models=18,new_training_runs=0,elapsed_seconds=result['elapsed_seconds'])))
if __name__=='__main__':main()
