"""Fixed-checkpoint validation only. No training, threshold search, or official test."""
from pathlib import Path
import sys,json,csv,gc,time
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'benchmark'))
import numpy as np,cv2,torch
from research.validation_error_localization_v1.analyze import read,sha,csvread,write,csvwrite,require,geometry,measure,selfcheck
from research.quality_conditioning_v1.prototype_v1.metadata import load_frozen_contract
from research.quality_conditioning_v1.architecture_validation_v1.model import QualityUnetPlusPlus
from research.final_eval_v1.statistics import bootstrap_cells,combine_cells
from utils.training_state import environment
from utils.metrics import AverageMeter
HERE=Path(__file__).resolve().parent
OUT=ROOT/'artifacts/interval_collar_validation_v2_2026-11-30'
OLD=ROOT/'artifacts/validation_error_localization_v1_2026-11-29'
OPS=ROOT/'operations/interval_collar_seed23_v1_2026-11-29'
NEW=('coupled_interval_collar','decoupled_interval_collar')
REF=('baseline','clce','scnp_joint','branch_point','branch_interval','pair_rank')
ARMS=REF+NEW
METRICS=tuple(read(HERE/'PLAN.json')['metrics'])

def status(stage,**extra):
 p=OUT/'STATUS.json';data=dict(stage=stage,updated_utc=datetime.now(timezone.utc).isoformat(),**extra)
 tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=2),encoding='utf-8');tmp.replace(p)
 print(json.dumps(data),flush=True)

def typed(row):
 return {k:(v if k in ('arm','file','group','disease') else None if v=='' else int(v) if v.lstrip('-').isdigit() else float(v)) for k,v in row.items()}

def inputs():
 c=load_frozen_contract(ROOT);names=sorted(c.val_names);require(len(names)==120,'Validation membership changed')
 meta={r['file']:r for r in csvread(ROOT/'data/quality.csv') if r['split']=='train'}
 frozen={r['file']:r for r in csvread(ROOT/'data/splits/A_raw_seed23_split55/dataset_order.csv')}
 protected={}
 def bind(p,expected=None):
  h=sha(p);require(expected is None or h==expected,'Protected input changed:'+str(p));protected[str(Path(p).resolve())]=h
 verification=read(OLD/'VERIFICATION.json');require(verification['status']=='PASS','Archived localization not verified')
 for p in [HERE/'PLAN.json',HERE/'evaluate.py',HERE/'audit.py',ROOT/'data/quality.csv',ROOT/'data/splits/A_raw_seed23_split55/split.json',ROOT/'data/splits/A_raw_seed23_split55/dataset_order.csv',OLD/'INPUTS.json',OLD/'VERIFICATION.json']:
  bind(p)
 bind(OLD/'per_image.csv',verification['output_sha256']['per_image.csv'])
 for n in names:
  bind(ROOT/'data/FIVES/train/Original'/n,frozen[n]['image_sha256'])
  bind(ROOT/'data/FIVES/train/Ground truth'/n,frozen[n]['mask_sha256'])
 oldrecords=[r for r in read(OLD/'INPUTS.json')['predictions'] if r['seed']==23]
 require({r['arm'] for r in oldrecords}==set(REF),'Archived six controls missing')
 cache={}
 for r in oldrecords:
  bind(r['path'],r['sha256'])
  with np.load(r['path'],allow_pickle=False) as z:
   require(z['files'].tolist()==names and z['probabilities'].dtype==np.uint8 and z['probabilities'].shape==(120,512,512),'Archived probability membership differs')
   cache[r['arm']]=z['probabilities'].copy()
 state=read(OPS/'STATUS.json');require(state['state']=='TRAININGS_COMPLETE_PENDING_VALIDATION_GATE','Training stage incomplete')
 bind(OPS/'STATUS.json');selected=[]
 for r in state['completed']:
  run=Path(r['run']);s=read(run/'training_summary.json');require(sha(run/'training_summary.json')==r['summary_sha256'],'Summary changed')
  require(s['normal_exit']==0 and s['status']=='NORMAL_COMPLETION' and s['last_epoch']==70,'New run incomplete')
  totals=s['optimizer_totals'];require(totals['attempts']==8400 and totals['successful_updates']+totals['amp_skipped']==8400,'Optimizer totals differ')
  for name in ('val_metrics.csv','optimizer_steps.csv'):
   require([int(x['epoch']) for x in csvread(run/name)]==list(range(1,71)),'Epoch CSV differs')
  identity=read(run/'run_identity.json');cfg=identity['config']
  require(cfg['seed']==23 and cfg['random_seed']==55 and cfg['epochs']==70 and cfg['size']==512 and cfg['batch_size']==4 and not cfg['tta'] and not cfg['clahe'],'New run identity differs')
  require(s['traces']==cfg['branch']['baseline_traces'] and len(s['traces'])==70,'Archived geometry/order pairing differs')
  for p,h in cfg['branch']['sources'].items():bind(p,h)
  checkpoint=run/'FIVES/BranchObjective';pointer=read(checkpoint/'resume.json')
  require(pointer['last']['epoch']==70 and pointer['best']['epoch']==s['best_epoch'],'Checkpoint pointer changed')
  for key,alias in [('best','checkpoint-best.pth'),('last','checkpoint-epoch70.pth')]:
   expected=s['best_sha256' if key=='best' else 'final_sha256']
   bind(checkpoint/pointer[key]['file'],expected);bind(checkpoint/alias,expected)
  for p in [run/'config.yaml',run/'run_identity.json',run/'training_summary.json',run/'val_metrics.csv',run/'optimizer_steps.csv',checkpoint/'resume.json']:bind(p)
  selected.append(dict(arm=r['arm'],seed=23,run=str(run),checkpoint=str(checkpoint/'checkpoint-best.pth'),checkpoint_sha256=s['best_sha256'],best_epoch=s['best_epoch'],legacy_F1=s['best_validation_F1'],
   selected_validation_row=next(x for x in csvread(run/'val_metrics.csv') if int(x['epoch'])==s['best_epoch'])))
 require({r['arm'] for r in selected}==set(NEW),'Two new runs missing')
 # Re-infer the six controls with the same NCHW layout as the two new arms.
 previous=read(ROOT/'artifacts/branch_interval_validation_v1_2026-11-28/REGISTRY.json')
 pair=read(ROOT/'artifacts/branch_pair_rank_validation_v1_2026-11-29/REGISTRY.json')
 controls=[r for r in previous if r['seed']==23]
 controls.extend(dict(arm='pair_rank',**r) for r in pair if r['seed']==23)
 require({r['arm'] for r in controls}==set(REF),'Missing six full control checkpoints')
 for r in controls:
  run=Path(r['run']);summary=read(run/'training_summary.json')
  require(summary['normal_exit']==0 and summary['last_epoch']==70,'Old control incomplete')
  chosen=next(x for x in csvread(run/'val_metrics.csv') if int(x['epoch'])==r['best_epoch'])
  bind(r['checkpoint'],r['checkpoint_sha256'])
  for p in [run/'config.yaml',run/'run_identity.json',run/'training_summary.json',run/'val_metrics.csv',run/'optimizer_steps.csv']:bind(p)
  selected.append(dict(arm=r['arm'],seed=23,run=str(run),checkpoint=r['checkpoint'],checkpoint_sha256=r['checkpoint_sha256'],
   best_epoch=r['best_epoch'],legacy_F1=float(chosen['F1']),selected_validation_row=chosen))
 for p in [ROOT/'research/validation_error_localization_v1/analyze.py',ROOT/'research/final_eval_v1/statistics.py',
  ROOT/'artifacts/branch_interval_validation_v1_2026-11-28/REGISTRY.json',ROOT/'artifacts/branch_pair_rank_validation_v1_2026-11-29/REGISTRY.json']:bind(p)
 require(sum(any(c.defects[n]) for n in names)==28,'Quality membership differs')
 return c,names,meta,protected,cache,selected,oldrecords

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
 path=OUT/'predictions'/(record['arm']+'_seed23.npz')
 with path.open('xb') as f:np.savez_compressed(f,files=np.array(names),probabilities=predictions)
 del model,x,prob;gc.collect();torch.cuda.empty_cache()
 receipt=dict(**record,prediction_path=str(path),prediction_sha256=sha(path),legacy_F1_reproduced=replay,validation_sampler_replayed=True,input_memory_format='contiguous_NCHW',training_image_Dice_reproduced=True,
  validation_order_sha256=__import__('hashlib').sha256(json.dumps(ordered,separators=(',',':')).encode()).hexdigest())
 return predictions,receipt

def analyze(data,names,meta):
 ix={(r['arm'],r['file']):r for r in data};require(len(ix)==960,'Expected120x8 rows')
 vals=np.array([[[ix[(a,n)][k] for k in METRICS] for a in ARMS] for n in names],dtype=np.float64)
 require(np.isfinite(vals).all(),'Nonfinite requested metrics')
 disease=np.array([meta[n]['disease'] for n in names]);bad=np.array([int(meta[n]['any_bad']) for n in names])
 labels=np.array([d+'|'+str(q) for d,q in zip(disease,bad)])
 groups=dict(all=np.ones(120,bool),bad=bad==1,good=bad==0)
 for d in ('A','D','G','N'):
  groups[d]=disease==d
  for q in (0,1):groups[d+'|'+str(q)]=(disease==d)&(bad==q)
 for key in ('IC','Blur','LC'):groups[key+'_defect']=np.array([int(meta[n][key])==0 for n in names])
 contrasts=[(new,ref) for new in NEW for ref in REF]+[(NEW[0],NEW[1])]
 descriptions=[];effects=[]
 for group,mask in groups.items():
  count=int(mask.sum())
  if not count:continue
  ob,dr,sz=bootstrap_cells(vals[mask].reshape(count,-1),labels[mask],n=10000,seed=20261130,batch=128)
  pt,draw=combine_cells(ob,dr,sz);pt=pt.reshape(8,len(METRICS));draw=draw.reshape(10000,8,len(METRICS))
  for i,arm in enumerate(ARMS):
   for j,metric in enumerate(METRICS):
    descriptions.append(dict(arm=arm,seed=23,group=group,metric=metric,n_images=count,mean=float(pt[i,j])))
  for a,b in contrasts:
   ia=ARMS.index(a);ib=ARMS.index(b)
   for j,k in enumerate(METRICS):
    distribution=draw[:,ia,j]-draw[:,ib,j]
    effects.append(dict(contrast=a+'-'+b,group=group,metric=k,n_images=count,
     estimate=float(pt[ia,j]-pt[ib,j]),ci_low=float(np.quantile(distribution,.025)) if count>1 else None,
     ci_high=float(np.quantile(distribution,.975)) if count>1 else None,
     strata_counts=sz,sparse_stratum_warning=min(sz.values())<10))
 def delta(a,b,g,k):return next(e for e in effects if e['contrast']==a+'-'+b and e['group']==g and e['metric']==k)
 source=read(ROOT/'artifacts/method_decision_v1_2026-11-29/EXPERIMENT_PLAN.json')['pilot_resource_gate']
 specs=[('bad_Dice_vs_baseline_min',NEW[0],'baseline','bad','dice'),
  ('bad_precision_vs_baseline_min',NEW[0],'baseline','bad','precision'),
  ('thin_recall_vs_branch_interval_min',NEW[0],'branch_interval','all','thin_skeleton_recall'),
  ('overall_Dice_vs_baseline_min',NEW[0],'baseline','all','dice'),
  ('bad_Dice_vs_decoupled_min',NEW[0],NEW[1],'bad','dice')]
 gates=[]
 for name,a,b,g,k in specs:
  e=delta(a,b,g,k);threshold=source[name]
  gate=dict(name=name,contrast=e['contrast'],group=g,metric=k,threshold=threshold,observed=e['estimate'],ci_low=e['ci_low'],ci_high=e['ci_high'],passed=bool(e['estimate']>=threshold))
  if name=='thin_recall_vs_branch_interval_min':
   other=delta(a,b,'bad',k);gate.update(bad_subset_observed=other['estimate'],bad_subset_ci_low=other['ci_low'],bad_subset_ci_high=other['ci_high'],
    all_subset_passed=gate['passed'],bad_subset_passed=bool(other['estimate']>=threshold),scope_note='Original quality scope unspecified; retain both, no favorable post-hoc choice')
   gate['scope_disagreement']=gate['all_subset_passed']!=gate['bad_subset_passed']
   gate['passed']=gate['all_subset_passed'] and gate['bad_subset_passed']
  gates.append(gate)
 return descriptions,effects,gates

def report(result):
 d=result['descriptive']
 def mean(a,g,k):return next(x['mean'] for x in d if x['arm']==a and x['group']==g and x['metric']==k)
 lines=['# Aralık/arka plan kaybı: seed23 validation karşılaştırması','',
 '30 Kasım 2026. Sabit validation120;28 düşük,92 yüksek kalite. Tek seed23. İki yeni model ve altı eski sabit kontrol için toplam960 görüntü çıkarımı yapıldı. Tümünde eğitim yükleyicisiyle aynı bitişik NCHW bellek düzeni kullanıldı; önceki channels-last tahminleri birincil karşılaştırmaya karıştırılmadı. Yeni eğitim/resmî test/HRF/TTA yok.','',
 '| Kol | Genel Dice (%) | Düşük kalite Dice (%) | Yüksek kalite Dice (%) | Düşük kalite precision (%) | Düşük kalite ince iskelet recall (%) |',
 '|---|---:|---:|---:|---:|---:|']
 for a in ARMS:
  lines.append('| '+a+' | '+' | '.join(f'{100*mean(a,g,k):.4f}' for g,k in [('all','dice'),('bad','dice'),('good','dice'),('bad','precision'),('bad','thin_skeleton_recall')])+' |')
 lines+=['','## Önceden yazılan kaynak kararı koşulları','',
 '| Koşul | Gözlenen fark (yüzde puan) | Sınır (yüzde puan) | Sonuç |','|---|---:|---:|---|']
 for g in result['gates']:
  note='GEÇTİ' if g['passed'] else 'GEÇMEDİ'
  value=f"{100*g['observed']:+.4f}"
  if g['metric']=='thin_skeleton_recall':value+=f" (genel); {100*g['bad_subset_observed']:+.4f} (düşük kalite)"
  lines.append('| '+g['name']+' | '+value+f" | {100*g['threshold']:+.3f} | {note} |")
 lines+=['','Beş koşulun tamamı: '+('GEÇTİ.' if result['all_gate_conditions_passed'] else 'GEÇMEDİ.'),
  'İnce iskelet koşulunun orijinal metninde kalite alt grubu açık değildi. Çıkarımdan önce hem genel hem düşük kalite farkını aynı−0.003 sınırıyla raporlama ve anlaşmazlığı saklamama kararı kaydedildi; lehte kapsam seçilmedi.','',
  '## Ana eşlenmiş farklar ve %95 koşullu görüntü güven aralıkları','',
  '| Karşılaştırma | Grup | Metrik | Fark [GA] (yüzde puan) |','|---|---|---|---:|']
 for b,g,k in [('baseline','bad','dice'),('baseline','bad','precision'),('branch_interval','bad','thin_skeleton_recall'),('baseline','all','dice'),(NEW[1],'bad','dice')]:
  e=next(x for x in result['effects'] if x['contrast']==NEW[0]+'-'+b and x['group']==g and x['metric']==k)
  lines.append('| '+e['contrast']+' | '+g+' | '+k+f" | {100*e['estimate']:+.4f} [{100*e['ci_low']:+.4f},{100*e['ci_high']:+.4f}] |")
 lines+=['','## Değerlendirme düzeltmesi','','İlk v1 değerlendirmesinde F1 tekrarlandı fakat görüntü Dice tam eşleşmedi; sonuç yayımlanmadı. NumPy istiflemesinin channels-last, eğitim DataLoader istiflemesinin NCHW olduğu saptandı. Bu v2 sürümünde sekiz model aynı NCHW ile yeniden değerlendirildi ve mevcut eğitim Dice sütunları birebir tekrarlandı. Eski tahminlerle değişen piksel sayıları RESULTS.json içinde saklandı. Eğitimler, ağırlıklar ve eşikler değiştirilmedi.','','## Yorum sınırları','',
  'Bu sonuçlar yalnız aynı seed23 ve120 validation görüntüsü içindir. Önceki sonuçlar geliştirmede görüldüğü için değerlendirme keşifseldir. Hastalık×kalite içinde10,000 eşlenmiş görüntü bootstrap örneklemi kullanıldı; aralıklar yeni eğitim seed’lerinin, hasta kümelenmesinin veya çoklu karşılaştırmaların belirsizliğini kapsamaz. P-değeri veya klinik üstünlük iddiası yoktur.',
  'Kaynak eleme sınırları bilimsel anlamlılık sınırları değildir. Koşullar geçilmediyse seed42/7 otomatik açılmaz, eşikler/kayıp/threshold sonuç görüldükten sonra değiştirilmez. Tek seed üstünlük ve özgünlük kanıtı vermez.',
  'İnce iskelet ölçümü512 gridinde GT EDT yarıçapı≤1.5 piksel olarak tanımlıdır; fiziksel damar çapı değildir. Yakın arka plan hatası anotasyonla uyuşmazlığı gösterir, anatomik yanlışlık kesinliği vermez.',
  'Legacy batch-pooled validation F1 yalnız daha önceki checkpoint seçimini tekrarlar; bu tablodaki görüntü ortalaması Dice ile aynı metrik değildir. Checkpoint/threshold yeniden seçilmedi.',
  'Model ve eski kayıt hash’leri değerlendirme öncesi/sonrası doğrulandı. Bağımsız OpenCV sayım denetimi ayrıca INDEPENDENT_VERIFICATION.json dosyasında raporlanır.','']
 with (OUT/'RAPOR.md').open('x',encoding='utf-8') as f:f.write('\n'.join(lines))

def main():
 started=time.monotonic();require(not OUT.exists(),'Fresh validation output required')
 torch.set_num_threads(2);cv2.setNumThreads(1);torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
 units=selfcheck();contract,names,meta,protected,cache,selected,oldrecords=inputs()
 OUT.mkdir();(OUT/'predictions').mkdir();write(OUT/'PLAN.json',read(HERE/'PLAN.json'))
 write(OUT/'INPUTS.json',dict(names=names,protected_before=protected,reference_predictions=oldrecords))
 write(OUT/'REGISTRY.json',selected);write(OUT/'SELF_CHECKS.json',units)
 status('INPUTS_AND_FROZEN_CHECKPOINTS_VERIFIED')
 require(torch.cuda.is_available(),'CUDA unavailable');runtime=environment('cuda');receipts=[];legacy_cache=dict(cache);archive_layout_differences=[]
 for r in selected:
  cache[r['arm']],receipt=predict(r,contract,names,runtime);receipts.append(receipt)
  status('MODEL_PREDICTIONS_SAVED',arm=r['arm'],validation_image_forward_passes=120*len(receipts))
  if r['arm'] in legacy_cache:
   old=legacy_cache[r['arm']];current=cache[r['arm']]
   archive_layout_differences.append(dict(arm=r['arm'],different_uint8_pixels=int(np.count_nonzero(old!=current)),
    different_binary_pixels=int(np.count_nonzero((old>=128)!=(current>=128)))))
 archive={(r['arm'],r['file']):typed(r) for r in csvread(OLD/'per_image.csv') if int(r['seed'])==23}
 data=[];oldchecks=0
 for i,n in enumerate(names):
  raw=cv2.imread(str(ROOT/'data/FIVES/train/Ground truth'/n),0)
  gt=cv2.resize(raw,(512,512),interpolation=cv2.INTER_NEAREST)>127;q=geometry(gt);base=cache['baseline'][i]>=128
  for arm in ARMS:
   m=measure(cache[arm][i],q,base)
   require(all(m[k] is not None and np.isfinite(m[k]) for k in METRICS),'Requested metric missing')
   if arm in REF:
    old=archive[(arm,n)]
    # Earlier caches used channels-last. Count them as provenance only, never require numerical equality to a different memory layout.
    oldchecks+=1
   data.append(dict(arm=arm,seed=23,file=n,group='bad' if any(contract.defects[n]) else 'good',disease=meta[n]['disease'],**m))
 ix={(r['arm'],r['file']):r for r in data}
 for r in selected:
  for group,key in [('all','image_dice'),('bad','image_bad_dice'),('good','image_good_dice')]:
   if key not in r['selected_validation_row']:continue
   chosen=[ix[(r['arm'],n)]['dice'] for n in names if group=='all' or ix[(r['arm'],n)]['group']==group]
   require(abs(float(np.mean(chosen))-float(r['selected_validation_row'][key]))<1e-12,'Selected training image-Dice replay mismatch:'+key)
 csvwrite(OUT/'per_image.csv',data);status('ALL_IMAGE_METRICS_VERIFIED',rows=960,archived_reference_rows_provenance_checked=oldchecks)
 desc,effects,gates=analyze(data,names,meta)
 result=dict(status='COMPLETE',n_images=120,bad_images=28,good_images=92,seeds=[23],n_models=8,new_models=2,
  validation_image_forward_passes=960,new_candidate_image_forward_passes=240,control_image_forward_passes=720,official_test_pixel_reads=0,HRF_pixel_reads=0,TTA=False,new_training_runs=0,optimizer_steps=0,
  descriptive=desc,effects=effects,gates=gates,all_gate_conditions_passed=all(g['passed'] for g in gates),
  inference=receipts,archive_layout_differences=archive_layout_differences,inference_layout='contiguous_NCHW, all eight frozen checkpoints',uncertainty='Exploratory pointwise disease-quality-stratified paired image bootstrap10000; single fixed seed23; no future-seed/patient clustering/multiplicity coverage',
  automatic_remaining_seeds=False,elapsed_seconds=time.monotonic()-started)
 write(OUT/'RESULTS.json',result)
 csvwrite(OUT/'effects.csv',[{**e,'strata_counts':json.dumps(e['strata_counts'])} for e in effects])
 csvwrite(OUT/'gate_checks.csv',[dict(name=g['name'],observed=g['observed'],threshold=g['threshold'],passed=g['passed'],bad_subset_observed=g.get('bad_subset_observed')) for g in gates])
 report(result)
 for p,h in protected.items():require(sha(p)==h,'Protected file changed:'+p)
 write(OUT/'VERIFICATION.json',dict(status='PASS',old_reference_rows_provenance_checked=oldchecks,new_rows=240,rows=960,
  checkpoint_legacy_F1_and_image_Dice_reproduced=True,protected_files=len(protected),protected_inputs_unchanged=True,
  output_sha256={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and p.name!='STATUS.json'},
  official_test_pixel_reads=0,HRF_pixel_reads=0,new_training_runs=0,optimizer_steps=0))
 status('COMPLETE_PENDING_INDEPENDENT_AUDIT',all_five_conditions_passed=result['all_gate_conditions_passed'])
 print(json.dumps(dict(status='COMPLETE',rows=960,new_models=2,evaluated_models=8,gate_passes=[g['passed'] for g in gates],elapsed_seconds=result['elapsed_seconds']),ensure_ascii=False))
if __name__=='__main__':main()
