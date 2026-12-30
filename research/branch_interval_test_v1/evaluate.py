"""Frozen-checkpoint FIVES/HRF evaluation; no training, tuning, TTA or old writes."""
from pathlib import Path
import sys,json,csv,time,gc,hashlib
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'benchmark'))
import numpy as np,cv2,torch
from research.branch_interval_validation_v1.evaluate import (read,sha,rows,write,csvwrite,require,registry,score,selfcheck,ARMS,SEEDS,METRICS,CONTRASTS)
from research.branch_interval_diagnostic_v1.diagnose import masks_to_paths
from research.quality_conditioning_v1.architecture_evaluation_v1.evaluation import (cohort_records,decode_record,metric_functions,source_binding)
from research.quality_conditioning_v1.architecture_evaluation_v1.contract import PROTOCOL,verify_protocol
from research.quality_conditioning_v1.architecture_validation_v1.model import QualityUnetPlusPlus
from research.final_eval_v1.statistics import bootstrap_cells,combine_cells
from utils.training_state import environment
OUT=ROOT/'artifacts/branch_interval_test_v1_2026-11-28'
ALL_METRICS=METRICS+('full_frame_dice','full_frame_cldice')
FUNCTIONS=metric_functions()


def progress(stage,**extra):
 s=dict(stage=stage,updated_utc=datetime.now(timezone.utc).isoformat(),**extra)
 (OUT/'STATUS.json').write_text(json.dumps(s,ensure_ascii=False,indent=2),encoding='utf-8')
 print(json.dumps(s),flush=True)


def measure(prob,gt,fov,graph):
 require(prob.dtype==np.uint8 and prob.shape==gt.shape==fov.shape,'Misaligned probability/GT/FOV')
 p=prob>=128;g=gt&fov
 result=score(np.where(fov,prob,0).astype(np.uint8),g,graph)
 frozen_dice=float(FUNCTIONS.dice(p&fov,g));frozen_cl=float(FUNCTIONS.cl_dice(p&fov,g))
 if (p&fov).any() or g.any():
  require(abs(result['dice']-frozen_dice)<1e-12 and abs(result['cldice']-frozen_cl)<1e-12,'Frozen metric definition mismatch')
 result.update(dice=frozen_dice,cldice=frozen_cl,full_frame_dice=float(FUNCTIONS.dice(p,gt)),full_frame_cldice=float(FUNCTIONS.cl_dice(p,gt)))
 return result


def checks():
 result=selfcheck()
 gt=np.zeros((32,32),bool);gt[16,3:27]=True
 f=np.ones_like(gt);f[:,16:]=False
 prob=gt.astype(np.uint8)*255;prob[16,20:24]=0
 a=measure(prob,gt,f,masks_to_paths(gt&f))
 require(a['dice']==1 and a['full_frame_dice']<1,'FOV must be applied before segmentation metrics')
 empty=np.zeros_like(gt);b=measure(empty.astype(np.uint8),empty,np.ones_like(gt),masks_to_paths(empty))
 require(b['dice']==1 and b['cldice']==1,'Frozen both-empty convention')
 # Independently enumerated two-cell means: group weights follow support counts.
 ob,dr,sz=bootstrap_cells(np.array([[0.,1.],[0.,1.],[1.,2.]]),np.array(['A','A','B']),n=1000,seed=0)
 point,draw=combine_cells(ob,dr,sz)
 require(np.allclose(point,[1/3,4/3]) and np.allclose(draw[:,1]-draw[:,0],1),'Stratum weighting or pairing changed')
 result.update(fov_cases=2,stratum_weighting_cases=1)
 return result


def statistics(table,dataset,metadata):
 names=sorted(metadata);n=len(names);external=dataset=='HRF'
 require(n=={'FIVES198':198,'FIVES200':200,'HRF':45}[dataset],'Cohort size mismatch')
 index={(r['arm'],r['seed'],r['file']):r for r in table}
 require(len(index)==n*15 and len(table)==n*15,'Incomplete image x arm x seed matrix')
 values=np.array([[[[index[(a,s,name)][k] for k in ALL_METRICS] for a in ARMS] for s in SEEDS] for name in names],dtype=np.float64)
 require(np.isfinite(values).all(),'Nonfinite metrics')
 means=values.mean(1);disease=np.array([metadata[x]['disease'] for x in names])
 groups={'all':np.ones(n,bool)}
 for d in sorted(set(disease)):groups[d]=disease==d
 if external:
  require({d:int((disease==d).sum()) for d in set(disease)}=={'h':15,'dr':15,'g':15},'External disease counts differ')
  labels=disease
 else:
  bad=np.array([int(metadata[x]['any_bad']) for x in names]);labels=np.array([d+'|'+str(q) for d,q in zip(disease,bad)])
  groups.update(bad=bad==1,good=bad==0)
  if dataset=='FIVES198':require(int(bad.sum())==67,'Main low-quality cohort changed')
  for d in ('A','D','G','N'):
   for q in (0,1):groups[d+'|'+str(q)]=(disease==d)&(bad==q)
  for k in ('IC','Blur','LC'):groups[k+'_defect']=np.array([int(metadata[x][k])==0 for x in names])
 descriptions=[];effects=[];gaps=[];standardized=[]
 for group,mask in groups.items():
  count=int(mask.sum())
  if not count:continue
  ob,dr,sz=bootstrap_cells(means[mask].reshape(count,-1),labels[mask],n=10000,seed=0)
  point,draw=combine_cells(ob,dr,sz);point=point.reshape(5,-1);draw=draw.reshape(10000,5,-1)
  for j,k in enumerate(ALL_METRICS):
   for i,arm in enumerate(ARMS):
    seeds=values[mask,:,i,j].mean(0)
    descriptions.append(dict(group=group,metric=k,arm=arm,n_images=count,mean=float(point[i,j]),seed_means=seeds.tolist(),seed_SD=float(seeds.std(ddof=1)),
      ci_low=float(np.quantile(draw[:,i,j],.025)) if count>1 else None,ci_high=float(np.quantile(draw[:,i,j],.975)) if count>1 else None))
   for a,b in CONTRASTS:
    i,h=ARMS.index(a),ARMS.index(b);sample=draw[:,i,j]-draw[:,h,j];seed_delta=(values[mask,:,i,j]-values[mask,:,h,j]).mean(0)
    effects.append(dict(group=group,metric=k,contrast=a+'-'+b,n_images=count,estimate=float(point[i,j]-point[h,j]),
      ci_low=float(np.quantile(sample,.025)) if count>1 else None,ci_high=float(np.quantile(sample,.975)) if count>1 else None,
      seed_effects=seed_delta.tolist(),seed_effect_SD=float(seed_delta.std(ddof=1)),cell_counts=sz,sparse_cell_warning=min(sz.values())<10))
 if not external:
  ob,dr,sz=bootstrap_cells(means.reshape(n,-1),labels,n=10000,seed=0)
  for q in (0,1):
   required=[d+'|'+str(q) for d in ('A','D','G','N')];missing=[x for x in required if x not in sz]
   if missing:standardized.append(dict(quality=q,available=False,missing_cells=missing));continue
   pt,dd=combine_cells(ob,dr,sz,required,equal=True);pt=pt.reshape(5,-1);dd=dd.reshape(10000,5,-1)
   for a,b in CONTRASTS:
    for k in ('dice','cldice','long_missed_fraction_ge8','fp_component_merge_proxy'):
     i,h,j=ARMS.index(a),ARMS.index(b),ALL_METRICS.index(k);sample=dd[:,i,j]-dd[:,h,j]
     standardized.append(dict(quality=q,available=True,contrast=a+'-'+b,metric=k,estimate=float(pt[i,j]-pt[h,j]),ci_low=float(np.quantile(sample,.025)),ci_high=float(np.quantile(sample,.975)),cell_counts={x:sz[x] for x in required},sparse_cell_warning=min(sz[x] for x in required)<10))
  qa={q:combine_cells(ob,dr,sz,[x for x in sz if x.endswith('|'+str(q))]) for q in (0,1)}
  pt=(qa[1][0]-qa[0][0]).reshape(5,-1);dd=(qa[1][1]-qa[0][1]).reshape(10000,5,-1)
  for a,b in CONTRASTS:
   i,h,j=ARMS.index(a),ARMS.index(b),ALL_METRICS.index('dice');sample=dd[:,i,j]-dd[:,h,j]
   gaps.append(dict(contrast=a+'-'+b,estimate=float(pt[i,j]-pt[h,j]),ci_low=float(np.quantile(sample,.025)),ci_high=float(np.quantile(sample,.975))))
 return dict(status='EXPLORATORY_EXTERNAL_DESCRIPTIVE' if external else 'EXPLORATORY_FIVES_TEST',dataset=dataset,n_images=n,n_seeds=3,
   arms=list(ARMS),seeds=list(SEEDS),descriptive=descriptions,effects=effects,disease_standardized=standardized,quality_gap_reduction=gaps,
   bootstrap_replicates=10000,bootstrap_seed=0,confirmatory_p_values=False,clinical_noninferiority_claim=False,
   uncertainty='Paired image bootstrap within disease (HRF) or disease x quality (FIVES), averaging three fixed seed scores first. Pointwise conditional intervals; no simultaneous coverage, patient clustering or uncertainty over future training runs.',
   exposure='FIVES/HRF results were seen during earlier project stages; not untouched confirmatory evaluation.',
   external_quality_claim=False if external else None)


def markdown(results):
 def d(dataset,arm,group,metric):return next(x['mean'] for x in results[dataset]['descriptive'] if x['arm']==arm and x['group']==group and x['metric']==metric)
 def e(dataset,c,group,k):return next(x for x in results[dataset]['effects'] if x['contrast']==c and x['group']==group and x['metric']==k)
 def fmt(x,scale=100):return f"{scale*x['estimate']:+.4f} [{scale*x['ci_low']:+.4f}, {scale*x['ci_high']:+.4f}]"
 lines=['# FIVES ve HRF: dal aralığı son değerlendirme','',
 'Tarih: 28 Kasım 2026. Beş yöntem × üç seed; mevcut best validation checkpoint’leri kullanıldı. Yeni eğitim, optimizer adımı, eşik/epoch/katsayı seçimi veya TTA yapılmadı.','',
 '## Sabit değerlendirme kapsamı','',
 '- FIVES ana198: önceden sabitlenen 23_A.png ve 48_A.png dışlanır; 67 düşük, 131 yüksek kaliteli görüntü.',
 '- FIVES200: tüm resmî test kümesi, duyarlılık analizi. Aynı 200 tahminin alt kümesiyle ana198 hesaplanır; ayrı tahmin veya yeniden seçim yapılmaz.',
 '- HRF45: h/dr/g başına 15 görüntü; ana ölçüm sağlanan görüş alanı (FOV) içinde, tüm kare Dice/clDice ikincil duyarlılık ölçüsüdür. FIVES kalite etiketleri burada bulunmaz.',
 '- Görüntü: raw RGB, OpenCV INTER_NEAREST ile 512×512, /255, float32 CHW. GT/FOV: nearest512 ardından >127. Model: eval, batch1, CUDA autocast. Olasılık: round(sigmoid×255), uint8; karar ≥128. TTA yok.',
 '- HRF’de FOV maskelemesi iskeletleştirmeden önce yapılır. Test GT’si yalnız ölçüm için kullanılır; model girdisi, eğitim, adaptasyon veya eşik seçimi için kullanılmaz.',
 '- Önceki protokolün veri/girdi/ölçü politikasına uyuldu. Eski QP hipotezlerinin doğrulayıcı p-değeri aileleri bu yeni kayıp deneylerine taşınmadı.',
 '', '## Görüntü başına Dice ortalamaları','',
 'Üç seed ortalaması; sayılar yüzde Dice’dır, accuracy veya legacy batch-pooled F1 değildir.','',
 '| Yöntem | FIVES198 genel | FIVES198 düşük kalite | FIVES198 yüksek kalite | FIVES200 genel | HRF FOV | HRF tüm kare |',
 '|---|---:|---:|---:|---:|---:|---:|']
 for arm in ARMS:
  vals=[d('FIVES198',arm,'all','dice'),d('FIVES198',arm,'bad','dice'),d('FIVES198',arm,'good','dice'),d('FIVES200',arm,'all','dice'),d('HRF',arm,'all','dice'),d('HRF',arm,'all','full_frame_dice')]
  lines.append('| '+arm+' | '+' | '.join(f'{100*x:.4f}' for x in vals)+' |')
 lines+=['','## Eşleştirilmiş Dice farkları','',
 'Farklar yüzde puan; köşeli parantezler %95 koşullu, noktasal görüntü bootstrap güven aralığıdır. Sıfırı kapsayan aralık üstünlük veya eşdeğerlik kanıtı değildir.','',
 '| Karşılaştırma | FIVES198 düşük kalite | FIVES198 genel | FIVES198 yüksek kalite | HRF FOV |','|---|---:|---:|---:|---:|']
 for a,b in CONTRASTS:
  c=a+'-'+b
  lines.append('| '+c+' | '+' | '.join(fmt(e(ds,c,gr,'dice')) for ds,gr in [('FIVES198','bad'),('FIVES198','all'),('FIVES198','good'),('HRF','all')])+' |')
 lines+=['','## Hata bileşimi ve precision–recall ödünleşimi','',
 'Uzun kaçırılmış oran: ≥8 ardışık kaçırılmış GT iskelet noktasının tüm kavşak dışı GT iskelet noktalarına oranıdır. Kavşaklar çıkarıldıktan sonraki 512 ızgarası ölçüsüdür; fiziksel damar uzunluğu veya tam anatomik kopukluk sayısı değildir. 3/16 nokta duyarlılıkları JSON/CSV’de yer alır.','',
 'FP komşuluk vekili: bir yanlış pozitif bağlı bölgenin en az iki ayrı GT bileşenine komşu olması. Aynı GT bileşeni içindeki kısa yolları kaçırır ve temas edilen GT pikselinin tahminde korunmasını zorunlu tutmaz. Anatomik yanlış bağlantı sayısı diye sunulmamalıdır.','']
 for ds,gr,title in [('FIVES198','bad','FIVES198 düşük kalite'),('HRF','all','HRF görüş alanı')]:
  lines+=['### '+title,'','| Yöntem | Precision (%) | Recall (%) | clDice (%) | Uzun kaçırılmış oran (%) | FP komşuluk vekili / görüntü |','|---|---:|---:|---:|---:|---:|']
  for arm in ARMS:
   vals=[100*d(ds,arm,gr,k) for k in ('precision','recall','cldice','long_missed_fraction_ge8')]+[d(ds,arm,gr,'fp_component_merge_proxy')]
   lines.append('| '+arm+' | '+' | '.join(f'{x:.4f}' for x in vals)+' |')
  lines+=['','| Aralık karşılaştırması | Precision farkı (yp) | clDice farkı (yp) | Uzun kaçırılmış oran farkı (yp) | FP komşuluk farkı / görüntü |','|---|---:|---:|---:|---:|']
  for c in ('branch_interval-baseline','branch_interval-branch_point'):
   lines.append('| '+c+' | '+' | '.join(fmt(e(ds,c,gr,k)) for k in ('precision','cldice','long_missed_fraction_ge8'))+' | '+fmt(e(ds,c,gr,'fp_component_merge_proxy'),1)+' |')
  lines.append('')
 lines+=['## İstatistiksel sınırlar','',
 '- Her görüntüde üç seed skoru ortalanır; seed tekrarları bağımsız görüntü sayısını artırmaz. Bu bir tahmin ensemble’ı değildir.',
 '- Bootstrap 10.000 tekrar, seed0. FIVES hastalık × kalite, HRF hastalık tabakalarında eşleştirilmiş görüntü örneklenir. Aralıklar mevcut modellere ve hücre oranlarına koşulludur.',
 '- Hasta kümelenmesi ve gelecekteki eğitim koşuları varyansı kapsanmaz. Seyrek hücreler işaretlenir; tek görüntülü hücreye güven aralığı verilmez. Eksik hastalık hücresi varsa eşit-hastalık standardizasyonu yapılmaz.',
 '- Çoklu metrik/karşılaştırma için eşzamanlı aralık yok; yeni doğrulayıcı p-değeri, klinik eşdeğerlik veya noninferiority iddiası yok.',
 '- FIVES test ve HRF sonuçları projenin önceki aşamalarında görüldü. Bu nedenle yeni modellerin buradaki sonuçları tamamen hiç görülmemiş bağımsız son doğrulama değildir.',
 '- HRF FOV Dice, düşük kaliteli doğal görüntülerde fayda kanıtı veya yayımlanmış supervised HRF benchmark protokolünün yeniden üretimi değildir. FIVES’ten sıfır uyarlamalı aktarım karşılaştırmasıdır.',
 '', '## Kayıtlar','',
 'PLAN.json: skorlar hesaplanmadan sabitlenen yeni değerlendirme kapsamı ve kullanıcı onayı. REGISTRY.json: 15 checkpoint. INPUTS.json: kaynak veri/hash bağları. predictions/: 30 olasılık arşivi. per_image.csv: 3675 benzersiz görüntü-model kaydı. Her kohortun RESULTS.json/descriptive.csv/effects.csv dosyaları: tüm olumlu ve olumsuz karşılaştırmalar. VERIFICATION.json: model/veri/kaynak/girdi ve ölçü doğrulaması.','']
 (OUT/'RAPOR.md').write_text('\n'.join(lines),encoding='utf-8')


def main():
 started=time.monotonic();require(not OUT.exists(),'Fresh output required')
 cp=checks();verify_protocol();selected,protected=registry()
 for path,h in source_binding().items():require(sha(path)==h,'Frozen evaluation source changed: '+path);protected[path]=h
 freeze=read(PROTOCOL/'FREEZE.json')
 for k in ('files','original_source_files','external_files'):protected.update(freeze[k])
 cohorts={};cache={};input_receipts=[]
 cv2.setNumThreads(1);torch.set_num_threads(2)
 torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
 runtime=environment('cuda')
 require(torch.cuda.is_available() and torch.cuda.mem_get_info()[0]>3*1024**3,'CUDA/free-memory check failed')
 for dataset in ('FIVES','HRF'):
  cohort,files=cohort_records(dataset);protected.update(files);cohorts[dataset]=cohort
  cache[dataset]=[]
  for item in cohort:
   x,g,f=decode_record(item);graph=masks_to_paths(g&f)
   cache[dataset].append((x,g,f,graph))
   input_receipts.append(dict(dataset=dataset,file=item['file'],input_tensor_sha256=hashlib.sha256(x.tobytes()).hexdigest(),GT512_sha256=hashlib.sha256(g.tobytes()).hexdigest(),FOV512_sha256=hashlib.sha256(f.tobytes()).hexdigest()))
 require(len(cohorts['FIVES'])==200 and len(cohorts['HRF'])==45,'Cohort count changed')
 for p in [Path(__file__),ROOT/'research/branch_interval_validation_v1/evaluate.py',ROOT/'research/branch_interval_v1/endpoints.py',ROOT/'research/branch_interval_diagnostic_v1/diagnose.py',ROOT/'research/final_eval_v1/statistics.py']:
  protected[str(p)]=sha(p)
 OUT.mkdir();(OUT/'predictions').mkdir()
 write(OUT/'PLAN.json',dict(version='branch_interval_test_v1',created_utc=datetime.now(timezone.utc).isoformat(),
  user_authorization='tmm başlat sonlra sonuçları yorumla',scope='FIVES198 primary / FIVES200 sensitivity / HRF45 external; five fixed arms x three seeds',
  prior_FIVES_and_HRF_outcomes_seen=True,exploratory=True,new_training_runs=0,optimizer_steps=0,tta=False,threshold=.5,
  checkpoint_selection='Existing legacy validation F1 best checkpoints; no reselection',arms=list(ARMS),seeds=list(SEEDS),
  batch_size=1,autocast=True,probability='rint(sigmoid*255) uint8; binary>=128',resize='OpenCV INTER_NEAREST 512 square; /255 float32 CHW',
  GT_FOV='Nearest512 then >127; HRF FOV applied before skeletonization',
  main_question='Low-quality image Dice and interval-specific value vs point control; evaluate tradeoffs, not only favorable endpoints',
  structural_window=8,sensitivity_windows=[3,16],metrics=list(ALL_METRICS),contrasts=[a+'-'+b for a,b in CONTRASTS],
  bootstrap='10000 paired-image disease x quality strata (FIVES) / disease strata (HRF); seed0; average three fixed seed metrics first',
  confirmatory_p_values=False,old_protocol_hypotheses_not_transferred=True,protocol_sha256=sha(PROTOCOL/'PROTOCOL.json'),
  script_sha256=sha(__file__),selfchecks=cp,runtime=runtime))
 write(OUT/'REGISTRY.json',selected);write(OUT/'INPUTS.json',dict(protected_before=protected,input_receipts=input_receipts,cohorts=cohorts))
 progress('PREFLIGHT_PASS',models=15,FIVES=200,HRF=45)
 receipts=[];baseline_checks=[];allrows=[];forwards=0;max_frozen_error=0.
 for model_index,record in enumerate(sorted(selected,key=lambda r:(ARMS.index(r['arm']),SEEDS.index(r['seed']))),1):
  arm,seed=record['arm'],record['seed'];t=time.monotonic()
  require(sha(record['checkpoint'])==record['checkpoint_sha256'],'Selected checkpoint changed')
  state=torch.load(record['checkpoint'],map_location='cpu',weights_only=False,mmap=True)
  require(int(state['epoch'])==record['best_epoch'],'Loaded epoch changed')
  require(all(state['environment'][key]==runtime[key] for key in ('python','torch','numpy','packages')),'Training/inference dependencies changed')
  model=QualityUnetPlusPlus('A2');model.load_state_dict(state['state_dict'],strict=True);del state
  model=model.cuda().eval();require(all(not m.training for m in model.modules()),'Model not eval')
  for dataset in ('FIVES','HRF'):
   cohort=cohorts[dataset];probs=[]
   with torch.inference_mode():
    for x,g,f,graph in cache[dataset]:
     tensor=torch.from_numpy(x[None]).cuda()
     with torch.autocast(device_type='cuda',enabled=True):pred=model(tensor).sigmoid()
     a=pred.float()[0,0].cpu().numpy()
     require(a.shape==(512,512) and np.isfinite(a).all() and a.min()>=0 and a.max()<=1,'Invalid output probability')
     probs.append(np.rint(a*255).astype(np.uint8));forwards+=1
   probabilities=np.stack(probs);path=OUT/'predictions'/f'{dataset}_{arm}_seed{seed}.npz'
   with path.open('xb') as f:np.savez_compressed(f,files=np.array([i['file'] for i in cohort]),probabilities=probabilities)
   if arm=='baseline':
    olddir=ROOT/'artifacts/quality_conditioning_v1/architecture_validation_v1/A2'/f'seed{seed}'/dataset/'predictions'
    old_receipt=read(olddir/'ARTIFACT.json')
    require(old_receipt['context']['checkpoint_sha256']==record['checkpoint_sha256'],'Earlier baseline used different checkpoint')
    diff_uint8=0;diff_binary=0;maximum=0
    for item,p in zip(cohort,probabilities):
     oldpath=olddir/item['file'];old=cv2.imread(str(oldpath),cv2.IMREAD_UNCHANGED)
     require(old is not None and old.shape==p.shape and old.dtype==np.uint8,'Unreadable archived baseline output')
     delta=p.astype(np.int16)-old.astype(np.int16);diff_uint8+=int(np.count_nonzero(delta));diff_binary+=int(np.count_nonzero((p>=128)!=(old>=128)));maximum=max(maximum,int(np.abs(delta).max()))
     protected[str(oldpath)]=sha(oldpath)
    protected[str(olddir/'ARTIFACT.json')]=sha(olddir/'ARTIFACT.json')
    baseline_checks.append(dict(dataset=dataset,seed=seed,different_uint8_pixels=diff_uint8,different_binary_pixels=diff_binary,maximum_uint8_difference=maximum))
    require(diff_binary==0,'Archived baseline mask reproduction differs; stop rather than mix protocols')
   for item,p,(_,g,f,graph) in zip(cohort,probabilities,cache[dataset]):
    measured=measure(p,g,f,graph)
    row=dict(dataset=dataset,arm=arm,seed=seed,file=item['file'],disease=item['disease'],
      group='external' if dataset=='HRF' else ('bad' if int(item['any_bad']) else 'good'),
      **{k:item.get(k,'') for k in ('IC','Blur','LC','any_bad','score')},**measured)
    allrows.append(row)
   receipts.append(dict(dataset=dataset,arm=arm,seed=seed,best_epoch=record['best_epoch'],checkpoint_sha256=record['checkpoint_sha256'],
     prediction_path=str(path),prediction_sha256=sha(path),images=len(cohort)))
  del model,tensor,pred;gc.collect();torch.cuda.empty_cache()
  progress('MODEL_COMPLETE',arm=arm,seed=seed,models_completed=model_index,models_total=15,elapsed_seconds=time.monotonic()-t)
 csvwrite(OUT/'per_image.csv',allrows)
 results={}
 for dataset in ('FIVES198','FIVES200','HRF'):
  source='HRF' if dataset=='HRF' else 'FIVES'
  metadata={r['file']:r for r in cohorts[source] if dataset!='FIVES198' or r['file'] not in ('23_A.png','48_A.png')}
  table=[r for r in allrows if r['dataset']==source and r['file'] in metadata]
  result=statistics(table,dataset,metadata);results[dataset]=result
  folder=OUT/dataset;folder.mkdir();write(folder/'RESULTS.json',result)
  csvwrite(folder/'descriptive.csv',[{**r,'seed_means':json.dumps(r['seed_means'])} for r in result['descriptive']])
  csvwrite(folder/'effects.csv',[{**r,'seed_effects':json.dumps(r['seed_effects']),'cell_counts':json.dumps(r['cell_counts'])} for r in result['effects']])
 markdown(results)
 write(OUT/'RESULTS.json',dict(status='COMPLETE',models=15,unique_prediction_images=forwards,unique_image_model_rows=len(allrows),
   cohorts={k:dict(n_images=v['n_images'],n_seeds=3) for k,v in results.items()},inference=receipts,baseline_reproduction=baseline_checks,
   new_training_runs=0,optimizer_steps=0,tta=False,new_confirmatory_p_values=False,elapsed_seconds=time.monotonic()-started))
 for path,expected in protected.items():require(sha(path)==expected,'Protected input changed: '+path)
 verification=dict(status='PASS',models=15,rows=len(allrows),unique_images=245,independent_run_length_verifications=len(allrows),
   frozen_metric_equivalence_checked_on_all_rows=True,baseline_reproductions=baseline_checks,protected_files_verified=len(protected),protected_inputs_unchanged=True,
   best_final_checkpoint_aliases_verified=30,training_traces_paired=True,new_training_runs=0,optimizer_steps=0,official_test_forward_passes=3000,HRF_forward_passes=675,
   tta=False,confirmatory_p_values=False,selfchecks=cp,elapsed_seconds=time.monotonic()-started,
   output_sha256={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and p.name!='STATUS.json'})
 write(OUT/'VERIFICATION.json',verification)
 progress('COMPLETE',models=15,rows=len(allrows),elapsed_seconds=verification['elapsed_seconds'])


if __name__=='__main__':
 try:main()
 except Exception as error:
  if OUT.exists():progress('FAILED',error=repr(error))
  raise
