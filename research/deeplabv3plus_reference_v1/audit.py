"""Independent validation audit and text-only completion report."""
from pathlib import Path
import json,csv,hashlib,statistics as st
from datetime import datetime,timezone,timedelta
import numpy as np,cv2
from skimage.morphology import skeletonize
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'artifacts/deeplabv3plus_validation_v1_2026-12-01'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def rows(p):return list(csv.DictReader(Path(p).open(encoding='utf-8-sig',newline='')))
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def equal(a,b,label):
 if abs(float(a)-float(b))>1e-12:raise ValueError(label+str((a,b)))
def write(p,data):
 with Path(p).open('x',encoding='utf-8') as f:json.dump(data,f,indent=2,ensure_ascii=False,allow_nan=False)
def selected(group,names,meta):
 if group=='all':return names
 if group in ('bad','good'):return [n for n in names if bool(int(meta[n]['any_bad']))==(group=='bad')]
 if group in ('A','D','G','N'):return [n for n in names if meta[n]['disease']==group]
 if '|' in group:
  d,q=group.split('|');return [n for n in names if meta[n]['disease']==d and int(meta[n]['any_bad'])==int(q)]
 return [n for n in names if int(meta[n][group.split('_')[0]])==0]
def main():
 cv2.setNumThreads(1);v=read(OUT/'VERIFICATION.json');assert v['status']=='PASS'
 for p,h in v['output_sha256'].items():assert sha(OUT/p)==h,p
 cohort=read(OUT/'COHORTS.json');names=sorted(r['file'] for r in cohort);meta={r['file']:r for r in cohort}
 data=rows(OUT/'per_image.csv');ix={(r['arm'],int(r['seed']),r['file']):r for r in data};assert len(data)==len(ix)==2880
 result=read(OUT/'RESULTS.json');receipts=read(OUT/'INFERENCE.json');assert len(receipts)==24
 pixel_checks=0
 for s in (23,42,7):
  cache={}
  for r in receipts:
   if r['seed']!=s:continue
   assert sha(r['prediction_path'])==r['prediction_sha256']
   with np.load(r['prediction_path'],allow_pickle=False) as z:
    assert z['files'].tolist()==names;cache[r['arm']]=z['probabilities'].copy()
  assert set(cache)==set(result['arms'])
  for i,n in enumerate(names):
   g=cv2.resize(cv2.imread(meta[n]['gt'],0),(512,512),interpolation=cv2.INTER_NEAREST)>127
   gs=skeletonize(g,method='zhang');rad=cv2.distanceTransform(g.astype(np.uint8),cv2.DIST_L2,cv2.DIST_MASK_PRECISE);thin=gs&(rad<=1.5)
   for a,q in cache.items():
    p=q[i]>=128;tp=int(cv2.countNonZero((p&g).astype(np.uint8)));fp=int(cv2.countNonZero((p&~g).astype(np.uint8)));fn=int(cv2.countNonZero((~p&g).astype(np.uint8)))
    r=ix[a,s,n];assert (tp,fp,fn)==tuple(int(r[k]) for k in ('tp','fp','fn'))
    ps=skeletonize(p,method='zhang');cp=int((ps&g).sum())/max(1,int(ps.sum()));cr=int((gs&p).sum())/max(1,int(gs.sum()))
    for k,x in dict(dice=2*tp/max(1,2*tp+fp+fn),precision=tp/max(1,tp+fp),recall=tp/max(1,tp+fn),cldice=2*cp*cr/max(1e-15,cp+cr),thin_skeleton_recall=int((thin&p).sum())/int(thin.sum())).items():equal(r[k],x,'Independent pixels')
    assert int(r['long_missed_points_ge16'])<=int(r['long_missed_points_ge8'])<=int(r['long_missed_points_ge3'])<=int(r['core_points'])
    for k in (3,8,16):equal(r['long_missed_fraction_ge'+str(k)],int(r['long_missed_points_ge'+str(k)])/max(1,int(r['core_points'])),'Run count')
    pixel_checks+=1
  print(json.dumps(dict(stage='INDEPENDENT_PIXELS_CHECKED',seed=s,rows=pixel_checks)),flush=True)
 def mean(a,s,group,k):return st.mean(float(ix[a,s,n][k]) for n in group)
 arithmetic=0
 for d in result['descriptive']:
  group=selected(d['group'],names,meta);sm=[mean(d['arm'],s,group,d['metric']) for s in (23,42,7)]
  assert len(group)==d['n_images']
  equal(st.mean(sm),d['mean'],'Group mean');equal(st.stdev(sm),d['seed_SD'],'Seed SD')
  for x,y in zip(sm,d['seed_means']):equal(x,y,'Seed means')
  arithmetic+=1
 for e in result['effects']:
  a,b=e['contrast'].split('-');group=selected(e['group'],names,meta)
  sm=[st.mean(float(ix[a,s,n][e['metric']])-float(ix[b,s,n][e['metric']]) for n in group) for s in (23,42,7)]
  equal(st.mean(sm),e['estimate'],'Paired effect');equal(st.stdev(sm),e['seed_effect_SD'],'Effect SD')
  for x,y in zip(sm,e['seed_effects']):equal(x,y,'Seed differences')
  arithmetic+=1
 # A separate direct paired-difference implementation reproduces key bad-group CIs.
 effects=[e for e in result['effects'] if e['group']=='bad' and e['metric'] in ('dice','precision','thin_skeleton_recall')]
 group=selected('bad',names,meta);rng=np.random.default_rng(20261201);draw=np.zeros((10000,len(effects)))
 for label in sorted({meta[n]['disease']+'|'+str(meta[n]['any_bad']) for n in group}):
  members=[n for n in group if meta[n]['disease']+'|'+str(meta[n]['any_bad'])==label]
  delta=np.array([[st.mean(float(ix[e['contrast'].split('-')[0],s,n][e['metric']])-float(ix[e['contrast'].split('-')[1],s,n][e['metric']]) for s in (23,42,7)) for e in effects] for n in members])
  cell=np.empty_like(draw)
  for start in range(0,10000,128):
   ids=rng.integers(0,len(members),size=(min(128,10000-start),len(members)));cell[start:start+len(ids)]=delta[ids].mean(1)
  draw+=len(members)/len(group)*cell
 bounds=np.quantile(draw,[.025,.975],axis=0)
 for j,e in enumerate(effects):equal(bounds[0,j],e['ci_low'],'CI lower');equal(bounds[1,j],e['ci_high'],'CI upper')
 for p,h in read(OUT/'INPUTS.json')['protected_before'].items():assert sha(p)==h,p
 evidence=dict(status='PASS',independent_pixel_skeleton_rows=pixel_checks,independent_group_and_effect_checks=arithmetic,independent_primary_key_CIs=len(effects),protected_inputs_unchanged=True,source_sha256=sha(__file__))
 write(OUT/'INDEPENDENT_VERIFICATION.json',evidence)
 def d(a,g,k):return next(x for x in result['descriptive'] if (x['arm'],x['group'],x['metric'])==(a,g,k))
 def e(g,k):return next(x for x in result['effects'] if (x['contrast'],x['group'],x['metric'])==('deeplabv3plus-baseline',g,k))
 main_dice=e('all','dice');bad_dice=e('bad','dice')
 decision=dict(status='VALIDATION_COMPLETE',architecture='DeepLabV3Plus',all3seeds70epochs=True,overall_Dice_vs_baseline=main_dice,bad_Dice_vs_baseline=bad_dice,overall_conditional_CI_above_zero=main_dice['ci_low']>0,bad_conditional_CI_above_zero=bad_dice['ci_low']>0,official_test=False,HRF=False,TTA=False,no_new_algorithm_claim=True)
 write(OUT/'DECISION.json',decision)
 lines=['# DeepLabV3+ / ResNet34: üç seed eğitim ve validation karşılaştırması','',
 'Bu çalışma 1 Aralık 2026’da açık onayla başlatıldı. Tamamlanma (Türkiye): '+datetime.now(timezone(timedelta(hours=3))).isoformat()+'.','',
 '## Ne sınandı?','',
 'Aynı frozen split55 fit480/validation120, raw RGB nearest512, ResNet34 ImageNet encoder başlangıcı ve70epoch bütçesinde sade DeepLabV3+ mimarisi, sade U-Net++ kontrolüyle karşılaştırıldı. Diğer altı U-Net++ kayıp kolu bağlam için korunur; onların hem mimarisi hem kaybı farklı olduğundan bu karşılaştırmalar tek başına saf mimari etkisi değildir.','',
 'Bu, yayımlanmış bir üçüncü mimari referansıdır; yeni bir algoritma veya orijinal DeepLab makalesinin tam yeniden üretimi değildir. Decoder başlangıcı, output stride/dilasyon, ASPP ve dropout mimariye özgüdür; encoder ağırlıkları ve veri/öğrenme protokolü eşlenmiştir.','',
 '## Üç tam eğitim','',
 '| Seed | Epoch | En iyi legacy validation F1 (%) | Seçilen epoch | Girişim / başarılı / AMP atlanan | Süre (saat) |',
 '|---|---:|---:|---:|---|---:|']
 ops=ROOT/'operations/deeplabv3plus_preparation_v1_2026-12-01';training=read(ops/'STATUS.json')
 for r in training['completed']:
  s=read(Path(r['run'])/'training_summary.json');t=s['optimizer_totals']
  lines.append(f"| {r['seed']} | 70 | {100*s['best_validation_F1']:.2f} | {s['best_epoch']} | {t['attempts']} / {t['successful_updates']} / {t['amp_skipped']} | {s['elapsed_seconds']/3600:.3f} |")
 lines+=['','Her koşuda120 girişim/epoch, toplam25.200 girişim; successful_updates+amp_skipped=attempts denetlendi. Best/final/journal/alias hash’leri, kaynak ve konfigürasyon bağları, tüm70epoch örnekleme/geometri izleri doğrulandı. Resume veya önceki kayıtların üzerine yazma yapılmadı.','',
 '## Görüntü başına validation sonuçları','',
 '120 görüntü (28 düşük,92 iyi kalite); her görüntü için üç seed metriği ortalanır. Bu sayı accuracy veya legacy batch-pooled F1 değildir.','',
 '| Kol | Genel Dice (%) | Düşük kalite Dice (%) | İyi kalite Dice (%) | Düşük kalite precision (%) | Düşük kalite ince iskelet recall (%) |',
 '|---|---:|---:|---:|---:|---:|']
 for a in result['arms']:
  values=[d(a,g,k)['mean'] for g,k in [('all','dice'),('bad','dice'),('good','dice'),('bad','precision'),('bad','thin_skeleton_recall')]]
  lines.append('| '+a+' | '+' | '.join(f'{100*x:.4f}' for x in values)+' |')
 lines+=['','## DeepLabV3+ eksi sade U-Net++','',
 'Farklar yüzde puan; aralıklar mevcut üç sabit modele koşullu, eşlenmiş görüntü bootstrap %95 noktasal aralığıdır.','',
 '| Grup | Metrik | Fark [GA] | Seed farkları (yp) |','|---|---|---:|---|']
 for group in ('all','bad','good'):
  for k in ('dice','precision','recall','cldice','thin_skeleton_recall'):
   row=e(group,k);lines.append(f"| {group} | {k} | {100*row['estimate']:+.4f} [{100*row['ci_low']:+.4f}, {100*row['ci_high']:+.4f}] | "+', '.join(f'{100*x:+.4f}' for x in row['seed_effects'])+' |')
 lines+=['','## Yorum ve sınırlar','']
 if main_dice['ci_low']>0:lines+=['Bu validation karşılaştırmasında genel Dice farkının koşullu aralığı sıfırın üzerinde. Bu, FIVES test/HRF veya gelecekteki seed’ler için doğrulanmış üstünlük değildir.']
 elif main_dice['ci_high']<0:lines+=['Bu validation karşılaştırmasında genel Dice farkının koşullu aralığı sıfırın altında; sade U-Net++ kontrolü daha iyi sonuç verdi.']
 else:lines+=['Genel Dice farkının koşullu aralığı sıfırı kapsıyor; bu validation karşılaştırması belirgin üstünlük veya eşdeğerlik kanıtlamıyor.']
 lines+=['',
 '- Üç seed’in tamamı ilk seed’in performansına göre elenmeden çalıştırıldı. Eşik/kayıp/decoder/epoch politikası sonuçlara bakılarak değiştirilmedi.',
 '- Aynı raw RGB nearest512, /255, orijinal GT, baseline flip/rot90, batch4/workers2/AMP, Adam1e-4wd1e-5, CosineTmax70; aynı legacy validationF1 strictgreater checkpoint seçimi.',
 '- Kayıp hesabı, eski QualityObjective’ın sade0.5Dice+0.5BCE değer ve gradyanlarıyla CPU/CUDA/AMP altında eşlendi. Sayısal davranış değiştirilerek avantaj yaratılmadı.',
 '- Tüm çıkarımlar eğitimle aynı contiguous NCHW batch4 ve seçilen epoch’un validation sampler sırasıyla yapıldı. Yeni üç modelde legacyF1 ve görüntü Dice değerleri yeniden üretildi.',
 '- İskelet radius≤1.5 grid pikseli fiziksel damar çapı değildir. İnce recall, precision ve clDice birlikte yorumlanır.',
 '- Bootstrap birimi görüntüdür; üç seed önce görüntü içinde ortalanır.120 görüntü360 bağımsız örnek sayılmaz.10.000 tekrar, seed20261201, hastalık×kalite tabakaları; gelecekteki seed/patient kümelenmesi/çoklu karşılaştırma belirsizliği kapsanmaz.',
 '- Düşük kalite N hücresinde bir görüntü vardır. Eşit-hastalık ve kalite etkileşimleri ikincildir; gözlemsel kaliteye nedensellik atfedilmez.',
 '- Daha önceki FIVES test/HRF sonuçları geliştirme sırasında görüldü. Bu yeni mimari için bu aşamada resmî test veya HRF çıkarımı yapılmadı; TTA yok.',
 '- Eski59 tam eğitim, kaynak/veri/config/checkpoint ve mevcut değerlendirmeler korunur. Yeni üç eğitimle tamamlanmış tam koşu sayısı62 olur.','',
 '## Kayıtlar','',
 'PLAN.json/REGISTRY.json/INFERENCE.json/INPUTS.json: kapsam, sabit checkpoint’ler ve kaynak bağları. per_image.csv:24 model×120=2880 satır. RESULTS.json/effects.csv: tüm olumlu/olumsuz karşılaştırmalar, seed ortalamaları/SD, koşullu aralıklar, hastalık standardizasyonu ve kalite etkileşimleri. VERIFICATION.json/INDEPENDENT_VERIFICATION.json/FINAL_VERIFICATION.json: sayısal, piksel ve hash doğrulamaları.','']
 with (OUT/'RAPOR.md').open('x',encoding='utf-8') as f:f.write('\n'.join(lines))
 write(OUT/'FINAL_VERIFICATION.json',dict(status='VERIFIED_COMPLETE',rows=2880,total_models=24,new_training_runs=3,new_validation_image_forwards=360,official_test=False,HRF=False,TTA=False,completed_utc=datetime.now(timezone.utc).isoformat(),output_sha256={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and p.name not in ('FINAL_VERIFICATION.json','STATUS.json')}))
 (OUT/'STATUS.json').write_text(json.dumps(dict(stage='VERIFIED_COMPLETE',completed_utc=datetime.now(timezone.utc).isoformat())),encoding='utf-8')
 print(json.dumps(dict(status='VERIFIED_COMPLETE',independent_rows=pixel_checks,overall_Dice=main_dice,bad_Dice=bad_dice,report=str(OUT/'RAPOR.md'))),flush=True)
if __name__=='__main__':main()
