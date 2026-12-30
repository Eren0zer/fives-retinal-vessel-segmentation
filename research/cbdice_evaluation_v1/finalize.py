"""Publish report only after independent audit passes; preserve evaluation receipts."""
from pathlib import Path
import json,hashlib
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'artifacts/cbdice_evaluation_v1_2026-12-01'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def write(p,x):
 with Path(p).open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
def main():
 v=read(OUT/'VERIFICATION.json');audit=read(OUT/'INDEPENDENT_VERIFICATION.json')
 assert v['status']==audit['status']=='PASS' and audit['independent_prediction_rows']==7665
 extra_paths=[ROOT/'operations/cbdice_evaluation_v1_2026-12-01'/n for n in ('STATISTICAL_SELF_CHECKS.json','ARCHIVE_PROVENANCE_CHECK.json')]
 for p in extra_paths:assert read(p)['status']=='PASS'
 for p,h in v['output_sha256'].items():assert sha(OUT/p)==h,p
 result={ds:read(OUT/ds/'RESULTS.json') for ds in ('VAL','FIVES198','FIVES200','HRF')}
 arms=result['VAL']['arms']
 import statistics as independent_stats
 checked_sd=0
 for cohort_result in result.values():
  for effect in cohort_result['effects']:
   assert abs(independent_stats.stdev(effect['seed_effects'])-effect['seed_effect_SD'])<1e-12
   checked_sd+=1
 write(OUT/'ADDITIONAL_CHECKS.json',dict(status='PASS',independently_reconstructed_effect_seed_SD=checked_sd,extra_verification_sha256={str(p):sha(p) for p in extra_paths}))
 def d(ds,a,g,k):return next(x for x in result[ds]['descriptive'] if (x['arm'],x['group'],x['metric'])==(a,g,k))
 def e(ds,c,g,k):return next(x for x in result[ds]['effects'] if (x['contrast'],x['group'],x['metric'])==(c,g,k))
 def pp(x):return f"{100*x['estimate']:+.4f} [{100*x['ci_low']:+.4f}, {100*x['ci_high']:+.4f}]"
 primary=e('FIVES198','cbdice-baseline','bad','dice')
 own=e('FIVES198','branch_interval-cbdice','bad','dice')
 decision=dict(status='EVALUATION_COMPLETE',scope='Published cbDice matched reference; no new method claim',
  primary_cohort='FIVES198',primary_group='67 low-quality images',cbDice_minus_baseline_low_quality_Dice=primary,
  branch_interval_minus_cbDice_low_quality_Dice=own,
  cbDice_Dice_interval_entirely_positive=primary['ci_low']>0,
  branch_interval_Dice_interval_entirely_positive_vs_cbDice=own['ci_low']>0,
  interpretation='Pointwise conditional exploratory evidence only; prior test exposure, sparse disease cells and multiple comparisons prevent an untouched confirmatory superiority claim.',
  section_done=True,additional_training_started=False,additional_threshold_or_checkpoint_selection=False)
 write(OUT/'DECISION.json',decision)
 lines=['# cbDice referans karşılaştırması: tamamlanan eğitim ve değerlendirme','',
 'Tarih: 1 Aralık 2026. Bu bölüm tamamlandı. Üç cbDice eğitimi, validation karşılaştırması, FIVES resmî test kümesinde değerlendirme ve HRF dış veri değerlendirmesi çalıştırıldı. Test sırasında yeni eğitim, optimizer adımı, TTA veya parametre/epoch/eşik araması yapılmadı.','',
 '## Araştırma sorusu','',
 'Yayımlanmış cbDice kaybı, aynı U-Net++/ResNet34, veri bölmesi ve eğitim bütçesi altında ham CE/Dice kontrolüne ve önceki kayıp kollarına göre düşük kaliteli görüntülerde Dice, ince damar yakalama ve precision ödünleşimini nasıl değiştiriyor? cbDice bizim önerdiğimiz yeni bir algoritma değildir.','',
 '## Eğitim ve kayıt denetimi','',
 '| Seed | Epoch | Legacy en iyi validation F1 (%) | Seçilen epoch | Girişim / başarılı / AMP atlanan | Süre (saat) |','|---|---:|---:|---:|---|---:|']
 for r in read(ROOT/'operations/cbdice_reference_v1_2026-11-30/STATUS.json')['completed']:
  summary=read(Path(r['run'])/'training_summary.json');t=r['optimizer_totals']
  lines.append(f"| {r['seed']} | 70 | {100*r['best_validation_F1']:.2f} | {r['best_epoch']} | {t['attempts']} / {t['successful_updates']} / {t['amp_skipped']} | {summary['elapsed_seconds']/3600:.3f} |")
 lines+=['','Toplam 210 epoch ve25.200 optimizer girişimi; tümü başarılı, AMP atlanan0. Kontrol edilen21 modelin her birinde sıralı70 epoch, aynı120 girişim/epoch bütçesi, eşlenmiş başlangıç/RNG, örnekleme ve geometri izleri, kaynak dosyaları ve best/final/journal/alias hash’leri doğrulandı.','',
 '## Görüntü başına Dice sonuçları','',
 'Aşağıdaki metrikler her görüntüde ayrı hesaplanıp üç sabit seed üzerinde ortalanır. Model tahminleri birleştirilerek ensemble yapılmaz. Bu tablo legacy batch-pooled F1 veya accuracy değildir.','',
 '| Kol | Validation120 genel (%) | Validation düşük28 (%) | FIVES198 genel (%) | FIVES198 düşük67 (%) | FIVES198 yüksek131 (%) | FIVES200 genel (%) | HRF45 FOV (%) |',
 '|---|---:|---:|---:|---:|---:|---:|---:|']
 for a in arms:
  cells=[('VAL','all'),('VAL','bad'),('FIVES198','all'),('FIVES198','bad'),('FIVES198','good'),('FIVES200','all'),('HRF','all')]
  lines.append('| '+a+' | '+' | '.join(f"{100*d(ds,a,g,'dice')['mean']:.4f}" for ds,g in cells)+' |')
 lines+=['','## Düşük kalite FIVES198: cbDice karşılaştırmaları','',
 'Farklar yüzde puan; köşeli parantezler eşlenmiş görüntü bootstrap %95 noktasal, koşullu güven aralıklarıdır. Pozitif Dice/precision/recall farkı ilk kol lehinedir.','',
 '| Karşılaştırma | Dice farkı [GA] | Precision farkı [GA] | İnce iskelet recall farkı [GA] | Dice artan seed |',
 '|---|---:|---:|---:|---:|']
 contrasts=['cbdice-baseline']+[a+'-cbdice' for a in arms[1:-1]]
 for c in contrasts:
  x=e('FIVES198',c,'bad','dice')
  lines.append('| '+c+' | '+' | '.join(pp(e('FIVES198',c,'bad',k)) for k in ('dice','precision','thin_skeleton_recall'))+f" | {x['seeds_positive']}/3 |")
 lines+=['','## Yapısal hata ve dış veri','',
 '| Kol | Düşük kalite precision (%) | Düşük kalite recall (%) | Düşük kalite clDice (%) | Düşük kalite ince recall (%) | Düşük kalite uzun kaçırılmış oran (%) | Düşük kalite FP komşuluk vekili / görüntü | HRF clDice (%) | HRF tüm-kare Dice (%) |',
 '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
 for a in arms:
  vals=[100*d('FIVES198',a,'bad',k)['mean'] for k in ('precision','recall','cldice','thin_skeleton_recall','long_missed_fraction_ge8')]+[d('FIVES198',a,'bad','fp_component_merge_proxy')['mean'],100*d('HRF',a,'all','cldice')['mean'],100*d('HRF',a,'all','full_frame_dice')['mean']]
  lines.append('| '+a+' | '+' | '.join(f'{x:.4f}' for x in vals)+' |')
 lines+=['','## Bulguların sınırı ve karar','']
 if primary['ci_low']>0:
  lines+=['cbDice–baseline düşük kalite Dice aralığı sıfırın üzerinde. Bu sabit modeller ve değerlendirme kümesi için olumlu keşifsel bulgudur; tüm yöntemlere, gelecekteki seed’lere veya literatüre karşı genel üstünlük kanıtı değildir.']
 elif primary['ci_high']<0:
  lines+=['cbDice–baseline düşük kalite Dice aralığı sıfırın altında. Bu koşullarda cbDice genel bir iyileştirme sağlamadı; yayımlanmış bir geometrik kaybın eklenmesi tek başına kazanç garantilemiyor.']
 else:lines+=['cbDice–baseline düşük kalite Dice aralığı sıfırı kapsıyor. Bu değerlendirme cbDice için belirgin Dice üstünlüğü veya eşdeğerlik kanıtlamıyor.']
 if own['ci_low']>0:
  lines+=['Dal aralığı kolunun cbDice’a göre düşük kalite Dice farkı aralığı sıfırın üzerinde; yine keşifsel ve bu protokole koşulludur.']
 elif own['ci_high']<0:
  lines+=['Dal aralığı kolunun cbDice’a göre düşük kalite Dice farkı aralığı sıfırın altında. Bu nedenle dal aralığı yönteminin cbDice’tan daha iyi olduğu söylenemez.']
 else:lines+=['Dal aralığı–cbDice Dice farkının aralığı sıfırı kapsıyor; ikisi arasında güvenilir Dice üstünlüğü kurulamaz.']
 lines+=['',
 'Precision ve ince iskelet recall sonuçları aynı tabloda değerlendirilmelidir. Daha fazla ince damar yakalama daha fazla yanlış pozitif pahasına olabiliyor. Bildiride olumlu ve olumsuz bütün kollar birlikte verilmeli; bu bölümün sonucu yeni bir özgün algoritma/SOTA iddiası olarak yazılmamalıdır.','',
 'Bu karşılaştırma için ek eğitim veya yeniden seçim gerekmiyor. Bir sonraki iş, ana araştırma sorusuna uygun mevcut deney ailelerini ayrı tutarak sonuç/tartışma bölümünü yazmak ve danışmanla katkı iddiasını netleştirmek.','',
 '## Sabit protokol ve sınırlılıklar','',
 '- Aynı U-Net++/ResNet34; model seed23/42/7; split55, fit480/validation120; raw RGB, nearest512, /255; batch4 eğitim, Adam1e-4/weight decay1e-5, CosineTmax70, AMP,70epoch.',
 '- cbDice resmî kaynak commit’i e794eba2f2a05f61f6861920e204805470599b46: makale dönemi reciprocal skeleton-radius normalizasyonu ve explicit topology-preserving iskelet. Ekim2024 linear güncellemesi karıştırılmadı.',
 '- Kayıp0.5BCE+0.25 mevcut DiceLoss+0.25(1+resmî negatif cbDice); alpha=beta=1 sabit. Criterion float32, model AMP. Arşiv baseline Dice’ının AMP aritmetiğiyle bit düzeyi eşitlik iddia edilmez; bu uygulama ayrıntısı karşılaştırmanın sınırıdır. EDT CPU’da SciPy ile görüntü başına. Bu, özgün nnU-Net deneyinin birebir yeniden üretimi değildir; mevcut Dice reduction/smoothing korunur ve cuCIM ile bit düzeyi eşitlik iddia edilmez.',
 '- Validation: eğitimle aynı contiguous NCHW batch4 ve seçilen epoch’un validation örnekleme sırası. Üç yeni cbDice modelinin legacyF1 ve görüntü Dice değerleri tam yeniden üretildi.',
 '- Test/HRF: önceki bütün kontrol tahminleriyle aynı batch1 decode_record CHW-stride/CUDA AMP yolu. Validation ile testin bellek biçimi/batch’i ayrıdır; aynı karşılaştırma içinde biçimler karıştırılmaz.',
 '- Eşik sabit: round(sigmoid×255) uint8≥128. TTA, testte optimizasyon/adaptasyon, checkpoint veya eşik araması yok.',
 '- FIVES198 ana kümesi önceden belirlenmiş23_A.png ve48_A.png dışlamasını korur; FIVES200 duyarlılık analizi aynı200 tahminden hesaplanır.67 düşük/131 yüksek kaliteli görüntü vardır.',
 '- HRF45: h/dr/g başına15; FOV iskeletleştirmeden önce uygulanır. HRF’de FIVES kalite etiketleri yok; sonuçlar doğal düşük kaliteye özel fayda veya supervised HRF benchmark’ı değildir.',
 '- İnce iskelet radius≤1.5, uzun kaçırılmış oran≥8 grid noktası;3/16 duyarlılıkları kaydedildi. Bunlar fiziksel damar çapı/uzunluğu değildir. FP komşuluk vekili aynı GT bileşeni içindeki yanlış kısa yolları kaçırabilir; anatomik yanlış bağlantı sayısı değildir.',
 '- Her görüntüde üç seed metriği önce ortalanır.120/198/200/45 görüntü, üç katı bağımsız örnek gibi sayılmaz.10.000 bootstrap, seed20261201, FIVES hastalık×kalite/HRF hastalık tabakaları; hasta kümelenmesi ve gelecekteki eğitim varyansı kapsanmaz. Çoklu karşılaştırma için eşzamanlı kapsama veya yeni doğrulayıcı p-değeri yok.',
 '- Eşit-hastalık sonuçları ve kalite etkileşimleri JSON’da ikincildir; eksik hücreler hesaplanmaz. Validation düşük kalite N hücresinde yalnız bir görüntü vardır; gözlemsel kalite etkileşimi nedensellik kanıtı değildir.',
 '- FIVES test ve HRF sonuçları daha önce proje geliştirme aşamalarında görüldü. Bu yeni sonuçlar hiç görülmemiş doğrulayıcı son test olarak sunulamaz.',
 '- Önceki farklı mimari, ön işleme ve kalite modülü aileleri bu21 modeli tek homojen deney olarak birleştirmez.','',
 '## Doğrulama ve dosyalar','',
 '- PLAN.json/REGISTRY.json: skor öncesi kapsam, kullanıcı onayı ve21 sabit checkpoint.',
 '- COHORTS.json/INPUTS.json/INFERENCE.json: görüntü üyeliği, korunan hash’ler ve63 tahmin arşivi makbuzu. Eski tahminler hash ile tekrar kullanıldı; cbDice validation360, FIVES1200 ve HRF270 yeni görüntü çıkarımı yapıldı.',
 '- per_image.csv:7665 benzersiz model–görüntü satırı. VAL, FIVES198, FIVES200, HRF alt klasörleri: bütün metrikler, seed ortalamaları/SD, koşullu GA, hastalık standardizasyonu ve kalite etkileşimi.',
 '- VERIFICATION.json ve INDEPENDENT_VERIFICATION.json: kaynak/veri/model değişmezliği, eski kontrol metriklerini yeniden üretme, her satırda bağımsız OpenCV sayımları/EDT, FOV/clDice/topoloji sayımı ve ana metrikler için bağımsız bootstrap doğrulaması.',
 '- FINAL_VERIFICATION.json: tamamlanmış rapor ve sonuçların son hash manifesti. Kod/veri/config/checkpoint veya eski sonuçlar değiştirilmedi.','',
 'Kaynak: [cbDice resmî deposu ve sabit sürüm](https://github.com/PengchengShi1220/cbDice/tree/e794eba2f2a05f61f6861920e204805470599b46).','']
 with (OUT/'RAPOR.md').open('x',encoding='utf-8') as f:f.write('\n'.join(lines))
 manifest={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and p.name not in ('STATUS.json','FINAL_VERIFICATION.json')}
 write(OUT/'FINAL_VERIFICATION.json',dict(status='VERIFIED_COMPLETE',completed_utc=datetime.now(timezone.utc).isoformat(),section_done=True,models=21,rows=7665,independent_audit='PASS',all_output_sha256=manifest,report_source_sha256=sha(__file__),completion_runner_sha256=sha(Path(__file__).with_name('complete.py')),additional_verification_sha256={str(p):sha(p) for p in extra_paths},new_training_runs=0,optimizer_steps=0,official_test_evaluated=True,HRF_evaluated=True,TTA=False))
 (OUT/'STATUS.json').write_text(json.dumps(dict(stage='VERIFIED_COMPLETE',completed_utc=datetime.now(timezone.utc).isoformat(),rows=7665),indent=2),encoding='utf-8')
 print(json.dumps(dict(status='VERIFIED_COMPLETE',report=str(OUT/'RAPOR.md'),primary=primary,branch_vs_cbDice=own)),flush=True)
if __name__=='__main__':main()
