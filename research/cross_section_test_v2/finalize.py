"""Publish the complete text report only after independent checks pass."""
from pathlib import Path
from datetime import datetime,timezone,timedelta
import json,hashlib,statistics as st
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'artifacts/cross_section_test_v2_2026-12-02'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def write(p,v):
 with Path(p).open('x',encoding='utf-8') as f:json.dump(v,f,indent=2,ensure_ascii=False,allow_nan=False)
def main():
 v=read(OUT/'VERIFICATION.json');audit=read(OUT/'INDEPENDENT_VERIFICATION.json')
 assert v['status']==audit['status']=='PASS' and audit['independent_prediction_rows']==4380
 for p,h in v['output_sha256'].items():assert sha(OUT/p)==h,p
 results={ds:read(OUT/ds/'RESULTS.json') for ds in ('VAL','FIVES198','FIVES200','HRF')}
 extra=0
 for result in results.values():
  for e in result['effects']:
   assert abs(st.stdev(e['seed_effects'])-e['seed_effect_SD'])<1e-12;extra+=1
 write(OUT/'ADDITIONAL_CHECKS.json',dict(status='PASS',all_effect_seed_SD_reconstructed=extra))
 def d(ds,a,g,k):return next(x for x in results[ds]['descriptive'] if (x['arm'],x['group'],x['metric'])==(a,g,k))
 def e(ds,c,g,k):return next(x for x in results[ds]['effects'] if (x['contrast'],x['group'],x['metric'])==(c,g,k))
 def pp(row):return f"{100*row['estimate']:+.4f} [{100*row['ci_low']:+.4f}, {100*row['ci_high']:+.4f}]"
 primary=[e('FIVES198',c,'bad','dice') for c in ('section_cumulative-baseline','section_cumulative-section_bce','section_cumulative-section_mass')]
 external=e('HRF','section_cumulative-baseline','all','dice')
 decision=dict(status='EVALUATION_COMPLETE',primary_cohort='FIVES198',primary_group='67 low-quality images',cumulative_Dice_contrasts=primary,HRF_cumulative_Dice_vs_baseline=external,prior_test_exposure=True,exploratory=True,confirmatory_p_values=False,new_training_runs=0,optimizer_steps=0,TTA=False)
 write(OUT/'DECISION.json',decision)
 lines=['# Kesit kayıpları: eğitim, validation, FIVES test ve HRF sonuçları','',
 'Tamamlanma (Türkiye): '+datetime.now(timezone(timedelta(hours=3))).isoformat()+'.','',
 '## Araştırma sorusu','',
 'Aynı U-Net++/ResNet34 ve sabit eğitim bütçesinde, GT kesitleri boyunca iki yönlü kümülatif artık hatasını azaltmak, sade CE/Dice kontrolüne ve aynı kesitlerdeki BCE/toplam kütle kontrollerine göre düşük kaliteli görüntülerde Dice ve ince damar–precision ödünleşimini değiştiriyor mu?','',
 'Kümülatif kayıp bilinen bileşenlerin görev özelinde uyarlamasıdır; evrensel özgünlük, ilk yöntem, SOTA veya yayın garantisi iddia edilmez. Üç kolun tamamı korunur; yalnız olumlu görünen seed veya metrikler seçilmedi.','',
 '## Tamamlanan işlemler','',
 '- Üç kol ×üç seed (23,42,7) ×70epoch: dokuz tam eğitim. Önceki62 ile toplam71 tam eğitim korunur; bu sayı tek bir homojen71-model karşılaştırması değildir.',
 '- Fit480/validation120, split55; raw RGB nearest512 /255, aynı ImageNet ResNet34 başlangıcı, batch4/workers2/AMP, Adam1e-4 wd1e-5, CosineTmax70, eşlenmiş örnekleme/geometri izleri.',
 '- Her eğitim8400 optimizer girişimi; dokuz eğitim toplam75.600, başarılı75.599 ve AMP atlanan1. AMP atlaması sayaçlarda kayıtlıdır; bütçe uzatılmadı.',
 '- Best checkpoint eski strict legacy validationF1 kuralıyla seçildi. Test için epoch/eşik/katsayı değişmedi; yeni eğitim, optimizer adımı, ensemble veya TTA yok.',
 '- 12 sabit model: sade kontrolün üç seed’i ve yeni üç kolun dokuz modeli. Validation120 tahminleri ile kontrolün FIVES/HRF tahminleri hash doğrulanarak yeniden kullanıldı.',
 '- Yeni çıkarım:9×200=1800 FIVES ve9×45=405 HRF görüntü/model geçişi. Ayrıca eski kontrolün birer FIVES/HRF tahmini byte düzeyinde tekrar üretildi (2 geçiş).',
 '- FIVES198 ana analiz, önceden tanımlanmış23_A.png/48_A.png dışlamaları; aynı200 tahminden FIVES200 duyarlılık analizi. HRF45 dış veride sağlanan FOV kullanılır; full-frame sonuçlar ikincildir.',
 '',
 '## Görüntü başına Dice (%)','',
 'Önce her görüntü ve seed için metrik, ardından görüntü içinde üç seed ortalaması hesaplanır. Bu değerler accuracy veya legacy batch-pooled F1 değildir; tahminler ensemble edilmez.','',
 '| Kol | VAL120 genel | VAL düşük28 | FIVES198 genel | FIVES198 düşük67 | FIVES198 iyi131 | FIVES200 genel | HRF45 FOV |',
 '|---|---:|---:|---:|---:|---:|---:|---:|']
 for a in results['VAL']['arms']:
  vals=[d(ds,a,g,'dice')['mean'] for ds,g in [('VAL','all'),('VAL','bad'),('FIVES198','all'),('FIVES198','bad'),('FIVES198','good'),('FIVES200','all'),('HRF','all')]]
  lines.append('| '+a+' | '+' | '.join(f'{100*x:.4f}' for x in vals)+' |')
 lines+=['','## Ana karşılaştırma: düşük kaliteli FIVES198 görüntüleri','',
 'Farklar yüzde puan; %95 aralıklar mevcut üç sabit modele koşullu, hastalık×kalite tabakalı eşlenmiş görüntü bootstrap sonuçlarıdır.','',
 '| Karşılaştırma | Dice farkı [GA] | Seed farkları (yp) |','|---|---:|---|']
 for row in [x for x in results['FIVES198']['effects'] if x['group']=='bad' and x['metric']=='dice']:
  lines.append('| '+row['contrast']+' | '+pp(row)+' | '+', '.join(f'{100*x:+.4f}' for x in row['seed_effects'])+' |')
 lines+=['','## Kümülatif kol eksi sade kontrol: diğer uç noktalar','',
 '| Veri/grup | Metrik | Fark [GA] | Seed farkları (yp) |','|---|---|---:|---|']
 for ds,g in [('VAL','bad'),('FIVES198','bad'),('FIVES198','good'),('FIVES200','bad'),('HRF','all')]:
  for k in ('dice','precision','recall','cldice','thin_skeleton_recall','long_missed_fraction_ge8'):
   row=e(ds,'section_cumulative-baseline',g,k)
   lines.append('| '+ds+'/'+g+' | '+k+' | '+pp(row)+' | '+', '.join(f'{100*x:+.4f}' for x in row['seed_effects'])+' |')
 lines+=['','## Önceki eşlenmiş kayıp kolları: betimleyici bağlam','',
 'Önceki yedi U-Net++ kayıp kolu kendi denetlenen raporundan alınmıştır. Bu tablo yeni bir en-iyi-model seçimi veya tüm çiftler için doğrulanmış üstünlük analizi değildir. Diğer tarihsel U-Net/ön işleme/model aileleri kendi protokolleri ve raporlarında korunur.','',
 '| Kol | FIVES198 düşük Dice (%) | Düşük precision (%) | Düşük ince recall (%) | HRF FOV Dice (%) |','|---|---:|---:|---:|---:|']
 oldroot=ROOT/'artifacts/cbdice_evaluation_v1_2026-12-01'
 oldf=read(oldroot/'FIVES198/RESULTS.json');oldh=read(oldroot/'HRF/RESULTS.json')
 def old_d(r,a,g,k):return next(x['mean'] for x in r['descriptive'] if (x['arm'],x['group'],x['metric'])==(a,g,k))
 for a in oldf['arms']:
  vals=[old_d(oldf,a,'bad',k) for k in ('dice','precision','thin_skeleton_recall')]+[old_d(oldh,a,'all','dice')]
  lines.append('| '+a+' | '+' | '.join(f'{100*x:.4f}' for x in vals)+' |')
 for a in ('section_bce','section_mass','section_cumulative'):
  vals=[d('FIVES198',a,'bad',k)['mean'] for k in ('dice','precision','thin_skeleton_recall')]+[d('HRF',a,'all','dice')['mean']]
  lines.append('| '+a+' | '+' | '.join(f'{100*x:.4f}' for x in vals)+' |')
 lines+=['','## Bulguların yorumu','']
 for ds,c,g in [('VAL','section_cumulative-baseline','bad'),('FIVES198','section_cumulative-baseline','bad'),('FIVES198','section_cumulative-section_bce','bad'),('FIVES198','section_cumulative-section_mass','bad'),('HRF','section_cumulative-baseline','all')]:
  row=e(ds,c,g,'dice')
  if row['ci_low']>0:text='bu koşullu noktasal aralıkta pozitif fark'
  elif row['ci_high']<0:text='bu koşullu noktasal aralıkta negatif fark'
  else:text='aralık sıfırı kapsıyor; belirgin üstünlük veya eşdeğerlik kanıtlanmadı'
  lines.append('- '+ds+'/'+g+', '+c+': '+pp(row)+'; '+text+'.')
 lines+=['',
 '## Sınırlar ve karar ilkeleri','',
 '- FIVES test ve HRF önceki geliştirme adımlarında görüldü. Yeni sonuçlar da keşifseldir; bağımsız, hiç görülmemiş doğrulayıcı test iddiası kurulamaz.',
 '- Plan bu yeni test çıkarımlarından önce, validation sonuçlarından sonra kaydedildi. Kayıp/eşik/katsayı ayarı yapılmadı. Önceki eğitimden önceki katsayı kalibrasyonu yalnız fit verisiyle yapılmıştı.',
 '- 10.000 bootstrap tekrarı, seed20261201; üç seed önce görüntü içinde ortalanır.120/198/200/45 görüntü, üçle çarpılıp bağımsız örnek sayılmaz.',
 '- Aralıklar gelecekteki seed değişkenliğini, hasta kümelenmesini ve çoklu karşılaştırmaları kapsamaz; p-değeri veya doğrulayıcı anlamlılık iddiası yoktur. Alt gruplardaki küçük hücreler ve kalite–hastalık ilişkisi korunarak belirtilir.',
 '- Kalite etiketleri gözlemseldir. HRF’de aynı kalite etiketleri yoktur; HRF sonucu genel dış aktarımı ölçer, doğrudan düşük kalite nedensel etkisini ölçmez.',
 '- İnce iskelet radius<=1.5 grid pikseli fiziksel damar çapı değildir. İnce recall artışı precision/Dice/clDice ve uzun kopukluklarla birlikte değerlendirilir. Component/merge ölçüleri klinik topoloji doğruluğunun birebir kanıtı değildir.',
 '- Yeni kesitler yalnız eğitim GT’sinden üretildi. Test GT metrikler içindir; model girdisi, eğitim, checkpoint seçimi veya test zamanlı uyarlama için kullanılmadı.',
 '- Test sonucu olumsuzsa silinmez; yeni yöntem/üstünlük iddiası buna göre daraltılır. Ek eğitim veya yeni aday bu değerlendirmeye gizlice eklenmez.',
 '',
 '## Doğrulama ve kayıtlar','',
 'Sıralı70epoch, optimizer toplamları, eşlenmiş başlangıç/RNG ve örnekleme/geometri izleri; kaynak, best/final/journal/alias hash’leri; değişmeyen veri/FOV kimliği kontrol edildi. Eski kontrolün iki tahmini aynı giriş layout ve AMP altında byte düzeyinde yeniden üretildi.','',
 '4380 görüntü/model metrik satırı ayrı audit betiğiyle OpenCV piksel sayımları, EDT/iskelet ve component/Betti hesapları kullanılarak yeniden denetlendi. Grup/seed ortalamaları, farklar, SD ve temel Dice/precision/ince-recall aralıkları ayrı indeks örnekleme uygulamasıyla kontrol edildi.','',
 '- PLAN.json: kapsam ve analiz planı.',
 '- REGISTRY.json/COHORTS.json/INFERENCE.json/INPUTS.json: model, veri ve tahmin hash bağları.',
 '- per_image.csv:12×(120+200+45)=4380 satır; FIVES198 aynı tahminlerden alt kümedir.',
 '- VAL/FIVES198/FIVES200/HRF alt klasörleri: tüm grup/metrik/seed/fark tabloları.',
 '- VERIFICATION.json/INDEPENDENT_VERIFICATION.json/ADDITIONAL_CHECKS.json/FINAL_VERIFICATION.json: teknik, sayısal ve hash denetimleri.',
 '']
 with (OUT/'RAPOR.md').open('x',encoding='utf-8') as f:f.write('\n'.join(lines))
 for p,h in read(OUT/'INPUTS.json')['protected_before'].items():assert sha(p)==h,p
 write(OUT/'FINAL_VERIFICATION.json',dict(status='VERIFIED_COMPLETE',rows=4380,total_models=12,new_training_runs=0,new_FIVES_test_image_forwards=1800,new_HRF_image_forwards=405,additional_baseline_replay_forwards=2,official_test=True,HRF=True,TTA=False,prior_test_exposure=True,completed_utc=datetime.now(timezone.utc).isoformat(),all_output_sha256={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and p.name not in ('STATUS.json','FINAL_VERIFICATION.json')}))
 (OUT/'STATUS.json').write_text(json.dumps(dict(stage='VERIFIED_COMPLETE',completed_utc=datetime.now(timezone.utc).isoformat())),encoding='utf-8')
 print(json.dumps(dict(status='VERIFIED_COMPLETE',report=str(OUT/'RAPOR.md'),primary=primary,external=external)),flush=True)
if __name__=='__main__':main()
