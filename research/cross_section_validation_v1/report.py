"""Text-only exploratory report. No checkpoint reselection or test inference."""
import json,hashlib
from pathlib import Path
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[2]
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for block in iter(lambda:f.read(1048576),b''):h.update(block)
 return h.hexdigest()
def finish(result,out,evidence):
 def d(a,g,k):return next(x for x in result['descriptive'] if (x['arm'],x['group'],x['metric'])==(a,g,k))
 effects=[x for x in result['effects'] if x['group']=='bad' and x['metric']=='dice']
 decision=dict(status='VALIDATION_COMPLETE',bad_Dice_contrasts=effects,all9runs70epochs=True,official_test=False,HRF=False,TTA=False,no_established_universal_novelty=True,exploratory=True)
 with (out/'DECISION.json').open('x',encoding='utf-8') as f:json.dump(decision,f,indent=2)
 lines=['# Kesit kayıpları: dokuz eğitim ve validation karşılaştırması','',
 'Aynı U-Net++/ResNet34 üzerinde kesit BCE, kesit toplam kütle hatası ve iki yönlü kümülatif hata kayıpları sınandı. Her kol seed23/42/7 ile70epoch çalıştırıldı; ortak katsayı0.005. Sade U-Net++ üç seed kontrolü önceki sabit kayıtlardan kullanıldı.','',
 'Bu çalışma faydası veya evrensel özgünlüğü önceden kanıtlanmış yeni algoritma iddiası taşımaz. Bilinen bileşenlerin görev özelinde uyarlaması ve eşlenmiş kontrol karşılaştırmasıdır.','',
 '## Eğitim bütünlüğü','',
 '| Kol | Seed | Legacy validation F1 (%) | Seçilen epoch | Girişim / başarılı / AMP atlanan | Süre (saat) |',
 '|---|---:|---:|---:|---|---:|']
 state=read(ROOT/'operations/cross_section_training_v1_2026-12-02/STATUS.json')
 for r in state['completed']:
  s=read(Path(r['run'])/'training_summary.json');t=s['optimizer_totals']
  lines.append(f"| {r['arm']} | {r['seed']} | {100*s['best_validation_F1']:.2f} | {s['best_epoch']} | {t['attempts']} / {t['successful_updates']} / {t['amp_skipped']} | {s['elapsed_seconds']/3600:.3f} |")
 lines+=['','Dokuz koşu toplam75.600 optimizer girişimi; her epoch120 ve her koşu8400. Sıralı70epoch CSV, seed başlangıç/RNG, örnekleme/geometri eşliği, kaynak ve best/final/alias hash denetimleri uygulandı. Eski62 tam eğitim korunur; bunlarla toplam71 tam eğitim bulunur. Bu sayı bütün koşulların tek homojen karşılaştırma olduğu anlamına gelmez.','',
 '## Görüntü başına validation','',
 'Aynı VAL120:28 düşük,92 iyi kalite. Dice görüntü başına hesaplanır ve üç seed görüntü içinde ortalanır; accuracy veya legacy batch F1 ile karıştırılmamalıdır.','',
 '| Kol | Genel Dice (%) | Düşük kalite Dice (%) | İyi kalite Dice (%) | Düşük kalite precision (%) | Düşük kalite ince iskelet recall (%) |',
 '|---|---:|---:|---:|---:|---:|']
 for arm in result['arms']:
  vals=[d(arm,g,k)['mean'] for g,k in [('all','dice'),('bad','dice'),('good','dice'),('bad','precision'),('bad','thin_skeleton_recall')]]
  lines.append('| '+arm+' | '+' | '.join(f'{100*x:.4f}' for x in vals)+' |')
 lines+=['','## Düşük kalite Dice farkları','',
 'Yüzde puan; %95 noktasal aralıklar mevcut üç sabit modele koşullu eşlenmiş görüntü bootstrap sonucudur.','',
 '| Karşılaştırma | Fark [GA] | Seed farkları (yp) |','|---|---:|---|']
 for e in effects:
  lines.append(f"| {e['contrast']} | {100*e['estimate']:+.4f} [{100*e['ci_low']:+.4f}, {100*e['ci_high']:+.4f}] | "+', '.join(f'{100*x:+.4f}' for x in e['seed_effects'])+' |')
 lines+=['','## Yorum ve sınırlar','']
 for e in effects:
  a=e['contrast']
  if e['ci_low']>0:msg='koşullu aralık sıfırın üzerinde'
  elif e['ci_high']<0:msg='koşullu aralık sıfırın altında'
  else:msg='koşullu aralık sıfırı kapsıyor; belirgin üstünlük veya eşdeğerlik kanıtlanmadı'
  lines.append(f'- {a}: {msg}.')
 lines+=['',
 '- Yeni resmî FIVES test/HRF çıkarımı ve TTA yapılmadı. Önceki test sonuçları geliştirmede görülmüştür; bu validation sonuçları bağımsız doğrulayıcı test değildir.',
 '- Sonuçlara göre eşik/katsayı/epoch/seed veya checkpoint değiştirilmedi. Best seçimi eski strict legacy validationF1 kuralıdır.',
 '- İnce recall, precision, Dice ve clDice birlikte yorumlanmalıdır; kümülatif kayıp bazı arka plan gradyanlarını negatife çevirebildiğinden precision artışı garanti değildir.',
 '- Kesitler yalnız fit480 GT üzerinden çıkarıldı. Geçerli kesiti olmayan görüntülerde ek kayıp0, temel kayıp korunur; validation ek kaybı0.',
 '- Ortak0.005 katsayı eğitimden önce fit örnekleri üzerindeki gradyan ölçeğiyle belirlendi. Önceki0.01 denetiminin kütle kontrolünde sınırı aşması saklandı; kollar aynı katsayıyı kullanır.',
 '- 10.000 bootstrap tekrarı, seed20261201, hastalık×kalite tabakaları. Görüntüler örneklenir;120 görüntü360 bağımsız görüntü sayılmaz. Gelecekteki seed, hasta kümelenmesi ve çoklu karşılaştırma belirsizliği bu aralıklara dahil değildir.',
 '- Düşük kalite N hücresinde yalnız bir görüntü bulunur. Kalite etkileri gözlemseldir; nedensellik çıkarılmaz.',
 '- Diğer önceki yöntemler ve DeepLab sonuçları kendi eşlenmiş raporlarında korunur; bu rapor yeni üç kayıp ve sade kontrolün12 modelini kapsar.',
 '',
 '## Kayıtlar','',
 'PLAN.json, REGISTRY.json, INFERENCE.json ve INPUTS.json kapsamı ve kaynak bağlarını içerir. per_image.csv1440 model-görüntü satırını; RESULTS.json/effects.csv olumlu ve olumsuz tüm karşılaştırmaları, kalite/hastalık alt gruplarını ve seed değişimini içerir. Piksel sayımları ve temel aralıklar ayrı audit betiğiyle tekrar hesaplanır.','']
 with (out/'RAPOR.md').open('x',encoding='utf-8') as f:f.write('\n'.join(lines))
 hashes={str(p.relative_to(out)):sha(p) for p in out.rglob('*') if p.is_file() and p.name not in ('FINAL_VERIFICATION.json','STATUS.json')}
 final=dict(status='VERIFIED_COMPLETE',rows=1440,total_models=12,new_training_runs=9,new_validation_image_forwards=1080,official_test=False,HRF=False,TTA=False,completed_utc=datetime.now(timezone.utc).isoformat(),output_sha256=hashes)
 with (out/'FINAL_VERIFICATION.json').open('x',encoding='utf-8') as f:json.dump(final,f,indent=2)
 (out/'STATUS.json').write_text(json.dumps(dict(stage='VERIFIED_COMPLETE',completed_utc=final['completed_utc'])),encoding='utf-8')
 print(json.dumps(dict(status='VERIFIED_COMPLETE',report=str(out/'RAPOR.md'),rows=1440)),flush=True)
