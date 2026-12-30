"""Freeze preparation only after the actual guarded-entry resource check passes."""
from pathlib import Path
import sys,json
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'benchmark'))
from research.interval_collar_v1.cache import DEST,read,sha
from research.interval_collar_v1.training import HERE,prepare,preflight,load_prepared
from utils.training_state import atomic_json
def main():
 pipeline=DEST/'PIPELINE_RESOURCE_CHECKS_v2.json';p=read(pipeline)
 assert p['status']=='PASS' and p['spawn_safe_entry'] is True and p['num_workers']==2 and p['optimizer_steps']==0
 assert read(DEST/'PROTECTED_CHECKS.json')['status']=='PASS'
 result=prepare()
 # Add the mandatory concurrent-loader/GPU receipt before releasing any executable configuration.
 ready=read(HERE/'READINESS.json')
 for q in (pipeline,DEST/'PIPELINE_RESOURCE_CHECKS.json'):
  ready['evidence_files'][str(q)]=sha(q)
 ready.update(released_utc=datetime.now(timezone.utc).isoformat(),release_entry=str(Path(__file__)),
  actual_pipeline_resource_check_passed=True,notice_pending=True,long_training_started=False)
 atomic_json(HERE/'READINESS.json',ready)
 checks=[]
 for r in read(HERE/'prepared/MATRIX.json')['records']:
  checks.append(dict(arm=r['arm'],**preflight(load_prepared(r['config']))))
 assert not (ROOT/'operations/interval_collar_seed23_v1_2026-11-29/LONG_RUN_NOTICE.json').exists()
 report=dict(status='READY_PENDING_LONG_RUN_NOTICE',created_utc=datetime.now(timezone.utc).isoformat(),
  real_FIVES_optimizer_steps=0,new_training_runs_started=0,initial_runs=2,seed=23,epochs_per_run=70,
  first_stage_planned_attempts=16800,coefficient=.005,prepared=result,preflight=checks,
  readiness_sha256=sha(HERE/'READINESS.json'),
  prior_resource_failure_preserved=True,
  resource_interpretation='First run had unguarded worker entry and another CPU geometry check alive. Repeat used real-training guarded entry after other checks exited. Both conditions changed; do not attribute all improvement to one isolated cause.',
  remaining_seeds_automatic=False,official_test=False,HRF=False,TTA=False)
 atomic_json(DEST/'FINAL_READINESS.json',report)
 ram=p['resources']['observed_minimum_available_ram_bytes']/1024**3
 commit=p['resources']['observed_minimum_available_commit_bytes']/1024**3
 gpu=p['resources']['peak_cuda_allocated_bytes']/1024**3
 text=f"""# Aralık/arka plan kaybı: eğitim öncesi doğrulama
Tarih: 29 Kasım 2026

Durum: **Uzun eğitim öncesi bildirim bekleniyor. Yeni gerçek eğitim başlatılmadı.**

## Hazırlanan karşılaştırma
- Seed23 için iki ayrı70epoch koşusu: coupled_interval_collar ve decoupled_interval_collar.
- Aynı düz U-Net++/ResNet34, aynı offline ImageNet başlangıcı, raw RGB512 nearest, split55 fit480/validation120.
- Batch4,workers2,AMP,Adam1e-4/wd1e-5,CosineTmax70; her koşu8400 planlı optimizer girişimi.
- Temel0.5Dice+0.5BCE değişmedi. Her iki kolda ek katsayı0.005; pencere8,Top25%,GT0 bandı2piksel.
- Fark yalnız arka plan aralıklarının pozitif zor aralıklara bağlı veya bağımsız seçilmesi.
- Koşu başında görüntü/maskeye müdahale yok; yalnız GT üzerinden eğitim metadatası okunur. Çıkarımda görüntü tek girdidir.

## Tamamlanan kontroller
- Bağımsız NumPy değerleri, sonlu fark gradyanları ve torch gradcheck; boş GT, boş band, uç logitler ve piksel sayısı normalizasyonu.
-600 görüntüde9600 dönüşüm/etiket kontrolü;12,164,888 arka plan pikseli ve3,055,736 çekirdek noktası.
- KD-tree ile en yakın sahiplik mesafeleri birebir eşit;598 boş olmayan maskenin9568 dönüşümünde kanonik sahiplik korunuyor.
-480 fit ve120 validation tensörleri, maskeler ve rastgele geometri/draw sırası eski yükleyiciyle byte düzeyinde aynı.
- Seed23 başlangıç ağırlıkları ve başlangıç sonrası RNG eski düz kontrolle aynı; eğitim adaptörü her epoch eski kayıtlı draw/geometri izini doğrular.
-32 fit görüntüsünde iki kol için çıktı gradyanı kontrolü: ağırlıklı norm oranlarının medyanı yaklaşık0.226, en yükseği yaklaşık0.243. Ortak0.005 katsayısı değiştirilmedi; validation ile katsayı seçilmedi.
- Gerçek iki işçi açıkken16 kısa AMP ileri/geri geçiş sonlu. Adam boyutunda GPU rezervi ayrıldı. Hiç FIVES optimizer adımı atılmadı; model parametreleri aynı kaldı. BN tamponları yalnız atılan probe modelinde değişti.
- Sentetik iki kollu optimizer/scheduler/validation/transaction kontrolü geçti; best/final ve alias hash'leri ile iki CSV doğrulandı. Sentetik v1 ve v2 kayıtları ayrı tutuldu.
-147 korunan girdi/GT/makbuz dosyası ve bağlı eski kaynak hash'leri değişmedi.18 eşlenmiş eski koşunun36 best/final checkpoint'i ve alias'ları, iki CSV'de70 sıralı epoch ve8400 girişim/koşu doğrulandı.

## Kaynak kontrolündeki ilk başarısızlık
İlk eşzamanlı kontrolün boş RAM/commit payı1.74/1.60GiB ile dondurulmuş2/3GiB eşiklerinin altındaydı. İlk başarısız rapor silinmedi ve başarılı sayılmadı.
Bu ölçümde kontrol programının üst düzey ML importları Windows işçilerinde yeniden yükleniyordu ve ayrı CPU geometri kontrolü de çalışıyordu. Geometri kontrolü tamamlandıktan sonra, gerçek eğitimdeki minimal ve korumalı girişle aynı ölçüm tekrarlandı. İki koşul birlikte değiştiğinden tek başına hangisinin ne kadar payı olduğu izole edilmedi.
Tekrarda minimum boş RAM **{ram:.2f}GiB**, minimum commit **{commit:.2f}GiB**, tepe ayrılmış GPU belleği **{gpu:.2f}GiB**; eşikler geçildi. Workers/batch/model/veri/kayıp katsayısı veya kaynak eşikleri değiştirilmedi. Bu kısa ölçüm saatler boyunca sabit hız garantisi vermez.

## Uzun aşamanın sınırı ve süre
İlk aşama yalnız iki seed23 koşusudur; yaklaşık3–4saat planlama aralığıdır, kesin süre değildir. Yeni operatörde warm ileri/geri ölçümleri yaklaşık0.64–0.66s; gerçek veri akışıyla iki ardışık geri yayılım yaklaşık0.67–0.70s/mini-batch olduğundan tek ölçümden kesin tamamlanma saati çıkarılmaz.
Seed42 ve7 otomatik hazırlanmadı/başlatılmadı. Önceden yazılmış seed23 validation kaynak-seçim kapısı ve tüm sonuçların açık raporu sonrasında karar verilir.
Özgünlük veya kazanım kanıtlanmış değildir; bu kontrollü deney dar eşleştirme hipotezini sınar. cbDice gibi eksik yayımlanmış kontrol gereksinimi ve önceki validation incelemelerinden kaynaklanan keşifsel nitelik sürmektedir.
Yeni resmî test, HRF, TTA veya resume yapılmadı. Önceki54 tam eğitim korunur; bu kontrol onları yeni bir eğitimle yeniden üretmiş sayılmaz.

## Makinece denetlenebilir kayıtlar
- research/interval_collar_v1/prepared/MATRIX.json
- research/interval_collar_v1/READINESS.json
- artifacts/interval_collar_preparation_v1_2026-11-29/FINAL_READINESS.json
- Aynı artifacts klasöründeki MATH_CHECKS,GEOMETRY_CHECKS,OWNERSHIP_CHECKS,LOADER_CHECKS,RESOURCE_CHECKS,ADAPTER_CHECKS_v2,PROTECTED_CHECKS ve PIPELINE_RESOURCE_CHECKS_v2 raporları.
"""
 with (DEST/'RAPOR.md').open('x',encoding='utf-8') as f:f.write(text)
 print(json.dumps({k:v for k,v in report.items() if k not in ('preflight','resource_interpretation')}))
if __name__=='__main__':main()
