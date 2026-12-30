"""Release preparation only after all fixed checks pass; never starts training."""
from pathlib import Path
import sys,json
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'benchmark'))
from research.cbdice_reference_v1.training import HERE,DEST,OPS,read,prepare,load_prepared,preflight,verify_files
from research.cbdice_reference_v1.official import sha
def main():
 names=('MATH_CHECKS.json','ADAPTER_CHECKS.json','PROTECTED_AND_INITIALIZATION_CHECKS.json','LOADER_RESOURCE_TIMING_CHECKS.json','DEVICE_CHECKS.json')
 for name in names:
  d=read(DEST/name)
  if d['status']!='PASS':raise ValueError('Readiness condition failed:'+name)
  verify_files(d.get('source_files',{}))
 previous=ROOT/'artifacts/six_loss_three_seed_validation_v1_2026-11-30/INPUTS.json'
 protected=read(previous)['protected_before'];verify_files(protected)
 result=prepare();matrix=read(HERE/'prepared/MATRIX.json')
 ready=read(HERE/'READINESS.json');ready['evidence_files'][str(DEST/'DEVICE_CHECKS.json')]=sha(DEST/'DEVICE_CHECKS.json')
 from utils.training_state import atomic_json
 atomic_json(HERE/'READINESS.json',ready)
 launch_checks=[dict(seed=r['seed'],**preflight(load_prepared(r['config']))) for r in matrix['records']]
 assert not(OPS/'LONG_RUN_NOTICE.json').exists()
 runtime=read(DEST/'LOADER_RESOURCE_TIMING_CHECKS.json');planning=runtime['time_planning'];resources=runtime['resources']
 report=dict(status='READY_PENDING_LONG_RUN_NOTICE',created_utc=datetime.now(timezone.utc).isoformat(),prepared=result,
  preflight=launch_checks,new_training_runs_started=0,real_FIVES_optimizer_steps=0,official_test=False,HRF=False,TTA=False,
  previous_protected_inputs_unchanged_after_runtime=len(protected),planning=planning,
  evidence={str(HERE/'READINESS.json'):sha(HERE/'READINESS.json'),**{str(DEST/n):sha(DEST/n) for n in names}})
 with (DEST/'FINAL_READINESS.json').open('x',encoding='utf-8') as f:json.dump(report,f,indent=2)
 ram=resources['observed_minimum_available_ram_bytes']/1024**3
 commit=resources['observed_minimum_available_commit_bytes']/1024**3
 gpu=resources['peak_cuda_allocated_bytes']/1024**3
 lower=planning['three_runs_hours_lower'];upper=planning['three_runs_hours_upper']
 text=f"""# cbDice yayımlanmış referansı: hazırlık
Tarih: 30 Kasım 2026

**Durum: hazırlık kontrolleri geçti; uzun eğitim başlamadı.**

## Sabit karşılaştırma
- Planlanan kapsam: üç seed (23,42,7), her biri70 epoch ve8400 girişim; toplam25,200 planlı optimizer girişimi.
- Aynı offline U-Net++/ResNet34 başlangıcı ve RNG; aynı split55 fit480/validation120, rawRGB512 nearest, batch4,workers2,AMP,Adam1e-4/wd1e-5,CosineTmax70.
- Legacy best validation F1 strict-greater checkpoint seçimi korunur. Resmî test/HRF/TTA/resume açılmadı.
- Bu yayımlanmış kayıp kontrolüdür; yeni algoritmamız veya makalenin bütün nnU-Net deneylerinin yeniden üretimi değildir.

## Resmî kaynak ve uyarlama
[Makale](https://papers.miccai.org/miccai-2024/paper/0458_paper.pdf) ve [sabit yazar kodu](https://github.com/PengchengShi1220/cbDice/tree/e794eba2f2a05f61f6861920e204805470599b46) temel alındı.
- Makale dönemi commit: e794eba2f2a05f61f6861920e204805470599b46 (2 Eylül2024). Yedi resmî dosya, Git blob ve SHA256 ile doğrulandı; lisans korundu.
- Orijinal karşılıklı yarıçap normalizasyonu seçildi. Ekim2024 sonrası doğrusal normalizasyonla karıştırılmadı.
- Makalenin topolojiyi koruyan seçeneği açıkça etkin: EulerCharacteristic,probabilistic=False,num_iter5. Varsayılan morfolojik dal sessizce kullanılmadı.
- Sabit alpha=beta=1:0.5BCE+0.25mevcut DiceLoss+0.25(1+resmî negatif cbDice). Sabit+1 yalnız kayıp ofsetidir; gradyanı değiştirmez. Baseline Dice formülü, batch azaltımı ve smoothing korunur. Kayıp float32 hesaplandığından eski AMP baseline bileşeniyle bit düzeyinde sayısal eşitlik iddia edilmez; bu eşlenmiş protokolde bir bileşik kayıp uyarlamasıdır.
- Tek çıktı logits'i kayıpta[0,z] iki-logit softmax'a bağlandı; model parametresi eklenmedi.
- EDT görüntüler arasında karışmadan SciPy CPU'da tam Öklid uzaklığıyla hesaplanır ve cihaza geri taşınır; MONAI'nin CPU yaklaşımıyla aynı kanal mantığıdır. GPU cuCIM ile bit eşitliği iddiası yoktur.
- Eğitim kaybı float32, model AMP'dir. MONAI/nnU-Net/cuPy/cuCIM paketi kurulmadı.
- Resmî float32 fonksiyonlar değiştirilmedi. Double gradcheck'te resmî indexed-assignment tür uyuşmazlığı için yalnız test yolunda eşdeğer seçim kullanıldı; float32 değer ve gradyan eşitliği ayrıca doğrulandı. İlk başarısız test kaydı korunur.

## Geçen kontroller
- Seçilmiş24/32/48 sentetik gridlerde CPU/CUDA iskelet, EDT, değer ve AMP logit gradyanı eşliği.
- Bağımsız NumPy formülü, sonlu fark, gradcheck; boş/tam maskeler, uç logits, no-grad geometri ve RNG değişmezliği.
- EDT için bağımsız OpenCV ve kaba-kuvvet uzaklık hesabı; batch ekseninin uzaysal eksen sayılmadığı kontrolü.
- Seçilmiş sentetik şekillerde komponent/Euler korunumu.
- Gerçek600 maskenin512 gridinde yalnız0/255 olması; görüntü, maske ve D4 dönüşümlerinin bağımsız okumayla birebir eşliği.
-480 çekimlik ilk epoch izi arşivle aynı. Üç seed'in başlangıç ağırlıkları ve RNG'si eski düz kontrolle aynı.
- Sentetik iki optimizer adımı: Adam/scheduler/validation, transaction, iki CSV, best/final/alias hash'leri; bildirimsiz başlatma ve config değişikliği reddi.
- Gerçek iki işçi açıkken120 fit ileri/geri ve30 validation mini-batch; FIVES optimizer adımı **0**. Parametreler değişmedi; yalnız atılan probe modelindeki BN tamponları güncellendi.
- Önceki{len(protected)} korunan dosya runtime sonrasında da aynı hash'te.

## Kaynaklar ve süre
- Tepe ayrılan GPU belleği:{gpu:.2f}GiB; minimum boş RAM:{ram:.2f}GiB; minimum boş commit:{commit:.2f}GiB.
- Fit geçişi:{runtime['fit_wall_seconds']:.1f}s; validation:{runtime['validation_wall_seconds']:.1f}s.
- Çift okunan veri-parite kontrolünün IO'su çıkarıldığında ölçülen tam geçiş:{runtime['measured_epoch_seconds_without_duplicate_IO']:.1f}s.
- Üç70epoch koşusu için planlama aralığı **{lower:.1f}–{upper:.1f}saat**. Bu kesin bitiş saati değildir.
- Probe Adam adımı ve gerçek checkpoint yazımı yapmaz. Tahmine epoch başına3s IO varsayımı ve%15–80 ek pay kondu; RAM, diğer uygulamalar ve modelin öğrenme sırasında değişen geometrisi hızı etkileyebilir.
- Katsayı, maskeler, veri bölmesi veya eşikler validation sonucuna göre ayarlanmadı. Probe validation skorları model başarısı olarak raporlanmadı.

Uzun eğitim için ayrı kapsamlı bildirim gerekir; bu hazırlık çalışması seriyi başlatmaz.
"""
 with (DEST/'RAPOR.md').open('x',encoding='utf-8') as f:f.write(text)
 print(json.dumps(dict(status=report['status'],new_runs=3,epochs_each=70,new_training_runs_started=0,
  planning_hours=[lower,upper],minimum_free_RAM_GiB=ram,minimum_free_commit_GiB=commit,report=str(DEST/'RAPOR.md'))),flush=True)
if __name__=='__main__':main()
