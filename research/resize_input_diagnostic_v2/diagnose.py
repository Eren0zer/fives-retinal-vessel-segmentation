"""Fit-only CPU diagnostic of input resampling; no training or model inference."""
from pathlib import Path
import sys,json,csv,hashlib,time,platform
import numpy as np
import cv2
from scipy.ndimage import distance_transform_edt
from skimage.morphology import skeletonize
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from research.quality_conditioning_v1.prototype_v1.metadata import load_frozen_contract
HERE=Path(__file__).resolve().parent
OUT=ROOT/'artifacts/resize_input_diagnostic_v2_2026-11-29'
METRICS=('thin_green_signed_contrast','thin_green_positive_contrast_fraction',
'thin_green_contrast_texture_ratio','background_green_high_frequency_sd',
'thin_gray_signed_contrast','thin_gray_contrast_texture_ratio')
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def write(p,a):
 with Path(p).open('x',encoding='utf-8',newline='\n') as f:json.dump(a,f,ensure_ascii=False,indent=2,allow_nan=False)
def require(c,t):
 if not c:raise ValueError(t)
def arrays(rgb,gt):
 require(rgb.dtype==np.uint8 and rgb.ndim==3 and rgb.shape[2]==3,'RGB uint8 required')
 h,w=gt.shape
 require(rgb.shape[:2]==gt.shape and h%4==0 and w%4==0,'Integer4x input/mask dimensions required')
 sz=(w//4,h//4)
 n=cv2.resize(rgb,sz,interpolation=cv2.INTER_NEAREST)
 a=cv2.resize(rgb,sz,interpolation=cv2.INTER_AREA)
 g=cv2.resize(gt,sz,interpolation=cv2.INTER_NEAREST)>127
 require(np.array_equal(n,rgb[::4,::4]),'Nearest phase differs')
 require(np.array_equal(g,gt[::4,::4]>127),'GT phase differs')
 mean=rgb.reshape(h//4,4,w//4,4,3).mean(axis=(1,3))
 rounding=float(np.max(np.abs(a.astype(float)-mean)))
 require(rounding<=.500001,'Area differs from4x4 arithmetic mean beyond uint8 rounding')
 return n,a,g,rounding
def features(rgb,thin,near_y,near_x,bg):
 channels={'green':rgb[:,:,1].astype(np.float64)/255.,
           'gray':cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY).astype(np.float64)/255.}
 out={}
 for key,v in channels.items():
  residual=v-cv2.GaussianBlur(v,(0,0),1.,borderType=cv2.BORDER_REFLECT_101)
  texture=float(residual[bg].std())
  delta=v[near_y,near_x]-v[thin]
  out['thin_'+key+'_signed_contrast']=float(delta.mean())
  out['thin_'+key+'_contrast_texture_ratio']=float(delta.mean()/max(texture,1e-8))
  if key=='green':
   out['background_green_high_frequency_sd']=texture
   out['thin_green_positive_contrast_fraction']=float((delta>0).mean())
 return out
def checks():
 rng=np.random.default_rng(1947)
 image=rng.integers(0,256,(64,64,3),dtype=np.uint8);gt=np.zeros((64,64),np.uint8);gt[:,20:28]=255
 n,a,g,e=arrays(image,gt)
 expected=np.floor(image.reshape(16,4,16,4,3).astype(np.float64).mean((1,3))+.5)
 require(np.max(np.abs(a.astype(float)-expected))<=1,'Independent block-mean check')
 require(set(np.unique(g))=={False,True},'GT binary check')
 for value in (0,64,255):
  z=np.full_like(image,value);nn,aa,_,_=arrays(z,gt)
  require(np.array_equal(nn,aa) and np.all(aa==value),'Constant preservation')
 z=np.zeros_like(image);z[::2,::2]=255;z[1::2,1::2]=255
 nn,aa,_,_=arrays(z,gt)
 require(np.all(nn==255) and np.all((aa==127)|(aa==128)),'High-frequency synthetic case')
 # Coordinate and signed-contrast calculation tested independently.
 z=np.full((16,16,3),192,np.uint8);z[:,8,:]=64
 mask=np.zeros((16,16),bool);mask[:,8]=True
 d,ii=distance_transform_edt(mask,return_indices=True);thin=skeletonize(mask,method='zhang')&(d<=1.5)
 yd,xd=ii[:,thin];bg=(distance_transform_edt(~mask)>=2)&(distance_transform_edt(~mask)<=6)
 require(np.all(~mask[yd,xd]),'Nearest coordinates must be GT background')
 f=features(z,thin,yd,xd,bg)
 require(abs(f['thin_green_signed_contrast']-128/255)<1e-12,'Independent contrast formula')
 return dict(status='PASS',checks=['independent4x4 mean','nearest exact phase','constant preservation','checkerboard attenuation','GT remains binary','nearest GT-background labels','independent signed contrast'],no_optimizer=True,no_model_forward=True)
def protected():
 reg=read(ROOT/'artifacts/branch_interval_test_v1_2026-11-28/REGISTRY.json')
 paths=[HERE/'PLAN.json',HERE/'diagnose.py',ROOT/'benchmark/datasets/fives.py',ROOT/'benchmark/utils/losses.py',
 ROOT/'benchmark/utils/metrics.py',ROOT/'benchmark/trainer.py',
 ROOT/'research/quality_conditioning_v1/architecture_validation_v1/model.py',
 ROOT/'research/quality_conditioning_v1/prototype_v1/model.py',
 ROOT/'research/quality_conditioning_v1/prototype_v1/metadata.py',
 ROOT/'data/quality.csv']
 paths.extend((ROOT/'data/splits/A_raw_seed23_split55'/n) for n in ('split.json','train.csv','val.csv'))
 for r in reg:
  if r['arm']=='baseline':
   run=Path(r['run']);paths.extend(run/n for n in ('config.yaml','run_identity.json','training_summary.json','val_metrics.csv','optimizer_steps.csv'))
   base=Path(r['checkpoint']).parent
   paths.extend(base/n for n in ('checkpoint-best.pth','checkpoint-epoch70.pth','resume.json'))
 return {str(p):sha(p) for p in paths}
def bootstrap(values):
 values=np.asarray(values,float);require(len(values)>1 and np.isfinite(values).all(),'Invalid paired metric')
 rng=np.random.default_rng(0)
 means=values[rng.integers(0,len(values),size=(2000,len(values)))].mean(1)
 return dict(n=len(values),mean=float(values.mean()),ci95_low=float(np.quantile(means,.025)),
             ci95_high=float(np.quantile(means,.975)),unit='area minus nearest; image is descriptive resampling unit')
def summarize(rows):
 out={}
 for cohort in ('all','good','bad'):
  selected=[r for r in rows if cohort=='all' or r['group']==cohort]
  out[cohort]={'n':len(selected),'metrics':{}}
  for k in METRICS:
   valid=[r for r in selected if r['nearest_'+k] is not None and r['area_'+k] is not None]
   n=[r['nearest_'+k] for r in valid];a=[r['area_'+k] for r in valid]
   out[cohort]['metrics'][k]=dict(nearest_mean=float(np.mean(n)),area_mean=float(np.mean(a)),
    paired=bootstrap(np.array(a)-np.array(n)))
  for k in ('thin_GT_area_coverage','thin_GT_area_coverage_below_half_fraction','thin_green_phase_sd','background_green_phase_sd','image_mean_absolute_change'):
   out[cohort][k]=float(np.mean([r[k] for r in selected if r[k] is not None]))
 return out
def report(result,plan):
 groups=result['cohorts']
 lines=['# FIVES girdi küçültme tanısı ve karşılaştırma protokolü','',
 'Tarih: 2026-11-29. Yalnız metin/Markdown. Yeni eğitim, optimizer adımı veya model çıkarımı yapılmadı.','',
 '## Kapsam','',
 '- Yalnız sabit fit480 görüntü ve maskeleri okundu; validation120, FIVES test ve HRF görüntü/maskeleri açılmadı.',
 '- Nearest ve area RGB çıktıları RAM içinde üretildi; hiçbir görüntü, maske, eski kaynak/config/checkpoint değiştirilmedi.',
 '- Bu dosyadaki kontrast ve doku oranları Dice veya model başarısı değildir. Sonuçlar özgünlük, klinik fayda ya da performans artışı kanıtlamaz.','',
 '## Önceden sabitlenen ölçümler','',
 '- Ana tanı: nearest512 GT iskeletinde yarıçapı ≤1.5 piksel olan noktalar; aynı noktalar her iki görüntüde kullanıldı.',
 '- Her noktada kanonik GT içindeki en yakın arka plan pikseli SciPy EDT ile seçildi. Kontrast=(arka plan yeşil değeri−damar yeşil değeri)/255; pozitif değer daha koyu damarı ifade eder.',
 '- Arka plan doku göstergesi: GT dışındaki 2–6 piksel halkada I−Gaussian(I,σ=1) standart sapması. Kontrast/doku oranı fiziksel veya doğrulanmış bir SNR/CNR değildir; retinal doku ve kenarları da içerir.',
 '- Gri kanal aynı tanının ikincil sağlamlık kontrolüdür. Kanal seçimi sonuçlara göre yapılmadı.',
 '- GT alan kapsaması, 4×4 kaynak bloklarındaki damar oranıdır; yalnız tanı için hesaplandı ve yeni eğitim etiketi olarak kullanılmadı.',
 '- 16 örnekleme fazındaki yeşil kanal standart sapması, aynı kaynak bloğunda tek piksel seçiminin duyarlılığını ölçer.','',
 '## Sonuçlar','',
 '| Grup | Toplam n / kontrast tanımlı n | Nearest yeşil kontrast | Area yeşil kontrast | Fark ve betimsel %95 GA | Nearest doku SD | Area doku SD |',
 '|---|---:|---:|---:|---|---:|---:|']
 for name,label in [('all','Tüm fit'),('good','İyi kalite'),('bad','Düşük kalite')]:
  c=groups[name];m=c['metrics']['thin_green_signed_contrast'];d=m['paired'];t=c['metrics']['background_green_high_frequency_sd']
  lines.append(f"| {label} | {c['n']}/{d['n']} | {m['nearest_mean']:.6f} | {m['area_mean']:.6f} | {d['mean']:+.6f} [{d['ci95_low']:+.6f}, {d['ci95_high']:+.6f}] | {t['nearest_mean']:.6f} | {t['area_mean']:.6f} |")
 c=groups['all']
 lines.extend(['', 'Boş/ince damar noktası olmayan kayıtlar: '+json.dumps(result['undefined_diagnostic'],ensure_ascii=False)+'. Tüm480 kayıt CSV içinde korundu. Tanımsız kontrast sıfıra çevrilmedi; ilgili ortalama yalnız tanımlı görüntülerde hesaplandı. Bu bir eğitim/değerlendirme dışlama kararı değildir.'])
 lines.extend(['',
 f"Nearest GT ince damar noktalarının kaynak4×4 bloklarında ortalama damar kapsaması: %{100*c['thin_GT_area_coverage']:.2f}. Kapsaması %50'nin altında kalan noktaların görüntü başına ortalama oranı: %{100*c['thin_GT_area_coverage_below_half_fraction']:.2f}.",
 '',
 '## Yorum sınırı','',
 'Area görüntüyü blok ortalamasıyla yumuşatır; nearest maskenin temsil ettiği kaynak nokta blok köşesidir, area yoğunluğu ise tüm bloğun ortalamasıdır. Etkin örnekleme merkezi farkı kaynak görüntüde1.5 piksel/yön, düşük çözünürlükte0.375 piksel/yöndür. Bu durum özellikle ince damarda alan karışımı yaratabilir. Area kullanılan bir girdi deneyi, maske değişmediği için etiket uyumunu da bu biçimde sınar.',
 'Nearest kaynak görüntüde16 pikselden birini seçer. Ancak bundan otomatik olarak area Dice artışı veya nearest kod hatası sonucu çıkmaz. GT de küçüldüğünden değerlendirilen görev yerel2048 ayrıntısını tam temsil etmez.',
 'Görüntü başına2000 eşlenmiş bootstrap aralığı betimseldir; hasta bağımsızlığı gösterilmedi, çoklu ölçüm düzeltmesi yoktur. Kalite grupları hastalık dağılımından ayrıştırılmış nedensel kalite etkisi değildir.','',
 '## Hazırlanan deney: tek değişken','',
 '- Kontrol: arşivlenmiş sade U-Net++/ResNet34 A2 nearest. Yeni kol: aynı modelde yalnız RGB küçültmesi INTER_AREA.',
 '- GT nearest512, rawRGB /255, flip/rot90, split55 fit480/val120, batch4, workers2, AMP, Adam1e-4 wd1e-5, CosineTmax70,70epoch,8400 girişim aynı.',
 '- İlk seed23 önceden seçildi. Başlangıç model/RNG, örnekleme sırası ve tüm70epoch geometri kayıtları arşiv kontrolüyle eşleşmeden karşılaştırma kabul edilmez.',
 '- Checkpoint seçimi ilk karşılaştırmada arşivdeki legacy rounded batch-pooled validation F1, strict greater kuralıyla aynı kalır. Makro Dice seçimine geçiş ayrı faktördür; bu deneyle karıştırılmaz.',
 '- Ana karşılaştırma120validation görüntüsünde görüntü başına Dice farkıdır. Düşük kalite28, iyi kalite92 Dice ve düşük kalite precision/recall yan etkileri birlikte raporlanır. Eşik0.5, TTA yok.',
 '- Önceden belirlenen pragmatik uzatma eşiği: seed23 overall Dice farkı en az+0.001 (+0.10 yüzde puan), bad Dice farkı≥0, good Dice farkı≥−0.001 ve bad precision farkı≥−0.002. Bunlar klinik veya istatistiksel anlamlılık sınırları değildir.',
 '- Eşikler geçilirse seed42 ve7 için aynı plan değerlendirilebilir; tek seed sonuçla üstünlük veya özgünlük iddia edilmez. Başarısız sonuçlar da saklanır; eşikler çıktı görüldükten sonra değiştirilmez.',
 '- Validation ile karar verilir; bu hazırlık FIVES resmî test, HRF, eşik arama veya başka model/loss taraması yetkisi vermez.',
 '- Teknik kabul: bütünlüğü korunan baseline, yalnız izin verilen resize farkı, aynı başlangıç/RNG, tüm örneklerde aynı GT, augmentasyon eşliği, finite loss/gradyan, doğru optimizer/CSV/commit ve best/final alias hash kontrolleri.',
 '- Uzun eğitim öncesinde kullanıcıya kapsam/süre bildirilmeli. Bu tanı veya protokol eğitim başlatmaz.',
 '',
 '## Süre ve maliyet','',
 f"Geçmiş üç sade U-Net++ koşusu {plan['historical_baseline_seconds']} saniye sürdü; medyan yaklaşık{np.median(plan['historical_baseline_seconds'])/60:.1f} dakika. İlk70epoch için kaynaklar normalken yaklaşık1.3–2saat ve validation/ön kontroller için ek süre ayrılmalı. Bu bir garanti değildir.",
 '',
 '## Karar','',
 'Mevcut bulgu yalnız giriş küçültme davranışını açıklar. Eğitimle Dice kazanımı henüz ölçülmedi. Yeni eğitim başlatılmadı; teknik adaptör/ön kontroller ve uzun çalışma bildirimi sonraki aşamadır.',
 '',
 '## Kayıtlar','',
 '- PLAN.json: ilk ölçümler/eşikler v1 çalışmasından önce yazıldı. V2 yalnız beklenmeyen boş GT için eksik-değer politikasını açıkça değiştirir; ilk durma kaydı korunur.',
 '- per_image.csv:480 eşlenmiş görüntü tanısı; INPUTS.json: kaynak veri ve korunan kayıt hashleri.',
 '- RESULTS.json: tüm sonuçlar ve betimsel aralıklar; VERIFICATION.json: çıktı hesabı ve bütünlük kontrolü.',
 '- Yeniden üretim: .venv\\Scripts\\python.exe -B research\\resize_input_diagnostic_v2\\diagnose.py (yeni/boş çıktı dizini gerekir; mevcut sonuçların üstüne yazmaz).'])
 return '\n'.join(lines)+'\n'
def main():
 started=time.monotonic();cv2.setNumThreads(2)
 require(not OUT.exists(),'Output already exists; no overwrite')
 contract=load_frozen_contract(ROOT);plan=read(HERE/'PLAN.json')
 require(len(contract.fit_names)==480 and len(contract.val_names)==120,'Frozen counts differ')
 unit=checks();OUT.mkdir();write(OUT/'PLAN.json',plan);write(OUT/'CPU_CHECKS.json',unit)
 bound=protected();rows=[];receipts=[]
 print('CPU_CHECKS_PASS; fit480-only diagnostic started',flush=True)
 for index,name in enumerate(contract.fit_names,1):
  pi=ROOT/'data/FIVES/train/Original'/name;pg=ROOT/'data/FIVES/train/Ground truth'/name
  ib=pi.read_bytes();gb=pg.read_bytes();ih=hashlib.sha256(ib).hexdigest();gh=hashlib.sha256(gb).hexdigest()
  raw=cv2.imdecode(np.frombuffer(ib,np.uint8),cv2.IMREAD_COLOR);gt=cv2.imdecode(np.frombuffer(gb,np.uint8),cv2.IMREAD_GRAYSCALE)
  require(raw is not None and gt is not None and gt.shape==(2048,2048),'Unreadable/non2048 input')
  require(set(np.unique(gt)).issubset({0,255}),'Nonbinary GT')
  rgb=cv2.cvtColor(raw,cv2.COLOR_BGR2RGB);n,a,g,rounding=arrays(rgb,gt)
  radius,ii=distance_transform_edt(g,return_indices=True)
  thin=skeletonize(g,method='zhang')&(radius<=1.5)
  defined=bool(thin.any())
  yy,xx=ii[:,thin];require(np.all(~g[yy,xx]),'Paired background label mismatch')
  db=distance_transform_edt(~g);bg=((db>=2)&(db<=6)) if g.any() else np.zeros_like(g)
  require(not defined or bg.sum()>0,'Missing background ring')
  nf=features(n,thin,yy,xx,bg) if defined else {k:None for k in METRICS}
  af=features(a,thin,yy,xx,bg) if defined else {k:None for k in METRICS}
  coverage=(gt.reshape(512,4,512,4)>127).mean(axis=(1,3))
  phase=rgb[:,:,1].reshape(512,4,512,4).std(axis=(1,3))/255.
  r=dict(file=name,disease=Path(name).stem.split('_')[-1],group='bad' if any(contract.defects[name]) else 'good',
   diagnostic_status='DEFINED' if defined else ('EMPTY_GT' if not g.any() else 'NO_THIN_GT_POINTS'),
   native_GT_foreground=int((gt>127).sum()),GT_foreground512=int(g.sum()),thin_points=int(thin.sum()),background_points=int(bg.sum()),
   thin_GT_area_coverage=float(coverage[thin].mean()) if defined else None,
   thin_GT_area_coverage_below_half_fraction=float((coverage[thin]<.5).mean()) if defined else None,
   thin_green_phase_sd=float(phase[thin].mean()) if defined else None,background_green_phase_sd=float(phase[bg].mean()) if bg.any() else None,
   image_mean_absolute_change=float(np.abs(a.astype(float)-n.astype(float)).mean()/255),
   area_max_uint8_rounding_error=rounding,
   **{'nearest_'+k:v for k,v in nf.items()},**{'area_'+k:v for k,v in af.items()})
  require(all(np.isfinite(v) for v in r.values() if isinstance(v,(int,float))),'Nonfinite diagnostic')
  require(sha(pi)==ih and sha(pg)==gh,'Source data changed during diagnostic')
  receipts.append(dict(file=name,image_path=str(pi.resolve()),mask_path=str(pg.resolve()),image_sha256=ih,mask_sha256=gh))
  rows.append(r)
  if index%80==0:print(f'FIT_READONLY {index}/480 elapsed_seconds={time.monotonic()-started:.1f}',flush=True)
 require({r['file'] for r in rows}==set(contract.fit_names) and not(set(contract.val_names)&{r['file'] for r in rows}),'Pixel scope violation')
 summary=summarize(rows)
 results=dict(status='COMPLETE',fit_images=len(rows),training_started=False,optimizer_steps=0,model_forward_passes=0,
 validation_pixel_reads=0,official_test_pixel_reads=0,HRF_pixel_reads=0,
 cohorts=summary,undefined_diagnostic=[{k:r[k] for k in ('file','group','diagnostic_status','native_GT_foreground','GT_foreground512')} for r in rows if r['diagnostic_status']!='DEFINED'],elapsed_seconds=time.monotonic()-started,
 environment=dict(python=platform.python_version(),numpy=np.__version__,opencv=cv2.__version__),
 conclusions_scope='Resampling diagnostic only; neither Dice gain nor global novelty is established')
 with (OUT/'per_image.csv').open('x',encoding='utf-8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 write(OUT/'INPUTS.json',dict(plan_sha256=sha(HERE/'PLAN.json'),diagnostic_source_sha256=sha(HERE/'diagnose.py'),data=receipts,protected_before=bound))
 write(OUT/'RESULTS.json',results)
 with (OUT/'RAPOR.md').open('x',encoding='utf-8',newline='\n') as f:f.write(report(results,plan))
 # Independent serialization/arithmetic audit, not another diagnostic pass.
 disk=list(csv.DictReader((OUT/'per_image.csv').open(encoding='utf-8')))
 errors=[]
 for c in ('all','good','bad'):
  selected=[r for r in disk if c=='all' or r['group']==c]
  for k in METRICS:
   valid=[r for r in selected if r['area_'+k]!='' and r['nearest_'+k]!='']
   delta=sum(float(r['area_'+k])-float(r['nearest_'+k]) for r in valid)/len(valid)
   if abs(delta-summary[c]['metrics'][k]['paired']['mean'])>1e-12:errors.append((c,k))
 require(not errors,'Independent serialized paired means differ')
 require(all(sha(p)==h for p,h in bound.items()),'Protected baseline/code/config changed')
 outputs={p.name:sha(p) for p in OUT.iterdir() if p.is_file()}
 write(OUT/'VERIFICATION.json',dict(status='PASS',fit_only_membership=True,independent_csv_mean_checks=18,source_data_hashes_rechecked=960,
 protected_files_unchanged=len(bound),CPU_checks='PASS',output_sha256=outputs,
 training_started=False,model_forward_passes=0,optimizer_steps=0,validation_pixels_read=False,test_pixels_read=False,HRF_pixels_read=False))
 print(json.dumps(dict(status='COMPLETE',out=str(OUT),elapsed_seconds=time.monotonic()-started,cohorts=summary)),flush=True)
if __name__=='__main__':main()
