"""Readable interpretation of every primary contrast, bound to verified results."""
from pathlib import Path
import json,hashlib
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'artifacts/branch_interval_test_v1_2026-11-28'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
v=read(OUT/'VERIFICATION.json');audit=read(OUT/'INDEPENDENT_VERIFICATION.json')
assert v['status']==audit['status']=='PASS'
s={k:read(OUT/k/'RESULTS.json') for k in ('FIVES198','FIVES200','HRF')}
def d(ds,a,g,k):return next(x['mean'] for x in s[ds]['descriptive'] if x['arm']==a and x['group']==g and x['metric']==k)
def e(ds,c,g,k):return next(x for x in s[ds]['effects'] if x['contrast']==c and x['group']==g and x['metric']==k)
def fmt(x,scale=100):return f"{scale*x['estimate']:+.4f} [{scale*x['ci_low']:+.4f}, {scale*x['ci_high']:+.4f}]"
def interpretation(x):
 if x['ci_low']>0:return 'Koşullu görüntü güven aralığı pozitiftir; bu örneklemde artış yönünde bir bulgudur. Hasta düzeyinde veya tamamen bağımsız doğrulayıcı üstünlük kanıtı değildir.'
 if x['ci_high']<0:return 'Koşullu görüntü güven aralığı negatiftir; bu örneklemde azalma yönünde bir bulgudur. Daha iyi sonuç diye sunulmamalıdır.'
 return 'Koşullu görüntü güven aralığı sıfırı kapsıyor; üstünlük veya eşdeğerlik sonucu çıkarılamaz.'
interval=e('FIVES198','branch_interval-branch_point','bad','dice')
hrf=e('HRF','branch_interval-branch_point','all','dice')
lines=['# FIVES/HRF son test sonuçları ve değerlendirme','',
'Tarih: 28 Kasım 2026. Bu değerlendirme kullanıcının “tmm başlat sonlra sonuçları yorumla” onayıyla çalıştırıldı.','',
'## Kısa değerlendirme','',
'Yeni dört kayıp kolu (clCE, SCNP joint, dal dengeli nokta, dal dengeli aralık) ile mevcut düz U-Net++ kontrolü, aynı üç seed ve önceden seçilmiş best validation checkpoint’leriyle karşılaştırıldı. Sonuçlara göre checkpoint, eşik veya yöntem katsayısı değiştirilmedi.','',
'**Bu sabit protokolde düz U-Net++ kontrolü, beş yöntem arasında FIVES198 genel/düşük kalite Dice ve HRF FOV Dice ortalamalarında en yüksek kaldı. Yeni aralık yönteminde validation’da görülen küçük düşük kalite Dice artışı testte korunmadı. Yeni aralık kaybının hedeflenen Dice kazanımını sağladığı iddiası bu sonuçlarla desteklenmiyor.**','',
'**Aralığın noktaya ek katkısı için kritik sonuçlar:**','',
'- FIVES198 düşük kalite Dice farkı: '+fmt(interval)+' yüzde puan. '+interpretation(interval),
'- HRF görüş alanı Dice farkı: '+fmt(hrf)+' yüzde puan. '+interpretation(hrf),
'', 'Bu iki karşılaştırma ayrı sorulara cevap verir. HRF’te kalite etiketi bulunmadığından, oradaki kazanım FIVES’in düşük kaliteli doğal görüntülerinde kazanım iddiasının yerine geçmez.','',
'## Dice sonuçları','',
'Tablo görüntü başına Dice’ın üç seed ortalamasıdır. Yüzde accuracy veya eğitimde checkpoint seçen batch-pooled legacy F1 değildir.','',
'| Yöntem | FIVES198 genel (%) | FIVES198 düşük kalite (%) | FIVES198 yüksek kalite (%) | FIVES200 genel (%) | HRF FOV (%) | HRF tüm kare (%) |',
'|---|---:|---:|---:|---:|---:|---:|']
for arm in s['FIVES198']['arms']:
 vals=[d('FIVES198',arm,'all','dice'),d('FIVES198',arm,'bad','dice'),d('FIVES198',arm,'good','dice'),d('FIVES200',arm,'all','dice'),d('HRF',arm,'all','dice'),d('HRF',arm,'all','full_frame_dice')]
 lines.append('| '+arm+' | '+' | '.join(f'{100*x:.4f}' for x in vals)+' |')
lines+=['','## Kontrole göre sonuçlar ve temel ablasyon','',
'Farklar yüzde puan; %95 noktasal koşullu görüntü güven aralıkları köşeli parantezdedir.','',
'| Karşılaştırma | FIVES198 düşük kalite Dice | FIVES198 genel Dice | FIVES198 yüksek kalite Dice | HRF FOV Dice |','|---|---:|---:|---:|---:|']
for c in ('clce-baseline','scnp_joint-baseline','branch_point-baseline','branch_interval-baseline','branch_interval-branch_point','branch_interval-clce','branch_interval-scnp_joint'):
 lines.append('| '+c+' | '+' | '.join(fmt(e(ds,c,g,'dice')) for ds,g in [('FIVES198','bad'),('FIVES198','all'),('FIVES198','good'),('HRF','all')])+' |')
lines+=['','## Aralık yönteminin kontrole göre yorumu','',
'FIVES düşük kalite Dice: '+fmt(e('FIVES198','branch_interval-baseline','bad','dice'))+' yüzde puan. '+interpretation(e('FIVES198','branch_interval-baseline','bad','dice')),'',
'HRF FOV Dice: '+fmt(e('HRF','branch_interval-baseline','all','dice'))+' yüzde puan. '+interpretation(e('HRF','branch_interval-baseline','all','dice')),'',
'## Hata bileşimi: kazançlar ve bedeller','',
'Bütün ikincil ölçüler aynı test maskelerinden hesaplandı. GT iskeleti yalnız değerlendirme için kullanıldı; model GT, kalite etiketi veya FOV maskesini girdi olarak almadı.','']
for ds,g,title in [('FIVES198','bad','FIVES düşük kalite'),('HRF','all','HRF FOV')]:
 lines+=['### '+title,'','| Ölçü | Kontrol | Nokta | Aralık | Aralık−kontrol [%95 aralık] | Aralık−nokta [%95 aralık] |','|---|---:|---:|---:|---:|---:|']
 for k,label,scale in [('precision','Precision (%)',100),('recall','Recall (%)',100),('cldice','clDice (%)',100),('skeleton_recall','İskelet duyarlılığı (%)',100),('long_missed_fraction_ge8','Uzun kaçırılmış iskelet oranı (%)',100),('fp_component_merge_proxy','FP komşuluk vekili / görüntü',1)]:
  lines.append('| '+label+' | '+' | '.join(f'{scale*d(ds,a,g,k):.4f}' for a in ('baseline','branch_point','branch_interval'))+' | '+fmt(e(ds,'branch_interval-baseline',g,k),scale)+' | '+fmt(e(ds,'branch_interval-branch_point',g,k),scale)+' |')
 lines.append('')
lines+=['Daha yüksek Dice/clDice/precision/recall tercih edilir; uzun kaçırılmış oran ve FP komşuluk vekilinde daha düşük değer daha az hata yönündedir. Bir ölçüdeki kazanım diğerindeki kaybı gizlemek için kullanılmamalıdır.','',
'Uzun kaçırılmış oran, kavşak dışı GT iskeletinde ≥8 ardışık kaçırılmış noktanın tüm kavşak dışı noktalara oranıdır. Fiziksel uzunluk değildir; 512 ızgarası ve kavşak çıkarma işlemine bağlıdır. 3/16 nokta duyarlılık sonuçları da kayıtlıdır.','',
'FP komşuluk vekili iki ayrı GT bileşenine komşu yanlış pozitif bölgeleri sayar. Aynı GT bileşeni içindeki kısa yolları ve bütün anatomik hataları kapsamaz; temas edilen GT piksellerinin tahminde korunmasını zorunlu tutmaz. Anatomik yanlış bağlantı sayısı diye yorumlanmamalıdır.','',
'## Kalite, hastalık ve belirsizlik','',
'- FIVES ana198 grubu: 67 düşük, 131 yüksek kalite. İki dışlama önceki protokolden gelir; yeni sonuçlara bakılarak yapılmadı. Tam200 sonuçları duyarlılık olarak birlikte verildi.',
'- HRF45: h/dr/g başına 15 görüntü, sağlanan FOV içinde ölçüm. Bu veri üzerinde eğitim/uyarlama yapılmadı; doğal FIVES kalite alt grupları HRF’te yok.',
'- Her görüntüde üç seed’in skoru ortalanır. 67 görüntü 201 bağımsız hasta veya örnek sayılmaz. Bu skor ortalaması, olasılık ensemble’ı değildir.',
'- 10.000 eşleştirilmiş görüntü bootstrap tekrarı: FIVES hastalık×kalite, HRF hastalık tabakaları. Noktasal koşullu aralıklar; eşzamanlı çoklu karşılaştırma kapsamı ve hasta kümelenmesi yok.',
'- Sadece üç seed ile gelecekteki eğitim koşularının belirsizliği kapsanmaz. Seed farkları ve SD ayrıca raporlandı.',
'- Sonuçlar bu mimari, 70 epoch bütçesi ve sabit ayarlar içindir: dal katsayısı 0,005, aralık8, rho0,25. Tüm ayarların en iyisi aranmamıştır; olumsuz sonuç her olası ayarın yararsızlığını kanıtlamaz.',
'- clCE/SCNP burada ortak model/veri/bütçeye uyarlanmış kayıp kontrolleridir; özgün makalelerin deney sonuçlarının birebir yeniden üretildiği iddia edilmez.',
'- 512 kare yeniden boyutlama ince damar ayrıntısını kaybettirir ve HRF görüntülerinin en-boy oranını değiştirir. Native çözünürlüklü HRF benchmark başarımı iddiası yoktur.',
'- Seyrek/eksik hastalık×kalite hücreleri işaretlendi; eksik hücre varsa eşit-hastalık tahmini yapılmadı. Kalite–hastalık ilişkisi giderilmiş veya nedensel etki bulunmuş sayılmaz.',
'- FIVES test ve HRF sonuçları projenin önceki aşamalarında görüldü. Bu yeni modellerin karşılaştırması tamamen hiç görülmemiş bağımsız doğrulama veya yeni doğrulayıcı hipotez testi diye sunulamaz.',
'- Yeni p-değeri, eşdeğerlik, klinik noninferiority veya yayın kabul garantisi üretilmedi.',
'', '## Sonraki çalışma kararı','']
if interval['ci_low']<=0<=interval['ci_high']:
 lines+=['FIVES’in hedeflenen düşük kalite grubunda aralıkların noktalara ek Dice yararı desteklenmediği için, bu seriyi “aralık sıralaması kanıtlanmış üstün yeni yöntem” olarak sunmamak gerekir. HRF’teki bulgu varsa ayrı bir aktarım bulgusu olarak raporlanmalı; hedeflenen kalite iddiasının yerine geçirilmemelidir.','']
elif interval['ci_high']<0:
 lines+=['FIVES düşük kalite grubunda aralık yöntemi nokta kontrolünden daha düşük çıktığından, aralığa özgü üstünlük iddiası kullanılmamalıdır. Sonuç olumsuz ablasyon bulgusu olarak korunmalıdır.','']
else:
 lines+=['FIVES düşük kalite grubunda aralıkların noktalara göre olumlu koşullu farkı görülüyor. Etkinin büyüklüğü, precision ve yüksek kalite bedeliyle birlikte raporlanmalı; veri kümelerinin önceden görülmüş olması nedeniyle bağımsız doğrulama veya küresel özgünlük kanıtı sayılmamalıdır.','']
lines+=['Yeni bir eğitim veya otomatik katsayı/modül araması başlatılmadı. Bundan sonraki iş, sabit sonuç tablolarını, literatürle dürüst karşılaştırmayı, hata bileşimi tartışmasını ve sınırlılıkları bildiri taslağına taşımaktır. Algoritmik katkı beklentisi sonuçların desteklediğinden güçlüyse kapsam danışmanla netleştirilmeli; sırf olumlu sonuç elde etmek için yeni denemeler açılmamalıdır.','',
'Önceki 39 eğitim kalite/ön işleme/mimari sorularına, yeni 12 eğitim kayıp müdahalesi ve ablasyon sorusuna cevap verir. Toplam 51 tam eğitim vardır. Eski deneyler sonradan yeni aralık hipotezini doğrulamak için tasarlanmış gibi anlatılmamalıdır.','',
'## Doğrulama ve dosyalar','',
f"- {v['rows']} benzersiz görüntü-model kaydı; 30 olasılık arşivi; 15 best ve 15 final checkpoint alias’ı ve journal hash’leri doğrulandı.",
f"- {v['protected_files_verified']} korunan dosyanın hash’i işlem öncesi/sonrası aynı; eski veri, kod, config, checkpoint ve sonuçlar değiştirilmedi.",
'- Üç baseline’ın hem FIVES hem HRF ikili maskeleri eski kayıtlarla birebir eşleşti. Eski baseline görüntü başına Dice/clDice sonuçları da bağımsız denetimde yeniden doğrulandı.',
f"- {audit['independent_mean_and_contrast_checks']} bağımsız ortalama/karşılaştırma aritmetiği kontrolü; {audit['confusion_and_run_count_rows']} görüntüde sayım/oran kontrolü; yayınlanan çıktı hash’leri kontrol edildi.",
'- Yeni eğitim/optimizer adımı: 0. FIVES test çıkarımı: 3000; HRF çıkarımı: 675. TTA: yok.',
'', '[Ayrıntılı teknik rapor]('+str(OUT/'RAPOR.md').replace('\\','/')+')',
'', '[Görüntü başına sonuçlar]('+str(OUT/'per_image.csv').replace('\\','/')+')',
'', '[Bağımsız denetim]('+str(OUT/'INDEPENDENT_VERIFICATION.json').replace('\\','/')+')','']
p=ROOT/'FIVES_DAL_ARALIGI_TEST_HRF_SONUC_RAPORU_2026-11-28.md'
with p.open('x',encoding='utf-8') as f:f.write('\n'.join(lines))
review=dict(status='PASS',report=str(p),report_sha256=sha(p),verification_sha256=sha(OUT/'VERIFICATION.json'),independent_verification_sha256=sha(OUT/'INDEPENDENT_VERIFICATION.json'),source_sha256=sha(Path(__file__)),
 FIVES198_interval_minus_point=interval,HRF_interval_minus_point=hrf,new_training_runs=0,tta=False)
with (OUT/'REVIEW.json').open('x',encoding='utf-8') as f:json.dump(review,f,ensure_ascii=False,indent=2)
print(json.dumps({'status':'PASS','report':str(p),'FIVES198_interval_minus_point':interval,'HRF_interval_minus_point':hrf},ensure_ascii=False))
