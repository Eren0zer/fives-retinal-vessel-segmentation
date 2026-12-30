# FIVES ile retina damar segmentasyonu

Bu dönem projesinde, düşük kaliteli retina görüntülerinde damar kesiti boyunca hatayı iki yönde biriktiren bir kayıp sınandı. Model ve eğitim bütçesi sabit tutularak aynı kesitleri kullanan piksel hatası ve toplam damar miktarı kontrolleriyle karşılaştırma yapıldı.

## Nihai bildiri

- [Düşük Kaliteli Retina Görüntülerinde Damar Kesiti Kayıplarının Karşılaştırılması (PDF)](bildiri/FIVES_Bildiri.pdf).

## Deney ve bulgu

- U-Net++ ve ResNet34 ile 10 deney kolu, üçer seed ve 70 epoch kullanıldı.
- FIVES'te 480 eğitim, 120 doğrulama ve 198 ana test görüntüsü kullanıldı. Ana testte 67 düşük ve 131 iyi kaliteli görüntü vardı.
- HRF'nin 45 görüntüsü dış değerlendirme için kullanıldı.
- Düşük kaliteli FIVES testinde sade model Dice ortalaması %85,1136, kümülatif kesit kaybının sonucu %85,0886 oldu. İki kesit kontrolüne karşı da Dice üstünlüğü gösterilemedi.

## Kod ve sonuçlar

- [Kesit kayıpları](research/cross_section_preflight_v1_2026_12_02/objective.py) ve [kesit geometrisi](research/cross_section_preflight_v1_2026_12_02/geometry.py).
- [Eğitim kodu](research/cross_section_training_v1/training.py) ve [test kodu](research/cross_section_test_v2/evaluate.py).
- FIVES198 Dice sonuçları ve düşük kalite grubunda kontrol farkları. Farklar yüzde puandır. Aralıklar mevcut eğitim tekrarlarına koşulludur. [Dice sonuçları](results/fives198_dice.csv) · [Kontrol farkları](results/fives198_low_quality_contrasts.csv)
- HRF dış değerlendirmesi 45 görüntüde sağlanan görüş alanı (FOV) maskesi içinde yapıldı. Tablo 10 kol için üç seed üzerinden hesaplanan ortalama Dice, kesinlik, duyarlılık ve ince iskelet duyarlılığını yüzde olarak verir. [HRF45 sonuç tablosu](results/hrf45_fov.csv)

Bu depo proje sırasında yazılan araştırma kodunun incelenebilen bir kopyasıdır. Tarihsel eğitim ve test giriş noktaları, deneyde kullanılan yerel benchmark uyarlamasına, donmuş veri yolu kayıtlarına ve model ağırlıklarına bağlıdır. Bağımlılık listesi [requirements-pilot.txt](requirements-pilot.txt) dosyasındadır.

## Veri kaynakları

- FIVES, Jin ve ark., *Scientific Data* 9, 475 (2022). [Veri kaydı](https://doi.org/10.6084/m9.figshare.19688169.v1) ve [veri tanımlayıcı makale](https://doi.org/10.1038/s41597-022-01564-3).
- High-Resolution Fundus (HRF), Budai ve ark. [FAU veri sayfası ve kullanım bilgisi](https://www5.cs.fau.de/research/data/fundus-images/).

## Ana referans

Fadugba ve arkadaşlarının 2024 tarihli *Benchmarking Retinal Blood Vessel Segmentation Models for Cross-Dataset and Cross-Disease Generalization* çalışması, proje için kullanılan karşılaştırma altyapısının kaynağıdır. [Makale (arXiv)](https://arxiv.org/abs/2406.14994) · [Referans kod deposu](https://github.com/berenslab/Retinal-Vessel-Segmentation-Benchmark)
