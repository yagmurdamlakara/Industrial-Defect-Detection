# Endüstriyel Çelik Yüzeylerinde Hata Tespiti ve Sınıflandırılması

## Özet

Bu çalışmada endüstriyel çelik yüzeylerinde görülen altı kusur sınıfının görüntülerden otomatik sınıflandırılması incelenmiştir. NEU Surface Defect Database (NEU-CLS) veri seti üzerinde klasik görüntü işleme tabanlı HOG + SVM yaklaşımı ile evrişimsel sinir ağı (CNN) karşılaştırılmıştır. Ayrıca kontrast iyileştirme amacıyla CLAHE ön işlemesinin etkisi araştırılmıştır. Veri seti sınıf dengeli biçimde eğitim, doğrulama ve test kümelerine ayrılmıştır. CNN modelleri beş farklı rastgele seed ile tekrar eğitilerek sonuçların başlangıç koşullarına duyarlılığı değerlendirilmiştir. Beş seed ortalamasında orijinal görüntülerle eğitilen CNN, test Macro-F1 için 0.9705 ± 0.0190 değerine ulaşmış ve CLAHE tabanlı CNN ortalamasını (0.9563 ± 0.0134) aşmıştır. Sonuçlar, bu veri seti ve deney düzeni kapsamında CNN yaklaşımının HOG + SVM yönteminden daha başarılı olduğunu göstermektedir.

**Anahtar kelimeler:** Çelik yüzey kusurları, görüntü işleme, NEU-CLS, HOG, SVM, CNN, CLAHE.

## 1. Giriş

Çelik üretim süreçlerinde yüzey kusurlarının doğru ve hızlı biçimde belirlenmesi kalite kontrol açısından önemlidir. Görüntü işleme yöntemleri, yüzey görüntülerinden kusur örüntülerini çıkararak sınıflandırma yapılmasını sağlar. Bu projede iki farklı yaklaşım karşılaştırılmıştır: el ile tasarlanan HOG öznitelikleri ve SVM sınıflandırıcısı ile uçtan uca özellik öğrenebilen CNN.

Çalışmanın amacı, aynı veri bölmesi üzerinde klasik ve derin öğrenme tabanlı yöntemleri karşılaştırmak ve CLAHE kontrast iyileştirmenin performansa etkisini incelemektir.

## 2. Veri Seti ve Deney Düzeni

### 2.1. NEU-CLS veri seti

Kullanılan NEU-CLS veri seti 1.800 gri seviye görüntüden oluşmaktadır. Görüntüler 200×200 piksel boyutundadır. Altı sınıfın her birinde 300 görüntü bulunmaktadır:

| Kısaltma | Kusur sınıfı | Görüntü sayısı |
|---|---|---:|
| Cr | Crazing | 300 |
| In | Inclusion | 300 |
| Pa | Patches | 300 |
| PS | Pitted Surface | 300 |
| RS | Rolled-in Scale | 300 |
| Sc | Scratches | 300 |
| **Toplam** | | **1.800** |

### 2.2. Veri bölme

Sınıf dağılımı korunarak stratified split uygulanmıştır. Her sınıftan 210 görüntü eğitim, 45 görüntü doğrulama ve 45 görüntü test kümesine ayrılmıştır.

| Bölme | Görüntü sayısı | Oran |
|---|---:|---:|
| Eğitim | 1.260 | %70 |
| Doğrulama | 270 | %15 |
| Test | 270 | %15 |
| **Toplam** | **1.800** | **%100** |

Bölmeler arasında aynı dosyanın bulunmadığı kontrol edilmiştir. Ek kontrolde SHA-256 ile tam eşleşme ve aynı sınıf içindeki eğitim-test çiftlerinde pHash uzaklığı ≤6 olan yakın kopya adayı aranmıştır. Her iki kontrolde de eşleşme bulunmamıştır. Bu sonuç yalnızca kullanılan kontrollerin eşleşme bulmadığını gösterir; tüm olası veri sızıntısı biçimlerini kesin olarak dışlamaz.

## 3. Kullanılan Yöntemler

### 3.1. HOG + SVM

Klasik yöntemde her görüntüden Histogram of Oriented Gradients (HOG) öznitelikleri çıkarılmıştır. HOG parametreleri 9 yönelim, 8×8 piksel hücre, 2×2 hücre blokları ve L2-Hys normalizasyonudur. Elde edilen öznitelikler RBF çekirdekli Support Vector Machine sınıflandırıcısına verilmiştir. SVM parametreleri C=10 ve gamma=scale olarak belirlenmiştir.

### 3.2. CNN

Derin öğrenme yaklaşımında tek kanallı 200×200 görüntüleri alan kompakt bir CNN kullanılmıştır. Ağda sırasıyla 16, 32, 64 ve 96 kanal içeren evrişim blokları yer almaktadır. Bloklarda Batch Normalization, ReLU ve Max Pooling kullanılmış; son özellik haritaları Adaptive Average Pooling ile özetlenmiştir. Sınıflandırıcı katmanlarında Dropout uygulanmıştır.

Eğitim ayarları:
- Optimizasyon: Adam
- Öğrenme oranı: 0.001
- Weight decay: 0.0001
- Batch size: 32
- En fazla epoch: 30
- Early stopping patience: 6
- En iyi checkpoint ölçütü: doğrulama Macro-F1

### 3.3. CLAHE ön işlemesi

Contrast Limited Adaptive Histogram Equalization (CLAHE), yerel kontrastı iyileştirmek amacıyla kullanılmıştır. Parametreler clipLimit=2.0 ve tileGridSize=(8,8) şeklindedir. Orijinal ve CLAHE uygulanmış görüntüler ayrı deneyler olarak değerlendirilmiştir.

## 4. Deneysel Sonuçlar

### 4.1. Klasik yöntem sonuçları

| Model | Test Accuracy | Test Precision (Macro) | Test Recall (Macro) | Test Macro-F1 |
|---|---:|---:|---:|---:|
| HOG + SVM, orijinal | 0.8074 | 0.8042 | 0.8074 | 0.8006 |
| HOG + SVM, CLAHE | 0.8000 | 0.8029 | 0.8000 | 0.7963 |

CLAHE uygulanması HOG + SVM yaklaşımında test başarımını artırmamıştır. CLAHE varyantı için test Accuracy 0.8000, Macro Precision 0.8029, Macro Recall 0.8000 ve Macro-F1 0.7963 olarak ölçülmüştür (`results/classical/metrics.csv`).

### 4.2. CNN seed=42 sonuçları

| Model | En iyi epoch | Validation Macro-F1 | Test Accuracy | Test Macro-F1 |
|---|---:|---:|---:|---:|
| CNN, orijinal | 22 | 0.9666 | 0.9630 | 0.9629 |
| CNN, CLAHE | 16 | 0.9852 | 0.9704 | 0.9704 |

Bu tablo tek bir seed (42) ile yapılan deneyleri göstermektedir. Bu çalıştırmada CLAHE varyantı daha yüksek test sonucu üretmiştir; ancak tek bir başlangıç koşulu genellenebilir bir üstünlük iddiası için yeterli değildir.

### 4.3. CNN beş seed değerlendirmesi

Orijinal ve CLAHE CNN deneyleri 11, 22, 33, 44 ve 55 seed değerleriyle tekrarlanmıştır. Aşağıdaki değerler beş çalıştırmanın ortalaması ve örnek standart sapmasıdır.

| CNN varyantı | Test Accuracy | Test Precision (Macro) | Test Recall (Macro) | Test Macro-F1 |
|---|---:|---:|---:|---:|
| Orijinal | 0.9704 ± 0.0191 | 0.9725 ± 0.0171 | 0.9704 ± 0.0191 | **0.9705 ± 0.0190** |
| CLAHE | 0.9563 ± 0.0132 | 0.9584 ± 0.0135 | 0.9563 ± 0.0132 | 0.9563 ± 0.0134 |

Beş seed ortalaması, orijinal CNN varyantının daha yüksek test Macro-F1 verdiğini göstermektedir. CLAHE varyantının seed=42 çalıştırmasında daha iyi sonuç vermesine rağmen beş seed ortalamasında aynı üstünlük görülmemiştir. Bu nedenle nihai model tercihi orijinal görüntülerle eğitilmiş CNN'dir.

Standart sapma, sabit veri bölmesi üzerindeki rastgele başlangıç farklılıklarından kaynaklanan değişkenliği gösterir. Farklı train/validation/test bölmelerinden kaynaklanan belirsizliği ölçmez. Ayrıca HOG + SVM sonuçları tek çalıştırma olduğundan, klasik model için çoklu-seed değişkenliği raporlanmamıştır.

### 4.4. Sınıf bazlı değerlendirme

Aşağıdaki F1 değerleri ayrıntılı değerlendirme betiğinin kullandığı seed=42 CNN checkpoint'leri ve tek çalıştırmalı SVM modellerinden elde edilmiştir.

| Sınıf | HOG-SVM orijinal | HOG-SVM CLAHE | CNN orijinal | CNN CLAHE |
|---|---:|---:|---:|---:|
| Cr | 0.8350 | 0.8037 | 1.0000 | 0.9890 |
| In | 0.8632 | 0.8764 | 0.9070 | 0.9318 |
| Pa | 0.7143 | 0.7059 | 1.0000 | 0.9778 |
| PS | 0.5823 | 0.6265 | 0.9278 | 0.9462 |
| RS | 1.0000 | 0.9890 | 0.9890 | 1.0000 |
| Sc | 0.8090 | 0.7765 | 0.9535 | 0.9773 |

CNN modelleri özellikle Pa ve PS sınıflarında HOG + SVM modellerinden daha yüksek F1 değerleri elde etmiştir. HOG + SVM için PS sınıfı en belirgin zorlayıcı sınıflardan biridir. Sınıf bazlı tablo seed=42 CNN sonuçlarını gösterdiği için çoklu-seed ortalamasıyla karıştırılmamalıdır.

## 5. Donanım ve Yazılım Ortamı

Deneyler Windows ortamında, Python 3.13.13 ve PyTorch 2.15.0+cpu ile CPU üzerinde gerçekleştirilmiştir. CUDA kullanılmamıştır. Sistem grafik birimi Intel Iris Xe olarak raporlanmıştır. Dolayısıyla sonuçlar GPU hızlandırması olmadan elde edilmiştir.

## 6. Tartışma

Deneyler, bu veri seti ve sabit veri bölmesi üzerinde CNN yaklaşımının HOG + SVM yönteminden daha yüksek sınıflandırma başarımı sağladığını göstermektedir. HOG + SVM test Macro-F1 değeri orijinal görüntülerde 0.8006 iken, CNN beş seed ortalaması 0.9705'tir.

CLAHE'nin etkisi yönteme ve rastgele başlangıca bağlı görünmektedir. HOG + SVM'de CLAHE test başarımını sınırlı ölçüde düşürmüştür. CNN'de seed=42 tek çalıştırmasında CLAHE sonucu daha yüksek olsa da beş seed ortalamasında orijinal CNN daha başarılıdır. Bu nedenle CLAHE'nin her model için otomatik olarak faydalı olduğu sonucuna varılamaz.

## 7. Sınırlılıklar

- Deneyler tek bir veri seti ve tek bir sabit veri bölmesi üzerinde gerçekleştirilmiştir.
- Beş seed deneyi yalnızca CNN modelleri için yapılmıştır; HOG + SVM için çoklu-seed değerlendirmesi bulunmamaktadır.
- pHash ve SHA-256 kontrolleri tekrar görüntüleri araştırmak için kullanılmıştır; her türlü veri sızıntısını kesin biçimde dışlamaz.
- Sonuçlar NEU-CLS veri setinin koşullarıyla sınırlıdır; gerçek üretim hattındaki farklı kamera, ışıklandırma, yüzey ve kusur dağılımlarına doğrudan genellenemez.
- CNN sınıf bazlı sonuçları seed=42 checkpoint'lerinden alınmıştır; beş seed sınıf bazlı ortalamaları hesaplanmamıştır.
- SVM parametreleri (C=10, gamma=scale) sabit seçilmiştir; doğrulama kümesi üzerinde ayrıca parametre araması yapılmamıştır.
- CNN eğitiminde veri artırma (döndürme, yansıtma vb.) kullanılmamıştır.

## 8. Sonuç

Bu projede NEU-CLS veri seti üzerinde HOG + SVM ve CNN tabanlı çelik yüzey kusuru sınıflandırma yöntemleri karşılaştırılmıştır. Test sonuçlarında CNN yaklaşımı klasik HOG + SVM yönteminden daha yüksek başarı göstermiştir. Beş farklı seed ile yapılan deneylerde orijinal CNN, 0.9705 ± 0.0190 test Macro-F1 ortalamasına ulaşmıştır. CLAHE ön işlemesi tek seed deneyinde faydalı görünse de çoklu-seed ortalamasında orijinal CNN'in gerisinde kalmıştır. Bu nedenle proje kapsamında nihai yaklaşım olarak orijinal görüntülerle eğitilmiş CNN seçilmiştir.

## 9. Yeniden Üretilebilirlik ve Teslim Dosyaları

Kaynak kod ve çalıştırma yönergeleri README dosyasında açıklanmıştır. Sonuç CSV dosyaları, confusion matrix görselleri ve eğitilmiş modeller yerel `results/` klasöründe tutulur. Veri seti boyutu ve dağıtımı nedeniyle ZIP teslim paketine otomatik olarak dahil edilmez. Paketleme için proje kök dizininde `python scripts/package_project.py` komutu kullanılabilir.

## Kaynaklar

1. K. Song ve Y. Yan, "A noise robust method based on completed local binary patterns for hot-rolled steel strip surface defects," *Applied Surface Science*, 285, 858–864, 2013. https://doi.org/10.1016/j.apsusc.2013.09.002
2. N. Dalal ve B. Triggs, "Histograms of oriented gradients for human detection," *CVPR 2005*, cilt 1, 886–893. https://doi.org/10.1109/CVPR.2005.177
3. K. Zuiderveld, "Contrast limited adaptive histogram equalization," *Graphics Gems IV*, Academic Press, 474–485, 1994. ISBN 0-12-336156-7.
4. C. Cortes ve V. Vapnik, "Support-vector networks," *Machine Learning*, 20, 273–297, 1995. https://doi.org/10.1007/BF00994018
5. NEU surface defect database (NEU-CLS), Northeastern University. https://faculty.neu.edu.cn/songkc/en/zdylm/263265/list/index.htm
