# Industrial Defect Detection

Endüstriyel çelik yüzeylerindeki kusurların klasik görüntü işleme ve derin öğrenme yöntemleriyle sınıflandırılması.

## Proje özeti

Bu projede NEU Surface Defect Database (NEU-CLS) kullanılarak altı çelik yüzey kusuru sınıflandırılmıştır. Klasik yaklaşımda HOG özellik çıkarımı ve RBF çekirdekli SVM; derin öğrenme yaklaşımında ise kompakt bir CNN kullanılmıştır. Orijinal gri seviye görüntüler ve CLAHE uygulanmış görüntüler ayrı deneyler olarak karşılaştırılmıştır.

## Veri seti

- 1.800 görüntü; 6 sınıf ve her sınıfta 300 görüntü.
- Görüntü boyutu: 200 × 200 piksel, gri seviye.
- Sınıflar: Crazing (Cr), Inclusion (In), Patches (Pa), Pitted Surface (PS), Rolled-in Scale (RS), Scratches (Sc).
- Sınıf dengeli ayrım: eğitim 1.260, doğrulama 270, test 270.
- Aynı görüntünün birden fazla bölmede bulunmadığı kontrol edilmiştir.
- SHA-256 tam eşleşme ve aynı sınıf içinde pHash yakınlık kontrolünde eşleşme adayı bulunmamıştır. Bu kontrol, olası tekrarları azaltmaya yönelik bir kontroldür; her türlü veri sızıntısının matematiksel kanıtı değildir.

Veri seti kaynağı: NEU surface defect database, Northeastern University — https://faculty.neu.edu.cn/songkc/en/zdylm/263265/list/index.htm (sınıflandırma için NEU-CLS sürümü kullanılmıştır).

Veri seti telif/lisans koşulları nedeniyle Git deposuna eklenmez. Görüntüleri yerel ortamda `dataset/NEU-CLS/` altına, sınıf klasörleriyle yerleştirin:

```
dataset/NEU-CLS/
├── Cr/
├── In/
├── Pa/
├── PS/
├── RS/
└── Sc/
```

## Yöntemler

### Klasik yöntem: HOG + SVM
- HOG: 9 yönelim, 8×8 piksel hücre, 2×2 hücre blokları, L2-Hys normalizasyonu.
- SVM: RBF kernel, C=10, gamma=scale.

### Derin öğrenme: CNN
- Tek kanallı 200×200 giriş.
- Dört evrişim bloğu (16, 32, 64, 96 kanal), Batch Normalization, ReLU ve Max Pooling.
- Adaptive Average Pooling ve tam bağlantılı sınıflandırıcı.
- Adam, öğrenme oranı 0.001, weight decay 0.0001, batch size 32.
- En iyi model doğrulama Macro-F1 değerine göre saklanır; early stopping patience=6, en fazla 30 epoch.

### CLAHE
CLAHE, clipLimit=2.0 ve tileGridSize=(8,8) ayarlarıyla uygulanmıştır. Orijinal görüntüler değiştirilmez; CLAHE deneyleri ayrı yürütülür.

## Kurulum (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

PyTorch kurulumu kullanılan Python ve işletim sistemine uygun olmalıdır. Bu projedeki deneyler CPU üzerinde PyTorch 2.15.0+cpu ile yürütülmüştür.

## Çalıştırma sırası

Proje kök dizininde:

```powershell
python src/check_environment.py
python src/data_inspection.py
python src/create_splits.py
python src/preprocessing.py
python src/classical_model.py
python src/cnn_model.py
python src/detailed_evaluation.py
python src/check_split_similarity.py
python src/cnn_multi_seed.py
```

Notlar:
- `cnn_model.py` seed=42 ile orijinal ve CLAHE CNN deneylerini yürütür.
- `cnn_multi_seed.py` iki CNN varyantını 11, 22, 33, 44 ve 55 seed'leriyle tekrar çalıştırır (toplam 10 eğitim).
- Çoklu-seed deneyi CPU üzerinde uzun sürebilir. Daha önce tamamlandıysa tekrar çalıştırmak zorunlu değildir.
- `detailed_evaluation.py`, seed=42 CNN checkpoint'leri ile sınıf bazlı rapor ve sayısal confusion matrix üretir.
- Komutların beklediği dosyalar ve veri düzeni sağlanmalıdır.

## Sonuç özeti

Test sonuçları:

| Yöntem | Test Accuracy | Test Macro-F1 |
|---|---:|---:|
| HOG + SVM (orijinal) | 0.8074 | 0.8006 |
| HOG + SVM (CLAHE) | 0.8000 | 0.7963 |
| CNN (orijinal, seed=42) | 0.9630 | 0.9629 |
| CNN (CLAHE, seed=42) | 0.9704 | 0.9704 |
| CNN (orijinal, 5 seed ortalaması) | 0.9704 ± 0.0191 | 0.9705 ± 0.0190 |
| CNN (CLAHE, 5 seed ortalaması) | 0.9563 ± 0.0132 | 0.9563 ± 0.0134 |

Beş seed'li deneyde orijinal CNN daha yüksek ortalama test Macro-F1 vermiştir. Standart sapma, aynı sabit veri bölmesi üzerinde farklı rastgele başlangıçların etkisini gösterir; farklı veri bölmelerinin belirsizliğini ölçmez. Klasik modeller tek deney çalıştırmasıyla raporlanmıştır; bu nedenle çoklu-seed CNN ortalamalarıyla tekrarlanabilirlik açısından bire bir simetrik bir karşılaştırma değildir.

Ayrıntılı yöntem, deney ve sınırlılıklar için [Proje Raporu](docs/PROJECT_REPORT.md) dosyasına bakın.

## Sonuç dosyaları

Komutların ürettiği çıktılar `results/` altında tutulur. Bu klasör boyutu nedeniyle Git deposunda yer almaz. Ders teslim ZIP paketinde sonuç CSV dosyaları, grafikler ve veri bölme listeleri bulunur; eğitilmiş model dosyaları (`results/models/`) boyutları nedeniyle pakete eklenmemiştir ve kodlar çalıştırılarak yeniden üretilebilir.
- `results/splits/`: train/validation/test CSV manifestleri.
- `results/classical/`: HOG-SVM metrikleri ve confusion matrix görselleri.
- `results/cnn/`: CNN metrikleri, eğitim geçmişleri, confusion matrix görselleri ve çoklu-seed CSV'leri.
- `results/detailed_evaluation/`: sınıf bazlı raporlar ve sayısal confusion matrix dosyaları.
- `results/models/`: eğitilmiş model dosyaları.

## Teslim paketi

Tüm yerel sonuçlar üretildikten sonra proje kök dizininde:

```powershell
python scripts/package_project.py
```

ZIP dosyası `dist/industrial_defect_detection_submission.zip` konumunda oluşturulur. Paketleme betiği kodu, raporu ve mevcut sonuçları ekler; veri setini, sanal ortamı ve Git geçmişini eklemez. ZIP'i teslim etmeden önce açıp içerik listesini kontrol edin.

## Deney ilkeleri ve sınırlılıklar

- Aynı sabit train/validation/test ayrımı yöntemler arasında kullanılmıştır.
- Model seçimi doğrulama Macro-F1 ile yapılmış; test bölmesi eğitim/model seçimi için kullanılmamıştır.
- CNN çoklu-seed deneyleri sabit veri bölmesi üzerindedir.
- HOG-SVM sonuçları tek çalıştırmadır.
- pHash kontrolü yalnızca aynı sınıf içindeki train-test görüntülerini karşılaştırmıştır; benzerlik algoritmaları her tür görsel ilişkiyi yakalayamaz.
- Donanım/çalışma süresi sonuçları donanıma ve yazılım ortamına bağlıdır.
