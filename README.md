# Industrial Defect Detection

Endüstriyel çelik yüzeylerindeki kusurların klasik görüntü işleme ve derin öğrenme yöntemleriyle sınıflandırılması.

## Proje kapsamı

- Veri seti: NEU Surface Defect Database (NEU-CLS)
- Sınıflar: Crazing (Cr), Inclusion (In), Patches (Pa), Pitted Surface (PS), Rolled-in Scale (RS), Scratches (Sc)
- Klasik yaklaşım: HOG özellik çıkarımı + SVM
- Derin öğrenme yaklaşımı: Basit CNN
- Ön işleme deneyi: Orijinal görüntü ve CLAHE uygulanmış görüntü karşılaştırması

## Beklenen veri düzeni

Veri setini indirdikten sonra görüntüleri aşağıdaki klasörlere yerleştirin:

```
dataset/NEU-CLS/
├── Cr/
├── In/
├── Pa/
├── PS/
├── RS/
└── Sc/
```

Klasör adları farklıysa `src/data_inspection.py` dosyasındaki sınıf/klasör eşlemesini veri setinize göre güncelleyin. Veri seti Git deposuna eklenmez.

## Kurulum (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

PyTorch ilk aşamada zorunlu değildir. CNN aşamasına geçerken sistemin CUDA desteğine göre ayrıca kurulacaktır.

## İlk kontroller

```powershell
python src/check_environment.py
python src/data_inspection.py
```

## Deney ilkeleri

- Eğitim/doğrulama/test ayrımı sınıf dağılımını koruyacak şekilde yapılır.
- Aynı veri ayrımı karşılaştırılan modellerde kullanılır.
- Test verisi model seçimi veya eğitiminde kullanılmaz.
- Sonuçlar çalıştırılmadan rapora başarı değeri yazılmaz.

## Proje durumu

Başlangıç aşaması: repository iskeleti ve veri seti kontrol araçları.
