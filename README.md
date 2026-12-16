# Sketch2Netlist

Kağıda elle çizilmiş elektrik devre şemalarının fotoğraflarını dijitalleştiren bir **Sayısal Görüntü İşleme** dönem projesi.
Hedef: fotoğraftan eleman listesini, eleman değerlerini ve bağlantı yapısını (netlist) çıkarmak.

> **Durum: geliştirme sürüyor.** Eleman tespiti, ön işleme, değer okuma ve bağlantı çıkarma çalışıyor. SPICE netlist üretimi
> (Aşama 7) yazıldı, uçtan uca ölçümü sürüyor.

![Eleman tespiti](docs/gorseller/tespit.jpg)

*Test kümesinden bir örnek; model bu çizeri eğitimde görmedi. Hatalar da görünüyor: dikdörtgen çizilmiş op-amp'ler entegre devre sanılıyor.*

## Üç katman

| Katman | Yöntem | Durum |
|---|---|---|
| Klasik görüntü işleme | Perspektif ve gölge düzeltme, eşikleme, morfoloji | ✅ |
| Eğittiğimiz model | YOLO26s ile 22 sınıfta eleman tespiti | ✅ |
| Hazır sistem | OCR ile değer okuma (PaddleOCR) | ✅ |
| Klasik görüntü işleme | Kablo bağlantılarını çıkarma (düğümler) | ✅ |
| Eğittiğimiz model + kurallar | Eleman yönü ve uç rolleri, SPICE netlist | ⏳ |

Arayüz: React Native / Expo uygulaması (web sürümünde denendi) + FastAPI sunucusu. Sekmeler: Elemanlar, Değerler, Bağlantılar,
Netlist (SPICE metni, `.cir` indirme, malzeme listesi, ngspice kuruluysa çalışma noktası denetimi).

## Sonuçlar

Veri **çizere göre** bölündü: test görüntülerini çizen 5 kişinin hiçbir çizimi eğitimde yok.

### Eleman tespiti (480 test görüntüsü)

| Görüntü boyutu | mAP50 | mAP50-95 | Precision | Recall |
|---|---|---|---|---|
| 1024 | 0,727 | 0,528 | 0,795 | 0,716 |
| **1280 (kullanılan)** | **0,760** | **0,562** | **0,828** | **0,734** |

Sınıf bazında: [`outputs/karsilastirma_1024_1280.csv`](outputs/karsilastirma_1024_1280.csv). Her ayar bir kez eğitildi.

### Eşikleme (39 test maskesi, temizlik uygulanmış)

| Yöntem | F1 | IoU |
|---|---|---|
| Sabit eşik | 0,290 | 0,188 |
| Otsu | 0,239 | 0,153 |
| Adaptif Gauss | 0,588 | 0,453 |
| **Gölge düzeltme + adaptif Gauss** | **0,662** | **0,535** |

Parametreler yalnız eğitim çizerlerinin maskelerinde seçildi. Temizlik uygulanmadan fark daha küçük (0,643 / 0,628).
Tam tablo: [`outputs/esikleme_karsilastirma.csv`](outputs/esikleme_karsilastirma.csv).

![Eşikleme yöntemleri](docs/gorseller/esikleme_karsilastirma.jpg)

Ön işleme zinciri (fotoğraf → perspektif düzeltme → temiz maske):

![Ön işleme](docs/gorseller/on_isleme.jpg)

### Yazı okuma (8.796 test yazısı, 2.117'si birimli/ön ekli değer)

| Sistem | Kutular | Tam eşleşme | CER | Değer sayısal olarak doğru |
|---|---|---|---|---|
| EasyOCR | gerçek | 0,172 | 0,570 | 0,194 |
| **PaddleOCR (kullanılan)** | gerçek | **0,593** | **0,195** | **0,596** |
| PaddleOCR | YOLO'nun bulduğu | 0,565 | 0,237 | 0,581 |

Düzeltme kuralları yalnız eğitim çizerlerinin okumalarında geliştirildi; testte değer doğruluğunu 0,468'den 0,596'ya çıkardı.
Tam tablo: [`outputs/ocr_sonuclari.csv`](outputs/ocr_sonuclari.csv).

### Bilinen sınırlar
- El yazısı değerlerin yaklaşık %40'ı yanlış okunuyor ya da değere çevrilemiyor; en sık sorun `Ω` ve `µ`.
- ".01µF" ve "470" gibi birimsiz sayılar henüz değer sayılmıyor.
- Op-amp testte zayıf (recall 0,15); çoğu entegre devre sanılıyor.
- Kareli kağıdın çizgileri maskede kalabiliyor; düz beyaz kağıt önerilir.
- Koyu zemine açık renkle yapılan çizimlerde eşikleme çalışmıyor.
- Leke temizliği küçük karakterleri silebiliyor.

## Kurulum

Python 3.13 ile (Windows, PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

`requirements.txt` içindeki OpenCV notunu okuyun.

## Kullanım

Ön işleme (ara çıktılar `outputs/deneme/` altına yazılır):

```python
import cv2
from src.preprocessing import preprocess

image, ink = preprocess(cv2.imread("devre.jpg"), out_dir="outputs/deneme")
```

Adım adım arayüz (Streamlit; ön işleme, elemanlar, değerler, bağlantılar, netlist ve indirmeler):

```powershell
python -m streamlit run app.py
```

Üretilen `.cir` dosyası ngspice'ta (`ngspice -b devre.cir`) ya da LTspice'ta (File → Open, netlist olarak) çalıştırılabilir.
Okunamayan değerler `.param ... ; VARSAYILAN` satırlarıyla işaretlenir; uydurulmuş değer değildir, elle düzeltilmelidir.

Sunucu ve mobil uygulama: [`docs/MOBIL_REHBERI.md`](docs/MOBIL_REHBERI.md)

Eğitimi Kaggle'da tekrarlamak: [`docs/KAGGLE_REHBERI.md`](docs/KAGGLE_REHBERI.md). Önce her `kaggle/*/kernel-metadata.example.json`
dosyasını `kernel-metadata.json` adıyla kopyalayıp kendi Kaggle kullanıcı adınızı yazın.

## Klasörler

| Klasör | İçerik |
|---|---|
| `src/` | Ön işleme, tespit, OCR, teller (`wires.py`), yön (`orientation.py`), uç rolleri (`roles.py`), SPICE (`netlist.py`) |
| `server/` | Mobil uygulamanın konuştuğu FastAPI sunucusu |
| `mobile/` | Expo uygulaması |
| `notebooks/`, `kaggle/` | Veri hazırlama, eğitim ve karşılaştırma not defterleri |
| `models/` | Eğitilmiş model (`best.pt`) |
| `outputs/` | Sonuç tabloları ve grafikler |

## Kaynaklar

- **Veri seti:** Johannes Bayer, *A Public Ground-Truth Dataset for Handwritten Circuit Diagram Images* (CGHD),
  [doi:10.5281/zenodo.17469897](https://doi.org/10.5281/zenodo.17469897), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
  Bu repodaki örnek fotoğraflar bu setten alındı; kırpıldı, küçültüldü, üzerine kutu ve metin eklendi.
- **Tespit modeli:** [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) (AGPL-3.0).
