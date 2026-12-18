# Sketch2Netlist

Kağıda elle çizilmiş elektrik devre şemalarının fotoğraflarını dijitalleştiren bir **Sayısal Görüntü İşleme** dönem projesi.
Hedef: fotoğraftan eleman listesini, eleman değerlerini ve bağlantı yapısını (netlist) çıkarmak.

> **Durum: kod donduruldu (18.12.2026).** Fotoğraftan SPICE netlistine ve temiz şemaya kadar bütün adımlar çalışıyor. Sonuç her
> fotoğrafta kusursuz değil; hatalar uygulamadaki düzeltme ekranından elle giderilebiliyor.
>
> Belgeler: [sonuçların özeti](outputs/sonuclar_ozet.md) · [kod savunma rehberi](docs/SAVUNMA.md) ·
> [olası sorular](docs/SORULAR.md) · [rapor taslağı](docs/RAPOR_TASLAGI.md)

![Eleman tespiti](docs/gorseller/tespit.jpg)

*Test kümesinden bir örnek; model bu çizeri eğitimde görmedi. Hatalar da görünüyor: dikdörtgen çizilmiş op-amp'ler entegre devre sanılıyor.*

## Üç katman

| Katman | Yöntem | Durum |
|---|---|---|
| Klasik görüntü işleme | Perspektif ve gölge düzeltme, eşikleme, morfoloji | ✅ |
| Eğittiğimiz model | YOLO26s ile 22 sınıfta eleman tespiti | ✅ |
| Hazır sistem + ince ayar | OCR ile değer okuma (PaddleOCR) | ✅ |
| Klasik görüntü işleme | Kablo bağlantılarını çıkarma (düğümler) | ✅ |
| Eğittiğimiz model + kurallar | Eleman yönü ve uç rolleri, SPICE netlist | ✅ |

Arayüz: React Native / Expo uygulaması (web sürümünde denendi) + FastAPI sunucusu. Sekmeler: Elemanlar, Değerler, Bağlantılar,
Netlist (SPICE metni, `.cir` indirme, malzeme listesi, ngspice kuruluysa çalışma noktası denetimi, elle düzeltme, temiz şema ve
[Falstad](https://www.falstad.com/circuit/) çıktısı). Adımları tek tek göstermek için ayrıca Streamlit arayüzü var.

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
| PaddleOCR, hazır | gerçek | 0,593 | 0,195 | 0,596 |
| PaddleOCR, hazır | YOLO'nun bulduğu | 0,565 | 0,237 | 0,581 |
| **PaddleOCR, ince ayarlı + bağlamlı çözme (kullanılan)** | gerçek | **0,789** | **0,103** | **0,874** |
| **PaddleOCR, ince ayarlı + bağlamlı çözme (kullanılan)** | YOLO'nun bulduğu | **0,742** | **0,151** | **0,834** |

Düzeltme kuralları yalnız eğitim çizerlerinin okumalarında geliştirildi; hazır modelin testteki değer doğruluğunu 0,468'den 0,596'ya
çıkardı. Bağlamlı çözme, yazının yanındaki elemana uymayan okumalarda (direncin yanında farad gibi) sıradaki olası okumaya bakar.
Tam tablo: [`outputs/ocr_sonuclari.csv`](outputs/ocr_sonuclari.csv).

### Bağlantılar (94 görüntü: 55 doğrulama, 39 test)

Ölçü: aynı düğüme bağlı eleman çiftleri. "Toplam F1" bütün çiftleri birlikte sayar, büyük devreler ağır basar; "görüntü ortalaması"
her devreyi eşit sayar.

| Bölüm | Kutular | Toplam F1 | Görüntü ortalaması | Bütün bağlantıları doğru devre |
|---|---|---|---|---|
| Doğrulama | gerçek | 0,828 | 0,867 | 15 / 55 |
| Doğrulama | YOLO'nun bulduğu | 0,725 | 0,787 | 10 / 55 |
| Test | gerçek | 0,836 | 0,878 | 18 / 39 |
| **Test** | **YOLO'nun bulduğu** | **0,794** | **0,817** | **12 / 39** |

Yanlış birleşen teller için eklenen son üç kural toplam F1'i doğrulamada 0,688'den 0,725'e, testte 0,775'ten 0,794'e çıkardı. Kurallar 18
doğrulama görüntüsüne bakılarak yazıldı; testteki fark bu kadar görüntüyle kesin değil (%95 aralık −0,010..+0,045). Doğrulamadaki yanlış
bağlantıların çoğu tek bir kalabalık çizimden geliyor; o çizim hariç doğrulama F1'i 0,825.
Tam tablo: [`outputs/kaggle10_kural/asama7/netlist_ozet.csv`](outputs/kaggle10_kural/asama7/netlist_ozet.csv). Son ölçüm (Kaggle 10,
9. sürüm, DC kutup, gerilim oku ve emetör kurallarıyla) bağlantı sayılarını değiştirmedi; uygulamadaki tespitle (ölçek düzeltmesi +
akım kaynağı modeli) test F1'i 0,793, doğrulama 0,726.

### Ek veriyle eğitim denemesi

Eğitime Digitize-HCD çizimleri eklendi (Kaggle 12), ardından sentetik yapıştırma da eklendi (Kaggle 13). Doğrulamada mAP50 0,825'ten
0,835 ve 0,848'e çıktı, testte 0,760'tan 0,750'ye indi; bağlantı F1'inde güvenilir bir fark görülmedi. Bu yüzden kullanılan model değişmedi.

### Bilinen sınırlar
- El yazısı değerlerin yaklaşık %17'si yanlış okunuyor ya da değere çevrilemiyor.
- Akım kaynakları ayrı bir modelle (`models/akim.pt`, Kaggle 15) bulunuyor; bu model yoksa ana model onları çoğunlukla AC gerilim kaynağı sanıyor. Uygulamada tür elle de "akım kaynağı" yapılabiliyor. Ayrılan 192 HCD çiziminde P/R ≈ 0,98, ama bu çizimler birbirine çok benzediği için oran iyimser.
- Entegre sanılan (dikdörtgen çizilmiş) op-amp'in aynı yandaki iki girişi tek düğümde birleşebiliyor.
- Ampermetre ve voltmetre için ayrı sınıf yok; "diğer eleman" olarak bulunuyor ve netliste girmiyor.
- Transistör tipi ancak parça adı okunursa biliniyor; okunmazsa NPN varsayılıyor ve uyarı yazılıyor. Okun yönünden tip ölçümü denendi, testte 10/19 kaldığı için alınmadı. Emetör bacağı ok başından bulunuyor (test: 18/19).
- Eğik açıyla çekimde (perspektif) düzeltme uygulamada kapalı; kâğıda tam tepeden çekin. Yan ve hafif dönük fotoğraf düzeltiliyor.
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

### Modeller

Repoda yalnız tespit modeli (`models/best.pt`) var. Diğerleri boyutları yüzünden repoda değil:

| Dosya | Ne işe yarar | Yoksa | Nasıl üretilir |
|---|---|---|---|
| `models/akim.pt` (20 MB) | Akım kaynağı (DC/AC) tespiti; ana modelin yanında yalnız bu iki sınıf için çalışır | Akım kaynakları bulunmaz | `notebooks/kaggle_15_akim.ipynb` |
| `models/yon.pt` (11 MB) | Eleman yönü (kutuplar, transistör uçları) | Uçlar varsayılır, uyarı yazılır | `notebooks/kaggle_9_yon.ipynb` |
| `models/ocr_ince_ayar/` (76 MB) | El yazısına ince ayarlı OCR | Hazır model kullanılır, okuma belirgin kötüleşir | `notebooks/kaggle_6_ocr_egitim.ipynb` |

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

### Veri ve eğitim

Ham veri (CGHD, 5 GB) yerel diske indirilmez; bütün veri hazırlama, eğitim ve ölçüm Kaggle'da çalışır. Not defterleri `src/`
kodunu içine gömer, CGHD'yi Zenodo'dan (yalnız gereken dosyaları) kendisi indirir. Sıra:

1. `kaggle_1_veri_hazirlama`: XML → YOLO etiketleri, 22 sınıf, çizere göre bölme.
2. `kaggle_3_egitim_1280`: tespit modeli (`models/best.pt`). `kaggle_2_egitim` 1024 piksellik karşılaştırmadır.
3. `kaggle_6_ocr_egitim`: OCR ince ayarı (`models/ocr_ince_ayar/`); `kaggle_9_yon`: yön modeli (`models/yon.pt`);
   `kaggle_15_akim`: akım kaynağı modeli (`models/akim.pt`).
4. Ölçümler: `kaggle_4` (eşikleme), `kaggle_5` ve `kaggle_7` (OCR), `kaggle_8` (teller), `kaggle_10` (uçtan uca netlist),
   `kaggle_14` ve `kaggle_16` (model seçimi).

Ayrıntı ve her not defterinin girdileri: [`docs/KAGGLE_REHBERI.md`](docs/KAGGLE_REHBERI.md). Önce her
`kaggle/*/kernel-metadata.example.json` dosyasını `kernel-metadata.json` adıyla kopyalayıp kendi Kaggle kullanıcı adınızı yazın.

## Klasörler

| Klasör | İçerik |
|---|---|
| `src/` | Ön işleme, tespit, OCR, teller (`wires.py`), yön (`orientation.py`), uç rolleri (`roles.py`), SPICE (`netlist.py`) |
| `server/` | Mobil uygulamanın konuştuğu FastAPI sunucusu |
| `mobile/` | Expo uygulaması |
| `notebooks/`, `kaggle/` | Veri hazırlama, eğitim ve karşılaştırma not defterleri |
| `tests/` | Model gerektirmeyen kural testleri (`python -m unittest discover tests`) |
| `models/` | Eğitilmiş modeller (repoda yalnız `best.pt`) |
| `docs/` | Savunma rehberi, sorular, rapor taslağı, Kaggle ve mobil rehberleri |
| `outputs/` | Sonuç tabloları ve grafikler |

## Kaynaklar

- **Veri seti:** Johannes Bayer, *A Public Ground-Truth Dataset for Handwritten Circuit Diagram Images* (CGHD),
  [doi:10.5281/zenodo.17469897](https://doi.org/10.5281/zenodo.17469897), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
  Bu repodaki örnek fotoğraflar bu setten alındı; kırpıldı, küçültüldü, üzerine kutu ve metin eklendi.
- **Ek veri:** N. Ahmed vd., *Digitize-HCD*, Data in Brief 59 (2025) 111315. Ana modelde yok; yalnız akım kaynağı modelinin eğitiminde.
- **Tel çıkarma (hazır kod):** [circuit-digitization](https://github.com/boscochanam/circuit-digitization) (MIT), `third_party/` altında değiştirilmeden.
- **OCR:** [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) (Apache-2.0), el yazısına ince ayarlandı.
- **Tespit modeli:** [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) (AGPL-3.0).
