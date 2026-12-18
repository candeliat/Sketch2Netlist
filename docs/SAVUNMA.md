# Kod savunma rehberi

Bu belge her dosyayı ve her işlevi kısaca anlatır. Her dosya için:
- **Katman:** 1 = bizim yazdığımız klasik görüntü işleme / kural, 2 = bizim eğittiğimiz model, 3 = hazır sistem.
- **Ne yapar**, **neden bu yöntem** (ve denenen ya da düşünülen alternatifler), **derste karşılığı olan kavram**, **ara çıktı**.
- **Kritik parametreler:** dosya başındaki isimli sabitler ve neden bu değerde oldukları (kod yorumlarından).
- **İşlevler:** her işlevin ne yaptığı (kodun Türkçe docstring'inin ilk cümlesi; ayrıntı ve "neden" docstring'in devamında).

Sayıların kaynağı `outputs/sonuclar_ozet.md`. Satır numaraları 18.12.2026 kodu içindir.

## Genel akış (`src/pipeline.py`)

```
fotoğraf (JPEG/HEIC, EXIF döndürmesi uygulanır)              detection.read_upload_image
  → tespit (YOLO, ölçek düzeltmeli) + akım kaynağı modeli     detection.detect            [katman 2]
  → yan duruş / eğim düzeltme                                 upright, pipeline.straighten [katman 1]
  → tel girdisi: gölge düzeltme, adaptif eşik, yazı silme,     preprocessing, wires.wire_input [katman 1]
    defter çizgisi ve kalem rengi temizliği
  → tel parçaları + uçlara bağlama (hazır kod)                wires.extract_nets          [katman 3 + 1]
  → köprü, mürekkep izleme, yanlış birleşme kuralları         wires                        [katman 1]
  → yön (sınıflandırıcı) + uç rolleri (kurallar)              orientation, roles, emitter  [katman 2 + 1]
  → yazı okuma (PaddleOCR) + değer kuralları + bağlama        ocr, ctc                     [katman 3 + 1]
  → besleme yazıları, netlist, uyarılar                       supply, netlist              [katman 1]
  → temiz şema, Falstad, malzeme listesi                      schematic, symbols, falstad
```

Ağır kısım (`analyze`: tespit, tel maskesi, OCR) fotoğraf başına bir kez çalışır; elle düzeltmede yalnız hızlı kısım
(`build_circuit`) yeniden çalışır.

## Çalışan sistem (uygulama ve sunucu bunları kullanır)

### `src/preprocessing.py` (469 satır, 31 işlev)

**Katman:** 1 (bizim)

**Ne yapar:** Fotoğrafı mürekkep maskesine çevirir: gri tonlama, perspektif, gölge düzeltme, eşikleme, temizlik. Ayrıca tel bulma için defter çizgisi, kalem rengi ve çizgili kâğıt temizliği.

**Neden bu yöntem:**
- Dört eşikleme yöntemi (sabit, Otsu, adaptif Gauss, gölge + adaptif Gauss) 346 segmentasyon maskesinde karşılaştırıldı; parametreler 252 eğitim maskesinde seçildi. Test F1: 0,290 / 0,239 / 0,588 / **0,662**.
- Gölge düzeltme bölmeyle: parlaklık ≈ yansıma × ışık; zemin morfolojik kapamayla tahmin edilip bölünür. Alternatif CLAHE denendi, zararlı çıktı.
- Temizlikte açma/kapama yok: eğitimde seçilen açma görülmemiş çizerlerin ince çizgisini sildi (test 0,628 → 0,588). Yalnız küçük bağlantılı bileşenler silinir.
- Defter çizgisi: kalınlık (uzaklık dönüşümü) + uzunluk (Hough). Uzunluk tek başına yetmez: uzun teller de var.
- Kalem rengi: kırmızı kalem gride silik kalıyor (`darkest_channel`), çizgili kâğıdın mavi çizgileri kalemden ayrı renkte (`keep_pen_color`).
- Çizgili kâğıt (`clean_paper`): kalem tespit edilen elemanların içinden öğrenilir, çünkü elemanın içindeki kalın mürekkep kesin kalemdir. Düz kâğıtta temizlik yapılmaz (C77'de doğru bağlantıyı 24 → 13 düşürüyordu).

**Derste karşılığı:** Renk uzayları (BGR, gri, Lab), morfolojik kapama/açma, adaptif eşikleme, Otsu, CLAHE, Canny kenar bulma, kontur ve çokgen yaklaştırma, homografi (perspektif dönüşüm), bağlantılı bileşen analizi, uzaklık dönüşümü, olasılıksal Hough dönüşümü, medyan / Gauss bulanıklaştırma.

**Ara çıktı:** `preprocess(..., out_dir=...)` → `01_gri.png`, `02_perspektif.png`, `03_golge_duzeltme.png`, `04_clahe.png`, `05_esikleme.png`, `06_temiz.png`. Örnekler: `outputs/asama3_ornek/` (yerel), `docs/gorseller/on_isleme.jpg`, `docs/gorseller/esikleme_karsilastirma.jpg`. Streamlit 1. sekme aynı adımları gösterir.

<details><summary>Kritik parametreler</summary>

| Sabit | Değer | Neden |
|---|---|---|
| `WORK_MAX_SIDE` | `2000` | İşleme boyutu (uzun kenar). Neden: veri setinde uzun kenarın medyanı 2016 piksel; büyükler küçültülür, küçükler büyütülmez. |
| `PAPER_SEARCH_SIDE` | `800` | Kağıt kenarı bu boyutta aranır. Neden: küçük görüntüde kalem çizgileri silikleşir, kağıt kenarı baskın kalır. |
| `APPROX_EPS_RATIO` | `0.02` | Kontur sadeleştirme toleransı (çevrenin oranı). Neden: %2, hafif kıvrık kenarları düz sayar ama köşeleri korur. |
| `MIN_PAPER_AREA_RATIO` | `0.20` | Kağıt kadrajın en az bu kadarını kaplamalı. Neden: daha küçük dörtgenler büyük olasılıkla bir devre elemanıdır. |
| `MIN_PAPER_COLOR_DIFF` | `12.0` | Dörtgenin hemen içi ile dışı arasındaki en küçük renk farkı (Lab uzaklığı). Neden: devrenin kendisi de büyük bir dörtgen çizebilir; onun içi ve dışı aynı kağıttır, gerçek kağıt kenarında ise renk değişir. |
| `PAPER_TRIM_RATIO` | `0.01` | Düzeltilen kağıdın her kenarından kırpılan oran. Neden: bulunan kenar birkaç piksel dışarıda kalıyor ve maskede kağıdı çevreleyen sahte bir çerçeve bırakıyor; bu çerçeve Aşama 6'da kablo sanılırdı. |
| `BACKGROUND_KERNEL_RATIO` | `0.01` | Zemin tahmini çekirdeği (uzun kenarın oranı). Neden: en kalın çizgiden büyük olmalı ki kapama mürekkebi silsin; 0.01 değeri (2000 pikselde 21) 252 eğitim maskesinde en yüksek F1'i verdi. |
| `FIXED_THRESHOLD` | `100` | Neden bu değerler: 252 eğitim maskesinde en yüksek ortalama F1 (outputs/kaggle4_esikleme). Sabit eşik, kendi en iyi sonucunu CLAHE açıkken verdi. Adaptif değerler gölge düzeltmeli yöntem içindir; tek başına adaptifte en iyisi 0.05 ve 20 çıktı. |
| `OPEN_PX` | `0` | Açma varsayılan olarak kapalı. Neden: ince kalem çizgileri 2-4 piksel, 3x3 açma onları silebilir; maskelerde de F1'i artırmadı. |
| `MIN_COMPONENT_AREA` | `100` | Bundan küçük lekeler silinir (piksel alanı). Neden 100: eğitim maskelerinde en yüksek F1. |
| `CLOSE_PX` | `0` | Kapama çekirdeği: kalem kopukluklarını birleştirir. Neden 0: F1'i artırmadı (3 pikselde 0.737 → 0.735). F1 kopuklukları neredeyse hiç cezalandırmaz; kablo takibinde gerekirse Aşama 6'da ayrıca açılacak. |
| `RULING_MIN_LENGTH_RATIO` | `0.35` | Bu uzunluktan (kısa kenarın oranı) uzun düz çizgiler aday sayılır. Neden 0.35: defter çizgileri sayfa boyu uzanır; doğrulamadaki elle bakılan görüntülerde kısa tel parçaları bu sınırın altında kaldı. |
| `RULING_MAX_GAP_RATIO` | `0.01` | Hough'ta bir çizgi üstündeki boşluk sınırı (uzun kenarın oranı). Neden: defter çizgisi kalem telleriyle kesişip yer yer kopuyor; %1'lik boşluklar tek çizgi sayılır. |
| `RULING_ANGLE_STEP_DEG` | `0.25` | Hough açı adımı (derece). Neden 0.25: fotoğraftaki hafif eğik çizgiler de tek parça bulunsun. |
| `RULING_THIN_RATIO` | `0.7` | Bir çizgi, yarı kalınlığı kalem yarı kalınlığının bu oranından azsa defter çizgisidir. Neden 0.7: doğrulama maskelerinde defter çizgisi kalemin ~yarısı kalınlıkta (d23: 2.3 / 4.2, d26: 1.0 / 3.3 piksel); 0.7 iki grubun arasında kalıyor. |
| `RULING_WIDTH_WINDOW_PX` | `5` | Yerel yarı kalınlık için komşuluk (piksel). Neden 5: uzaklık dönüşümünün en büyüğü çizginin ortasında; 5x5 pencere kenardaki piksellere de ortadaki değeri verir. |
| `PAPER_COLOR_RATIO` | `0.03` | Kağıt renginin tahmin edildiği pencere (uzun kenarın oranı). Neden: çizgilerden geniş, gölge geçişlerinden dar olmalı. |
| `PAPER_COLOR_SCALE` | `0.25` | Kağıt rengi bu ölçekte hesaplanır. Neden: yavaş değişiyor, tam boyutta bulanıklaştırmak gereksiz. |
| `MIN_PEN_CHROMA` | `12.0` | Kalemin kağıttan renk farkı (Lab a-b düzleminde) bundan azsa kalem renksiz sayılır ve ayıklama yapılmaz. Neden 12: doğrulamada kırmızı ve mor kalemler 15-23; altında kalanlar siyah ya da soluk mavi. |
| `PEN_COLOR_KEEP` | `0.25` | Mürekkep, kalem renginin en az bu kadarını taşımalı. Neden 0,25: 0,4 ince kalemde teli koparıyordu (d9_C103). |
| `SCHEMATIC_MARGIN` | `0.04` | Şema dışında bırakılan pay (uzun kenarın oranı). Neden: masa ve örtü deseni mürekkep sanılıyor; teller elemanların çevresindedir. |
| `MIN_PEN_PIXELS` | `200` | Eleman kutularında bundan az mürekkep varsa kalem bütün maskeden öğrenilir. |
| `RULING_LIGHTER_RATIO` | `0.35` | Defter çizgisi, kalem koyuluğundan kağıda doğru bu oranda açıktır. Neden 0,35: doğrulamada 0,25 ile aynı sonucu verdi. |
| `RULING_DARK_WINDOW_PX` | `5` | Pikselin koyuluğu bu penceredeki en koyu değerdir. Neden: kalem çizgisinin kenarı da açık renkli. |
| `MIN_RULINGS` | `4` | Kaleme benzemeyen en az bu kadar ayrı uzun çizgi varsa kağıt çizgili sayılır. Neden 4: doğrulamada düz kağıtta 0-1, çizgili ya da katlanmış kağıtta 4-31 bulundu. Düz kağıtta temizlik yapılmaz; soluk bir teli silmek çizgi bırakmaktan zararlı. |
| `RULING_MIN_GAP_RATIO` | `0.01` | Bundan yakın (uzun kenarın oranı) paralel parçalar aynı çizginin parçalarıdır. |
| `RULING_SAME_ANGLE` | `0.35` | Aynı yönde sayılan en büyük açı farkı (radyan, ~20°). |
| `PEN_COLOR_BLUR_PX` | `5` | Renk ölçümü bu pencerede yumuşatılır. Neden: JPEG rengi 2x2 bloklarda saklıyor, tek piksel gürültülü. |

</details>

| İşlev | Satır | Ne yapar |
|---|---|---|
| `resize_to_work` | 104 | Uzun kenarı max_side'ı aşan görüntüyü küçültür. |
| `odd_size` | 112 | Uzun kenarın oranını tek sayılı çekirdek boyutuna çevirir (OpenCV tek sayı ister, en az 3). |
| `scaled_px` | 117 | WORK_MAX_SIDE ölçeğindeki uzunluğu bu görüntünün ölçeğine çevirir. |
| `morph_kernel` | 122 | Temizlik için tek boyutlu elips çekirdek üretir; ölçeklenince 3'ün altında kalırsa None (işlem atlanır). |
| `to_gray` | 131 | BGR görüntüyü griye çevirir. |
| `darkest_channel` | 136 | Her pikselde en koyu renk kanalı (tek kanal). |
| `order_corners` | 142 | 4 köşeyi sol-üst, sağ-üst, sağ-alt, sol-alt sırasına koyar (dönüşümde kağıt ters dönmesin diye). |
| `border_color_diff` | 151 | Dörtgenin hemen içindeki ve dışındaki şeritlerin medyan Lab renkleri arasındaki uzaklığı döndürür. |
| `find_paper_corners` | 165 | Kağıdın 4 köşesini bulur. |
| `correct_perspective` | 188 | Kağıdı kuşbakışı görünüme getirir. |
| `correct_shadow` | 207 | Gölgeyi giderir: zemin aydınlatmasını tahmin edip görüntüyü ona böler. |
| `enhance_contrast` | 221 | CLAHE ile yerel kontrastı artırır. |
| `threshold_fixed` | 226 | (a) Sabit eşik: value'dan koyu pikseller mürekkep. |
| `threshold_otsu` | 231 | (b) Otsu: histogramı iki sınıfa en iyi ayıran tek eşiği kendisi bulur. |
| `threshold_adaptive` | 236 | (c) Adaptif Gauss: her piksel, komşuluğunun ağırlıklı ortalamasından c kadar koyuysa mürekkep sayılır. |
| `binarize` | 242 | Seçilen yöntemle mürekkep maskesi üretir. |
| `remove_small_components` | 258 | min_area'dan küçük bağlantılı bileşenleri siler. |
| `clean_mask` | 266 | Mürekkep maskesini temizler: açma → küçük leke silme → kapama. |
| `save_step` | 282 | Ara çıktıyı kaydeder; out_dir None ise hiçbir şey yapmaz. |
| `preprocess` | 290 | Bütün ön işleme zinciri. |
| `local_half_width` | 313 | Her mürekkep pikseli için yaklaşık yarı çizgi kalınlığı (uzaklık dönüşümünün yerel en büyüğü). |
| `long_segments` | 319 | Olasılıksal Hough ile uzun düz çizgi parçaları [(x1, y1, x2, y2)]. |
| `segment_width` | 328 | Bir çizgi parçası boyunca mürekkep piksellerinin ortanca yarı kalınlığı (mürekkep yoksa 0). |
| `remove_rulings` | 336 | Defter çizgilerini siler: kalemden belirgin ince, uzun düz çizgiler. |
| `paper_color_offset` | 361 | Her pikselin, çevresindeki kağıda göre renk farkı (Lab a-b, HxWx2). |
| `keep_pen_color` | 370 | Kalem renkliyse kalemin renginde olmayan mürekkebi siler. |
| `boxes_mask` | 388 | Kutuların içi True olan maske. |
| `pen_profile` | 397 | Kalemi, tespit edilen elemanların içindeki mürekkepten öğrenir. |
| `ruling_segments` | 420 | Kaleme benzemeyen (daha açık, başka renkte ya da belirgin ince) uzun düz çizgiler. |
| `distinct_lines` | 436 | Aynı çizginin parçalarını bir sayarak ayrı çizgi sayısı. |
| `clean_paper` | 448 | Tel bulma için maskeyi temizler: şema dışını atar; kağıt çizgiliyse defter çizgilerini renk, koyuluk ve kalınlıkla siler. |

### `src/detection.py` (178 satır, 11 işlev)

**Katman:** 2 (bizim eğittiğimiz model)

**Ne yapar:** Eğittiğimiz YOLO26s modeliyle 22 sınıf eleman, yazı ve nokta tespiti. Yakın çekimde ölçeği düzeltip yineler; akım kaynaklarını ikinci bir modelden alır.

**Neden bu yöntem:**
- YOLO: tek geçişte bütün kutular, CPU'da birkaç saniye (canlı demo). 1024 ve 1280 girdi karşılaştırıldı: 1280 test mAP50 0,727 → 0,760 (küçük kesişim/birleşim noktaları).
- Ölçek düzeltme: tablet çiziminde dirençler kondansatör sanılıyordu; neden eleman/görüntü oranı (0,15; eğitimde 0,05). Görüntü kâğıt rengiyle genişletilip yeniden tespit edilir (yakın çekim benzetiminde F1 0,59 → 0,85). Normal fotoğraflar etkilenmez (eşik 1,4 kat).
- Akım kaynağı ayrı modelden: o sınıflarla eğitilen model bağlantıda ana modelden açıkça iyi değil (Kaggle 16), ama CGHD'de hiç sahte akım kaynağı bulmadı. Ana modelin aynı yere koyduğu kutu (IoU ≥ 0,5) çıkarılır.
- Model dosyası yoksa sahte sonuç yerine açık hata (dürüstlük).

**Derste karşılığı:** Nesne tespiti, sınır kutusu, IoU, güven eşiği, NMS (sınıf başına bastırma), ölçek / çözünürlük etkisi, EXIF yönü.

**Ara çıktı:** Kutulu görsel (`result.plot()`); uygulamada Elemanlar sekmesi, Streamlit 2. sekme. Eğitim çıktıları: `outputs/kaggle3_1280/egitim_ciktilari/` (PR eğrisi, karışıklık matrisi).

<details><summary>Kritik parametreler</summary>

| Sabit | Değer | Neden |
|---|---|---|
| `PROJECT_ROOT` | `Path(__file__).resolve().parent.parent` | Proje kökü: src/ klasörünün bir üstü. Neden: sunucu hangi klasörden başlatılırsa başlatılsın model bulunsun. |
| `DEFAULT_MODEL_PATH` | `PROJECT_ROOT / "models" / "best.pt"` | Kaggle'dan indirilecek en iyi ağırlıklar buraya konur. |
| `MAX_PHOTO_SIDE` | `4096` | Yüklenen fotoğrafın en büyük uzun kenarı; aşan küçültülür. Neden 4096: 12 MP telefon fotoğrafı (4032) aynen kalır, 48 MP olan (8064) bellek ve süreyi 4 katına çıkarırdı; model zaten 1280'de çalışıyor. |
| `PREDICT_IMG_SIZE` | `1280` | Eğitimdeki görüntü boyutu (kaggle_3_egitim_1280: imgsz=1280). Neden: tahminde de aynı ölçek kullanılmalı, yoksa küçük elemanlar (junction ~10 px) kaybolur. |
| `CONF_THRESHOLD` | `0.25` | Güven eşiği. Neden: Ultralytics'in varsayılanı 0.25; model sonuçlarını görmeden değiştirmiyoruz. |
| `MAX_DETECTIONS` | `1000` | Bir görüntüde en fazla kutu sayısı. Neden: veri setinde tek şemada 300'ü aşan kutu (çoğu junction/text) var, varsayılan 300 sınırı bunları kesebilir. |
| `TARGET_ELEMENT_RATIO` | `0.06` | Ölçek düzeltme: eleman boyunun (ortanca) görüntünün uzun kenarına hedef oranı. Neden 0,06: doğrulama fotoğraflarından kırpılan yakın çekimlerde F1 hep bu oranın çevresinde en yüksek (oran 0,15'te 0,64 → 0,88); eğitim verisinin ortancası da 0,05. |
| `MIN_RESCALE_STEP` | `1.4` | Ölçek en az bu kat değişecekse tespit yinelenir. Neden 1,4: normal fotoğraflar (doğrulamada oran en çok 0,08) etkilenmesin. |
| `MAX_PAD_SCALE` | `5.0` | En çok bu kat alan. Neden: daha fazlasında çizgiler model girdisinde birkaç piksele iniyor. |
| `MAX_RESCALE_PASSES` | `2` | Kenarlı yineleme sayısı; her geçiş işlemcide ~1 sn. |
| `NOT_SIZED` | `{"text", "junction", "crossover", "terminal"}` | Boy ölçümüne katılmayan sınıflar. Neden: yazı boyu değişken, birleşim noktası ve uç elemanlardan çok küçük. |
| `CURRENT_MODEL_PATH` | `PROJECT_ROOT / "models" / "akim.pt"` | Akım kaynağı modeli (Kaggle 15). Neden ayrı model: akım kaynağı sınıflarıyla eğitilen model bağlantı F1'inde ana modelden açıkça iyi değil (Kaggle 16: fark sıfırı kapsıyor, 22 görüntü kötüleşti / 15 iyileşti), ama ana model akım kaynağını hiç tanımıyor. Bu yüzden bütün elemanları ana model bulur, bu modelden yalnız akım kaynağı kutuları alınır. |
| `SAME_SYMBOL_IOU` | `0.5` | Akım kaynağı kutusuyla en az bu kadar örtüşen (IoU) ana model kutusu aynı sembol sayılır ve çıkarılır. Neden 0,5: ana model akım kaynağını çoğu zaman gerilim kaynağı sanıp aynı yere kutu koyuyor; 0,5 tespitte eşleşme için yaygın eşik, yan yana duran ayrı elemanların kutuları bu kadar örtüşmüyor. |
| `CURRENT_BOX_COLOR` | `(0, 140, 255)` | BGR turuncu: kutulu görselde eklenen akım kaynağı kutuları |

</details>

| İşlev | Satır | Ne yapar |
|---|---|---|
| `load_model` | 49 | Eğitilmiş YOLO modelini yükler. |
| `read_upload_image` | 62 | Telefondan gelen dosya baytlarını OpenCV (BGR) görüntüsüne çevirir. |
| `load_detector` | 78 | Ana model + (varsa) akım kaynağı modeli. |
| `box_iou` | 88 | İki [x1, y1, x2, y2] kutunun kesişim / birleşim oranı (0-1). |
| `merge_current` | 96 | Ana tespitlere akım kaynağı kutularını ekler; aynı sembole konmuş ana model kutularını (yazılar hariç) çıkarır. |
| `detect_combined` | 103 | İki modelin tek geçişi: ana model her şeyi, akım kaynağı modeli yalnız current.* kutularını verir. |
| `detect_raw` | 115 | Modelin tek geçişi, ölçek düzeltmesi olmadan. |
| `element_ratio` | 132 | Elemanların ortanca uzun kenarının, verilen görüntü uzun kenarına oranı; eleman yoksa None. |
| `detect_padded` | 138 | Görüntünün çevresine kâğıt renginde kenar ekleyip (alan scale katına çıkar) tespit yapar; kutular özgün koordinattadır. |
| `detect` | 154 | Görüntüdeki devre elemanlarını bulur; elemanlar fazla büyükse (yakın çekim, kırpılmış çizim) ölçeği düzeltip yineler. |
| `count_by_class` | 173 | Tespitleri sınıfa göre sayar (çoktan aza). |

### `src/upright.py` (90 satır, 6 işlev)

**Katman:** 1 (bizim)

**Ne yapar:** Yan duran ya da hafif dönük fotoğrafı düzeltir.

**Neden bu yöntem:**
- Yan duruş: model yan görüntüde çok sayıda düşük güvenli kutu veriyor; güvenlerin kareleri toplamı düz hâlde hep yüksek (14 görüntü). Hangi yöne döneceği OCR'dan: yazılar doğru yönde daha iyi okunur (semboller simetrik olduğu için tespit modeli ayıramıyor). 90° ve 270°'de 28/28 doğru.
- Eğim: tellerin yataydan/dikeyden sapmasının boyla ağırlıklı ortancası. 4°'den küçük eğim düzeltilmez (eşik 2°'de iyi çıkan bir görüntü bozuluyordu).
- Denendi, alınmadı: yazı kutusu biçiminden yan duruş (düz fotoğrafta da dikey yazı çok).

**Derste karşılığı:** Geometrik dönüşüm (döndürme matrisi, afin), ağırlıklı ortanca (aykırı değere dayanıklılık).

**Ara çıktı:** Kullanıcıya not: "Fotoğraf yan duruyordu, çevrilerek işlendi." / "… derece eğikti".

<details><summary>Kritik parametreler</summary>

| Sabit | Değer | Neden |
|---|---|---|
| `TURN_MARGIN` | `1.1` | Yan çevrilmiş hâlin puanı düz hâli en az bu kat geçerse fotoğraf yan sayılır. Neden 1,1: 14 doğrulama görüntüsünde düz hâlin puanı yan hâlden hep yüksekti; pay, düz çekilmiş fotoğrafı boş yere çevirmemek için. |
| `CLEAR_DIRECTION` | `1.3` | İki yan hâlden birinin puanı öbürünü bu kat geçerse yön doğrudan modelden alınır, yoksa OCR'a sorulur. Neden 1,3: 14 doğrulama görüntüsünde bu farkın üstündeki beş görüntünün beşinde model doğruydu; OCR bunlardan ikisinde yanılıyordu. |
| `DIRECTION_SAMPLES` | `8` | Baş aşağı mı diye okunan en çok yazı. Neden sınır: OCR işlemcide yavaş. |
| `MIN_TILT_DEG` | `4.0` | Bundan küçük eğim (derece) düzeltilmez. 14 doğrulama görüntüsünde bağlantı F1: düzeltmesiz 0,848; eşik 2: 0,857; 4: 0,860; 10: 0,858. Eşik 2'de kusursuz çıkan bir devre (C302, 2,7 derece) boş yere döndürülüp bozuluyordu. |

</details>

| İşlev | Satır | Ne yapar |
|---|---|---|
| `rotate` | 25 | Görüntüyü saat yönünün tersine döndürür; tuval büyür, boş kalan köşeler kâğıt rengiyle dolar. |
| `rotate_mask` | 39 | Tel maskesini (mürekkep 0, kâğıt 255) görüntüyle aynı biçimde döndürür; boş köşeler kâğıt olur. |
| `confidence_score` | 47 | Tespitlerin ne kadar "tanıdık" olduğu: güvenlerin kareleri toplamı. |
| `is_upside_down` | 52 | Yazılar ters çevrilince daha iyi okunuyorsa True. |
| `quarter_turn` | 66 | Yan duran fotoğrafı dik duruma getirecek dönüş: 0, 90 ya da 270 derece (saat yönünün tersi). |
| `wire_tilt` | 84 | Tellerin yataya/dikeye göre boyla ağırlıklı ortanca açısı (derece, -45..45; pozitif: görüntüde saat yönünde eğik). |

### `src/photo_check.py` (37 satır, 2 işlev)

**Katman:** 1 (bizim)

**Ne yapar:** Sonucu bozacak çekim kusurlarını (bulanık, karanlık, küçük, eleman yok) bulup uyarı verir; görüntüyü değiştirmez.

**Neden bu yöntem:**
- Bulanıklık için yaygın "Laplace varyansı > 100" kuralı bizim verimizde net ve bulanık fotoğrafları ayırmadı (net fotoğraflar 56–3442); kalem koyuluğuna bağlı. Laplace / gradyan oranı (ikinci türevin birinci türeve oranı) kenarın dikliğini ölçer, koyuluktan bağımsızdır.
- En keskin %0,5 piksele bakılır: çizgiler görüntünün küçük bir kısmı.

**Derste karşılığı:** Türev filtreleri (Sobel gradyanı, Laplace), keskinlik ölçüsü, yüzdelik istatistik.

**Ara çıktı:** Uygulamadaki uyarı kutusu.

<details><summary>Kritik parametreler</summary>

| Sabit | Değer | Neden |
|---|---|---|
| `CHECK_SIDE` | `1000` | Ölçüm bu uzun kenara küçültülerek yapılır. Neden: netlik ölçüsü çözünürlüğe bağlı; hepsi aynı ölçekte olsun. |
| `EDGE_PERCENTILE` | `99.5` | En keskin piksellere bakılır. Neden: çizgiler görüntünün küçük bir bölümü, ortalama kâğıdı ölçer. |
| `MIN_SHARPNESS` | `0.13` | Laplace / gradyan oranı bunun altındaysa bulanık. Neden oran: yaygın "Laplace varyansı > 100" kuralı kalem koyuluğuna göre değişiyor (net doğrulama fotoğraflarında 56-3442). Oran net 14 fotoğrafta 0,16-0,38; yapay bulanıklaştırılmışta 0,04-0,11. |
| `MIN_PAPER_LEVEL` | `75` | Kâğıdın gri düzeyi (ortanca). Doğrulamada en koyu kâğıt 97; %30 parlaklığa düşürülmüşlerde en çok 62. |
| `MIN_LONG_SIDE` | `800` | Uzun kenar (px). Neden: doğrulamada en küçük görüntü 987 px; 717 px'e küçültülen C302'de iki tel koptu. |

</details>

| İşlev | Satır | Ne yapar |
|---|---|---|
| `sharpness` | 17 | En keskin kenarlarda ikinci türevin birinci türeve oranı; kenar ne kadar dikse o kadar büyük. |
| `photo_warnings` | 24 | Kullanıcıya gösterilecek uyarılar (Türkçe metin listesi). |

### `src/wires.py` (536 satır, 28 işlev)

**Katman:** 3 (hazır tel kodu) + 1 (bizim girdi hazırlığı ve kurallar)

**Ne yapar:** Tellerin hangi eleman uçlarını birbirine bağladığını (düğümleri) çıkarır, renkli düğüm görselini çizer.

**Neden bu yöntem:**
- Tel parçaları ve uçlara bağlama hazır koddan (circuit-digitization, `best_candidate_v4` + `scale_completion`; yazarların 31 insan doğrulamalı görüntüsünde F1 0,884). Kendi tel takibimizi sıfırdan yazmak yerine ölçülmüş bir yöntemi aldık, girdisini ve çıktısını iyileştirdik.
- Girdi: hazır kodun kendi Sauvola eşiklemesi yerine bizim ikilimiz + defter çizgisi + kalem rengi + çizgili kâğıt temizliği (`cizgi_temiz`). Doğrulama F1 (YOLO): gri 0,581 → ikili_temiz 0,613 → … → 0,725.
- Yazılar bağlamaya verilmez ve silinir: tel uçlarını kendine çekiyordu.
- Kurallar (her biri doğrulamada ölçüldü): kesişim köprüsü; çift ve iç içe kutu ayıklama; kesişimdeki birleşim noktasını atma; saran kutuya uç vermeme; elemana değmeyen mürekkebi ve uçlara değen gerilim oklarını atma; uç eksenini tellerden bulma; kopuk mürekkebi izleme (`follow_ink`).
- Denendi, alınmadı: tel ucunu geri çekme (0,655 → 0,624), temizlikten önce mürekkep izleme (yanlış 65 → 215), daha kısa defter çizgisi silme.

**Derste karşılığı:** İkili görüntü, bağlantılı bileşen etiketleme, PCA ile doğru uydurma (hazır kod), uzaklık dönüşümü (kalınlık), graf ve birleşim-bul (düğüm birleştirme), IoU, HSV renk çemberi (düğüm renkleri).

**Ara çıktı:** `draw_nets`: her düğüm ayrı renk, bağlanmayan uç kırmızı (uygulamada Bağlantılar sekmesi, Streamlit 4. sekme).

<details><summary>Kritik parametreler</summary>

| Sabit | Değer | Neden |
|---|---|---|
| `CLASS_IDS` | `{"capacitor.polarized": 3, "capacitor.unpo…` | Bizim sınıf adımız → circuit-digitization sınıf numarası (core/component_classes.py). Mantık kapısı ve "diğer" için ayrı numara yok: "and" ve "unknown" en yakın karşılıklar (uç sayısı kısıtları bu sınıflarda gevşek). |
| `JOIN_STRATEGY` | `"scale_completion"` | Yayımlanan en iyi bağlama (insan doğrulamalı 31 görüntüde F1 0,88). |
| `USE_CROSSOVER` | `os.environ.get("WIRES_CROSSOVER", "0") == "1"` | Kesişimler (crossover) bağlamaya eleman olarak verilsin mi? Neden ayar: hazır kod kesişimi junction gibi bir uç noktası sayabiliyor; bu, kesişen iki teli yanlışlıkla birleştirebilir. Doğrulamada kapalı biraz daha iyi (F1 0,711 / 0,703). |
| `BRIDGE_CROSSINGS` | `True` | Kesişen telleri birleştirme (bizim kuralımız): teller kesişim kutusunda bölünerek çıkarılır, karşılıklı uçlar tek tel yapılır. Neden: kesişimsiz çıkarmada üstten geçen telin altındaki tel hiç bulunmuyordu (d7_C77'de 3 kopuk tel). |
| `BRIDGE_REACH` | `0.75` | Tel ucunun kesişim kutusuna en büyük uzaklığı (kutunun uzun kenarının katı); hazır kod telleri kutunun biraz dışında bitiriyor. |
| `BRIDGE_MAX_BEND` | `40` | Karşılıklı sayılan iki telin en büyük kırılması (derece). Neden 40: kesişen teller ~90° ayrık; 45'in altı eşleri karıştırmaz. |
| `DROP_NESTED` | `True` | İç içe kutu ayıklaması: küçük kutu bu oranda büyük kutunun içindeyse aynı yer iki kez tespit edilmiş sayılır. Neden IoU yetmez: iki transistörü birden saran kutunun her biriyle IoU'su 0,5'in altında (d7_C77'de fazladan Q4). |
| `PREFER_CROSSOVER` | `True` | Aynı yerde hem kesişim hem birleşim noktası kutusu varsa birleşim atılır. Neden: YOLO'nun NMS'i sınıf başına; birleşim kalınca köprüyle geçen iki tel birleşiyordu (C276'da 43 eleman tek düğümde). |
| `DROP_CONTAINERS` | `True` | Başka elemanları saran kutuya uç verilmez (trafo, röle, optokuplör). Neden: kutunun uçları içteki elemanların uçlarına yapışıp onları kısa devre ediyordu (C126, C108). |
| `DROP_ISLANDS` | `True` | Hiçbir elemana değmeyen mürekkep tel sayılmaz. Neden: gerilim okları iki ucun arasında, onlara değmeden durur (C126'da Ue, Ua). |
| `ISLAND_PAD_PX` | `3` | Mürekkebin kutuya değdi sayılması için pay; tespit kutusu çizimden 1-2 piksel dar kalabiliyor. |
| `DROP_VOLTAGE_ARROWS` | `True` | Uçlara değen gerilim oku da tel sayılmaz: bir ucu açık uçta, iki ucunda da başka tel var ve bir ucunda ok başı. Neden "başka tel" şartı: girişe gelen oklu gerçek telde o ucun tek teli odur. Ok başı, gövdeden ARROW_HEAD kat kalındır; gövdenin hiçbir yeri ARROW_SHAFT katı geçmez. Ölçülen: 3 gerçek okta başlar 7-9 kat, 57 gerçek telden koşulları sağlayan yok. |
| `ARROW_ZONE` | `2.0` | Ok başının arandığı bölge: uç kutusundan bu kadar kutu boyu. Ok başı, uç dairesiyle yakın boyda çiziliyor. |
| `ARROW_SAMPLES` | `120` | Tel boyunca kalınlık ölçülen nokta sayısı. |
| `POINT_REACH` | `1.0` | Tel ucu, uç ya da birleşim kutusuna en çok bu kadar (kutu boyunun katı) uzaksa ona bağlı sayılır. |
| `FIT_PIN_AXIS` | `True` | İki uçlu elemanda uç eksenini tellerin geldiği yandan belirle (bizim kuralımız). Neden: hazır kod dirençte kutunun en-boy oranına bakıyor (kareye yakın kutuda iki tel aynı uca bağlanıp kısa devre oluyordu), kaynak ve pilde hep dikey varsayıyor. |
| `PIN_REACH` | `0.25` | Tel ucunun kutuya en büyük uzaklığı (kutunun uzun kenarının katı); bundan uzaktaki uç başka elemanındır. |
| `PINS_ON_SHORT_EDGES` | `{"resistor", "inductor", "diode", "diode.l…` | hazır kodun uç kuralı |
| `AXIS_MARGIN` | `1.05` | Çokgenin eni/boyu bu kadar farklı yapılır; hazır kod yalnız hangisinin uzun olduğuna bakıyor. |
| `WIRE_INPUT` | `os.environ.get("WIRES_INPUT", "cizgi_temiz")` | Tel çıkarıcıya verilen görüntü: "gri" (hazır kodun Sauvola eşiklemesi), "ikili" (Aşama 3) ya da "ikili_temiz" (defter çizgileri silinmiş ikili). Doğrulama F1 (gerçek kutu, kesişimsiz): gri 0,687, ikili 0,696, ikili_temiz 0,711 → seçildi. "renkli_temiz" (Aşama 7b): en koyu kanal + kalem rengine göre ayıklama + defter çizgisi silme. 14 yerel doğrulama görüntüsünde F1 gerçek kutu 0,774 → 0,828, YOLO 0,698 → 0,795. "cizgi_temiz": kalem elemanlardan öğrenilir, çizgili kâğıtta defter çizgileri silinir (preprocessing.clean_paper). |
| `NOT_PEN` | `{"text", "junction", "terminal", "crossove…` | Kalemi öğrenirken kullanılmayan sınıflar. Neden: yazı başka renkte olabilir; noktalar küçük; entegrenin içi çoğunlukla boş. |
| `FOLLOW_INK` | `True` | Mürekkebi izleyerek kopuk düğüm birleştirme (follow_ink). Neden: hazır kod telleri düz parçalara bölüp uçlarını birleştiriyor; parçaların arasında mürekkep kesintisiz sürse de eğri yerlerde bağlantı kopabiliyor. |
| `FOLLOW_SAMPLES` | `9` | Her tel üzerinde bakılan nokta sayısı. |
| `FOLLOW_MIN_HITS` | `3` | Telin bir mürekkep öbeğine ait sayılması için o öbeğe düşmesi gereken nokta sayısı. |
| `FOLLOW_RADIUS_PX` | `3` | Noktanın çevresinde mürekkep aranan yarıçap (hazır kodun çizgileri mürekkepten 1-2 piksel kayabiliyor). |
| `NET_COLORS` | `24` | Görselde düğüm renklerinin sayısı (tekrar eder; komşu düğümler çoğunlukla farklı renkte). |
| `NON_CONDUCTIVE` | `{"text"}` | Yazılar bağlamaya eleman olarak verilmez; mürekkepleri silinir. Neden: yazı elektriksel değil, ama eleman sayılırsa tel uçlarını kendine çekip gerçek bağlantıyı koparabiliyor (C276 denemesinde görüldü). |
| `TEXT_ERASE_PAD` | `0.1` | Yazı kutusu silinirken her yana kutu boyunun bu oranı kadar pay (mürekkep kutudan taşabiliyor). |
| `OVERLAP_IOU` | `0.5` | Aynı elemana farklı sınıfla iki kutu konmuşsa (YOLO'nun NMS'i sınıf başına) düşük güvenli olan atılır. Neden 0,5: yaygın NMS eşiği; doğrulamada 0,3/0,5/0,7 aynı sonucu verdi (74 fazla kutudan 17-19'u gitti, doğru eşleşme kaybı 0). |
| `NOT_LISTED` | `{"junction", "crossover"}` | Uygulamadaki bağlantı listesinde gösterilmeyen sınıflar. Neden: birleşim noktası ve kesişim eleman değil, telin parçası; düğümler bunların üzerinden zaten birleşiyor (değerlendirme de yalnız elektriksel elemanların çiftlerini sayıyor). |
| `DRAW_THICKNESS` | `3` | Görseldeki çizgi kalınlığı (piksel, 1000 px'lik görüntü için; boyutla ölçeklenir). |

</details>

| İşlev | Satır | Ne yapar |
|---|---|---|
| `box_iou` | 103 | İki (x1, y1, x2, y2) kutusunun kesişim / birleşim oranı. |
| `overlapping_duplicates` | 111 | Sınıftan bağımsız çakışma ayıklaması: başka bir elemanla IoU'su eşiği aşan düşük güvenli kutuların sıraları (küme). |
| `inside_ratio` | 128 | inner kutusunun alanının ne kadarı outer kutusunun içinde (0-1). |
| `nested_duplicates` | 135 | Aynı sınıftan iç içe kutularda atılacakların sıraları (küme). |
| `junctions_on_crossings` | 155 | Kesişim kutusuyla çakışan birleşim noktalarının sıraları (küme). |
| `containers` | 162 | İçinde başka bir eleman olan "diğer eleman" kutularının sıraları (küme). |
| `duplicates` | 169 | Tel ve netlist aşamasında yok sayılan kutular: çakışanlar, iç içe olanlar (nested), köprüdeki birleşimler, saran kutular. |
| `drop_islands` | 179 | Mürekkebi hiçbir elemana ya da noktaya değmeyen telleri atar (gerilim oku, kâğıt çizgisi). |
| `wire_thickness` | 191 | Doğru boyunca mürekkep kalınlığı (piksel, ARROW_SAMPLES nokta). |
| `has_arrow_head` | 208 | Telin yalnız bir ucunda ok başı var mı? |
| `point_gap` | 225 | Noktanın kutuya uzaklığı (içindeyse 0). |
| `drop_voltage_arrows` | 230 | İki noktaya değen gerilim oklarını (U1, Ue) tellerden çıkarır. |
| `bridge_pairs` | 251 | Kesişim kutusunda karşılıklı duran tel çiftleri: [(tel i, i'nin uzak ucu, tel j, j'nin uzak ucu)], en düz olan önce. |
| `bridge_crossings` | 270 | Her kesişimde karşılıklı telleri tek düz tele çevirir. |
| `to_components` | 283 | Tespitleri hazır kodun eleman biçimine çevirir: [(sınıf no, 4 köşe, (x1, y1, x2, y2))]. |
| `wire_input` | 303 | Tel çıkarıcıya verilecek gri görüntü. |
| `erase_texts` | 327 | Yazı kutularını kutu çevresinin ortanca gri değeriyle boyar (kâğıt rengi). |
| `pin_axis` | 343 | Tellerin kutuya geldiği eksen: "dikey" (üst/alt), "yatay" (sol/sağ) ya da None (belirsiz). |
| `element_axes` | 355 | İki uçlu elemanların tellerden bilinen ekseni: {tespit sırası: "yatay"/"dikey"}; belirsizler yazılmaz. |
| `fit_pin_axis` | 362 | Bileşenin çokgenini, hazır kod uçları tellerin geldiği eksene koyacak biçimde değiştirir (uçların yeri kutu kenarında kalır). |
| `extract_nets` | 384 | Görüntü ve tespitlerden düğümleri çıkarır. |
| `ink_blobs` | 424 | Eleman kutuları silinmiş mürekkebin bağlantılı bileşen etiketleri (0 = zemin). |
| `wire_blobs` | 435 | Telin üzerinde durduğu mürekkep öbekleri: {öbek: nokta sayısı} (en az FOLLOW_MIN_HITS nokta). |
| `follow_ink` | 449 | Telleri aynı kesintisiz mürekkep üzerinde duran düğümleri birleştirir (katman 1, bağlantılı bileşen). |
| `net_color` | 479 | Düğüm numarasından ayırt edilebilir bir BGR rengi (HSV çemberinde altın oran adımı). |
| `draw_nets` | 490 | Telleri ve uçları ait oldukları düğümün rengiyle çizer; elemanları gri kutuyla gösterir. |
| `net_summary` | 509 | Uygulama için düğüm özeti: listelenen elemanlara 1'den numara verir, her düğümde hangi numaralı elemanlar olduğunu söyler. |
| `component_pairs` | 530 | Aynı düğümü paylaşan eleman çiftleri (değerlendirme ölçütü). |

### `src/roles.py` (252 satır, 15 işlev)

**Katman:** 1 (bizim kurallar) + yön modelinin çıktısını kullanır

**Ne yapar:** Her elemanın her ucunun rolünü bulur: anot/katot, +/−, baz/kollektör/emetör, op-amp girişleri ve çıkışı, akım kaynağının giren/çıkan ucu.

**Neden bu yöntem:**
- Hazır kodun uç adları (pin0, pin1) sabit konum, rol taşımaz. Rol, düğümün tellerinin kutuya değdiği noktanın, yön modelinin gösterdiği yöne ne kadar baktığından seçilir.
- Pil: uçtaki iki plakadan uzunu + uç (standart sembol kuralı); yön modeli kutu birkaç piksel kayınca karıştırıyordu (%92,6 → %95,0, 14 görüntü).
- Akım kaynağı: dairenin içinde daireye değmeyen en uzun parça oktur; ok başı olan uç daha geniştir (20/20, ayar aynı 5 sembolde). Daireyi ikiye bölüp mürekkep saymak denendi, 5'in 3'ünde belirsizdi.
- Op-amp "+": girişin hizasında dikey çizgi var mı; yoksa temel duruş (üst "−").
- Transistör emetörü `emitter.py`'de.

**Derste karşılığı:** Vektör ve iç çarpım (yön karşılaştırma), döndürme, bağlantılı bileşen, en uzun kesintisiz koşu (run-length).

**Ara çıktı:** Netlistte her uç `rol → düğüm`; yöntem (`model`, `plaka`, `ok`, `varsayilan`) uyarılarda yazılır.

<details><summary>Kritik parametreler</summary>

| Sabit | Değer | Neden |
|---|---|---|
| `CURRENT_SOURCES` | `{"current.dc", "current.ac"}` | Uçları: "giren" (okun kuyruğu), "cikan" (okun ucu). |
| `SOURCE_RIM` | `0.08` | Akım kaynağının oku, dairenin içinde ona değmeyen mürekkep parçasıdır: kutu kenarına bu orandan (kutu boyunun) yakın parça daire sayılır. |
| `SOURCE_ARROW_MIN` | `0.2` | Okun en küçük boyu (kutu boyunun oranı); altı leke sayılır. |
| `SOURCE_CENTER` | `0.1` | Ok kutusu dairenin merkezine en çok bu kadar uzak olabilir. Neden: kopuk çizilmiş dairenin yayı da ayrı bir parça oluyor. |
| `ARROW_MIN_RATIO` | `1.2` | Akım kaynağında ok başı olan uç, diğerinden en az bu kat geniş olmalı. Neden 1,2: %20'den küçük farklar çizim gürültüsü sayıldı. |
| `SIGN_WINDOW` | `(0.08, 0.40)` | "+" işareti araması: giriş ucunun hizasında, elemanın içine doğru bu aralıkta (kutu genişliğinin oranı) pencere. |
| `SIGN_MIN_VERTICAL` | `0.25` | Dikey çizgi sayılması için en az uzunluk (pencere yüksekliğinin oranı). Neden: "+"nın dikey kolu, "−"de yok. |
| `PLATE_MIN_RATIO` | `0.25` | Pil plakası: uçlara dik en uzun kesintisiz mürekkep, kutu boyunun en az bu oranı. Neden 0,25: tel ve leke bundan kısa kalır. |
| `PLATE_MIN_DIFFERENCE` | `1.15` | Uçtaki iki plakadan uzunu + ucudur; oran bundan küçükse karar verilmez, yön modeline bırakılır. Neden 1,15: elle çizimde eşit çizilmek istenen çizgilerde görülen fark kadar. Yerel denemede (8 pil, kaydırılmış kutularla 48 ölçüm) hepsi doğru. |

</details>

| İşlev | Satır | Ne yapar |
|---|---|---|
| `center` | 36 | Kutunun merkezi. |
| `point_box_distance` | 41 | Noktanın kutuya uzaklığı (içindeyse 0). |
| `attachment_points` | 48 | Elemanın bağlı olduğu her düğüm için temas noktası: {düğüm: (x, y)}. |
| `facing` | 64 | Düğümleri, temas noktasının merkezden verilen yöne ne kadar baktığına göre sıralar (en çok bakan önce). |
| `two_terminal_roles` | 76 | Kutuplu iki uçlu eleman: {rol: (düğüm, yöntem)}. |
| `arrow_vector` | 89 | Akım kaynağının içindeki okun yönü (birim vektör, y aşağı); bulunamaz ya da belirsizse None. |
| `current_source_roles` | 118 | Akım kaynağı: {"giren": okun kuyruğu yanındaki düğüm, "cikan": okun ucundaki}. |
| `longest_run` | 128 | Sütundaki en uzun kesintisiz mürekkep (piksel). |
| `battery_angle` | 134 | Pilin açısı: uçtaki iki plakadan uzunu + ucudur (standart sembol kuralı). |
| `element_angles` | 158 | Elemanların açıları: {sıra: (açı, güven)}. |
| `rotate_vector` | 169 | Görüntü koordinatlarında (y aşağı) vektörü saat yönünün tersine döndürür. |
| `transistor_roles` | 176 | Transistör: baz yön modelinden; emetör ok başından (emitter.py), belirsizse temel duruş (altta). |
| `has_vertical_stroke` | 192 | Giriş ucunun hizasında, elemanın içine doğru pencerede dikey çizgi ("+" işaretinin dikey kolu) var mı? |
| `opamp_roles` | 207 | Op-amp: çıkış birinci uca karşı yanda; girişler birinci uç yanındaki iki düğüm; "+" dikey çizgiden, yoksa varsayılan. |
| `assign_roles` | 231 | Bütün elemanlar için uç rolleri: {tespit sırası: {rol: (düğüm, yöntem)}}. |

### `src/emitter.py` (102 satır, 5 işlev)

**Katman:** 1 (bizim)

**Ne yapar:** Transistörde emetör bacağını ok başından bulur.

**Neden bu yöntem:**
- Eski yöntem (şerit mürekkebi) emetörle kollektörü sık karıştırıyordu. Yeni: sembol baz sola gelecek biçimde döndürülür → baz çubuğu (en uzun dikey mürekkep sütunu) → çubuktan çıkan iki bacak çizgisi → her bacak boyunca olağan kalınlığı aşan mürekkep (ok başı). Fazlası olan bacak emetör.
- Ayar 30/41 → 36/41, test 13/19 → 18/19 (gözle etiketlenmiş az örnek).
- Ok başı yoksa (HEAD_MIN) ya da iki bacak yakınsa karar verilmez, temel duruş varsayılır.
- Denendi, alınmadı: okun yönünden NPN/PNP (testte 10/19; "hepsi NPN" 15/19).

**Derste karşılığı:** İkili maske, sütun profili, doğru boyunca örnekleme, kayan pencere toplamı.

**Ara çıktı:** —

<details><summary>Kritik parametreler</summary>

| Sabit | Değer | Neden |
|---|---|---|
| `SIDE` | `120` | Sembolün uzun kenarı bu piksele getirilir; aşağıdaki piksel ölçüleri bu boya göredir. |
| `INK_LEVEL` | `100` | Boyutlandırmadan sonra mürekkep sayılan gri düzey (0-255). Neden yarıdan az: ince çizgi küçülünce soluyor. |
| `BAR_RANGE` | `(0.10, 0.75)` | Baz çubuğunun arandığı sütunlar (genişliğin oranı). Neden: sol uç baz teli, sağ uç çember ya da bacak dirseği. |
| `START_RANGE` | `(0.2, 0.8)` | Bacağın çubuktan çıkabileceği satırlar (yüksekliğin oranı). |
| `ANGLE_RANGE` | `(10, 75)` | Bacağın baz eksenine göre açısı (derece); 0 baz telinin, 90 çubuğun kendisidir. |
| `LEG_MIN` | `15` | Bundan kısa çizgi (piksel) bacak sayılmaz. |
| `HALF_WIDTH` | `8` | Bacağın iki yanında mürekkep sayılan uzaklık. Neden: daha genişi çember ve yakın yazıyı da sayıyor. |
| `HEAD_LENGTH` | `22` | Ok başının uzunluğu: fazla mürekkep bu uzunluktaki en dolu aralıkta toplanır. |
| `BAR_SKIP` | `0.08` | Bacağın çubuğa bitişik bu oranı atlanır. Neden: çubuğun kalınlığı fazla mürekkep gibi görünüyor. |
| `HEAD_MIN` | `30` | Ok başı sayılan en az fazla mürekkep (piksel). Ayar kümesinde 46 oktan 45'i 33 ve üstünde; ok yoksa karar verilmesin diye. |
| `MIN_RATIO` | `1.2` | İki bacağın puan oranı bundan küçükse karar verilmez (temel duruş varsayılır). |

</details>

| İşlev | Satır | Ne yapar |
|---|---|---|
| `upright_symbol` | 29 | Sembolü kırpar, bazı sola gelecek biçimde döndürür, uzun kenarını SIDE yapar. |
| `base_bar` | 40 | Baz çubuğunun sütunu: en uzun kesintisiz dikey mürekkebin olduğu sütun. |
| `find_leg` | 53 | Çubuktan üste (side = -1) ya da alta (1) giden en uzun mürekkepli doğru: ((x, y), (x, y)) ya da None. |
| `head_score` | 73 | Bacak boyunca, çizginin olağan kalınlığını (ortanca) aşan mürekkebin HEAD_LENGTH aralığındaki en büyük toplamı. |
| `emitter_side` | 91 | Emetör bacağı, baz soldayken üstte mi altta mı? |

### `src/orientation.py` (106 satır, 7 işlev)

**Katman:** 2 (bizim eğittiğimiz sınıflandırıcı) + 1 (açı kuralı)

**Ne yapar:** Yönü önemli elemanların açısını (0/90/180/270) eğittiğimiz sınıflandırıcıyla tahmin eder.

**Neden bu yöntem:**
- Kırpıntıyı dört yöne sınıflandırmak, açıyı doğrudan regresyonla bulmaktan kolay ve el çiziminde yeterli (test %96,7).
- Kare tamamlama kenar pikselleriyle: sınıflandırıcı kareye esnetirse en-boy oranı bozulur, ortadan kırparsa uç kaybolur.
- Tellerin geldiği eksen biliniyorsa model yalnız o eksendeki iki açıdan seçer.
- Hata ve düzeltme: CGHD'de yuvarlak kaynakların temel duruşu dikey (+ üstte); açı yanlış yorumlanıyordu (`our_angle`, 13 DC kaynakta doğru + ucu 1 → 12). Yön modelinin doğruluk ölçümü bunu göstermedi, çünkü tahmin de etiket de aynı kuraldaydı.

**Derste karşılığı:** Görüntü sınıflandırma, veri çoğaltma (döndürme), açı kuantalama.

**Ara çıktı:** —

<details><summary>Kritik parametreler</summary>

| Sabit | Değer | Neden |
|---|---|---|
| `ORIENTED_CLASSES` | `("diode", "diode.light_emitting", "capacit…` | Yönü önemli olan sınıflar (bizim 22 sınıflık adlarımız). Direnç, kondansatör, bobin gibi kutupsuzlar yönsüz. |
| `BOUNDARY_MARGIN_DEG` | `15` | Çapraz çizimler (ör. 45°) iki sınıfın arasında kalır; sınırdan bu kadar dereceden yakın etiketler eğitime alınmaz. Neden 15: doğrulamada gözle bakılan eğik diyotlar 30-60° aralığındaydı; sınırın ±15°'si belirsiz sayıldı. |
| `CROP_PAD_RATIO` | `0.15` | Kırpıntıya her yandan kutu boyunun bu oranı kadar pay eklenir. Neden: uçlara giden tel başlangıcı yönü belli eder. |
| `CROP_SIZE` | `160` | Kırpıntı kenarı (piksel). Neden 160: kutu kısa kenarının medyanı 1280 ölçekte ~40-60 px; 160 ince çizgiyi korur, hızlıdır. |

</details>

| İşlev | Satır | Ne yapar |
|---|---|---|
| `angle_bin` | 33 | CGHD rotation değerini (derece, saat yönünün tersi) 0/90/180/270'e yuvarlar; çapraza yakınsa None. |
| `square_crop` | 41 | Kutuyu paylı kırpar, kısa kenarı kenar pikselleriyle doldurarak kareye tamamlar ve boyutlandırır. |
| `rotate_sample` | 59 | Kırpıntıyı saat yönünün tersine 90°×k döndürür, etiketi de aynı kadar kaydırır (eğitim verisini 4 katına çıkarmak için). |
| `first_direction` | 67 | Birinci ucun (anot, +, baz) elemanın merkezinden bakışla görüntüdeki yön birim vektörü (x sağa, y aşağı). |
| `load_model` | 77 | Eğitilmiş yön sınıflandırıcısını yükler (Ultralytics sınıflandırma modeli). |
| `our_angle` | 83 | Modelin (CGHD kuralındaki) açısını birinci ucun solda başladığı ortak kurala çevirir. |
| `predict_angles` | 88 | Yönü önemli elemanların açısını tahmin eder. |

### `src/ocr.py` (483 satır, 32 işlev)

**Katman:** 3 (hazır PaddleOCR, bizim ince ayarımız) + 1 (değer kuralları ve bağlama)

**Ne yapar:** Yazı kutularını okur, okunanı elektriksel değere çevirir ve doğru elemana bağlar.

**Neden bu yöntem:**
- PaddleOCR'ın yalnız tanıma modeli: yazının yerini YOLO buluyor. EasyOCR'da Ω ve µ yok (test tam eşleşme 0,172 / 0,593).
- İnce ayarlı model (76.424 kırpıntı, eğitim+doğrulama çizerleri): uçtan uca değer doğruluğu 0,581 → 0,820. İşlemcide 3 kat yavaştı; neden alt normal sayılar, `flush_denormals` ile 67,9 → 10,4 sn.
- Değer kuralları yalnız eğitim okumalarından çıkarıldı (hazır modelde 0,468 → 0,596). Birimsiz sayı elemanın türüne göre yorumlanır, ama en çok iki anlamlı rakam (OCR "Ω"yi "2" okuyor).
- Bağlama: Macar algoritması (`assign_global`), açgözlü yöntem alt alta dizili benzer elemanlarda çapraz bağlıyordu (6 → 2 hata).
- Denendi, alınmadı: "U2 op-amp'a bağlanmasın" kuralı (eğitimde çoğu U yazısı gerçekten entegre adı).

**Derste karşılığı:** Optik karakter tanıma, düzenli ifadeler, SI ön ekleri, atama problemi (Macar algoritması), Levenshtein uzaklığı (değerlendirmede).

**Ara çıktı:** `pipeline.draw_values`: eleman numaraları ve bağlanan yazılara giden çizgiler (Değerler sekmesi, Streamlit 3. sekme).

<details><summary>Kritik parametreler</summary>

| Sabit | Değer | Neden |
|---|---|---|
| `CROP_PAD_RATIO` | `0.0` | Kırpıntıya eklenen kenar boşluğu (kutunun kısa kenarının oranı). Neden 0: eğitim çizerlerinden 1500 yazıda en yüksek tam eşleşme (0: %60,0; 0.1: %58,7; 0.35: %51,5). Boşluk, komşu kabloları ve harfleri de kırpıntıya sokuyor. |
| `TALL_RATIO` | `1.5` | Yüksekliği genişliğinin bu katını aşan kırpıntı dönük yazı olabilir; 90 derece döndürülmüş hâlleri de okunur. |
| `PADDLE_MODEL` | `"PP-OCRv6_medium_rec"` | Neden bu model: PP-OCRv6'nın varsayılan tanıma modeli; karakter listesinde Ω ve µ var (EasyOCR'ınkinde yok). |
| `FINE_TUNED_DIR` | `Path(__file__).resolve().parents[1] / "mod…` | İnce ayarlanmış modelin klasörü (inference.json/.pdiparams/.yml; Kaggle 6 çıktısı). Klasör yoksa resmî model kullanılır. Neden varsayılan ince ayar: testte (YOLO kutusu) doğru değer 0,581 → 0,820 (Aşama 5c, Kaggle 7). |
| `SAME_CHARS` | `str.maketrans({"Ω": "Ω", "μ": "µ", "，": ",…` | Aynı görünen Unicode karakterleri tek biçime indirir (Ohm işareti → Yunanca omega, Yunanca mü → mikro işareti). |
| `PREFIXES` | `{"p": 1e-12, "P": 1e-12, "n": 1e-9, "µ": 1…` | SI ön ekleri. P piko sayılır (eğitim etiketlerinde "22P" gibi 80 yazı var, peta anlamsız). K ve k ikisi de kilo: el yazısında ayırt edilemiyor, devre şemalarında kelvin geçmiyor. |
| `NUMBER` | `r"(?P<sign>[+-]?)(?:(?P<int>\d+)(?:[.,](?P…` | "4.7", "47" ya da ".47" (".47µF" etiketlerde yaygın) |
| `INFIX_RE` | `re.compile(r"^(?P<int>\d{1,3})(?P<prefix>[…` | 4k7, 2n2, 4R7 gibi ön ekin ondalık ayırıcı olduğu yazım. Neden en çok 2 hane: 1N4148 gibi parça adları değer sanılmasın. |
| `DIGIT_LOOKALIKES` | `str.maketrans({"O": "0", "o": "0", "Q": "0…` | Rakama benzeyen harfler. Yalnız metin başka türlü değere çevrilemiyorsa ve sonuç geçerli bir değer oluyorsa uygulanır. |
| `MISREAD_RULES` | `[(re.compile(pattern), fixed) for pattern,…` | OCR'ın tipik birim hataları: (desen, düzeltilmiş hâli). Yalnız OCR çıktısına uygulanır. Her kural eğitim çizerlerinin okumalarından çıkarıldı ve desenin gerçek bir yazım olup olmadığı eğitimdeki 72 bin etikette sayıldı (parantezde). |
| `LETTER_ONLY_RE` | `re.compile(r"^([OolIisSzZ]+)([kK]\|[nuµp]F\|…` | Hiç rakam içermeyen okumalar ("lok" → 10k) yalnız bu eklerle düzeltilir. Neden: "OR", "SR" gibi gerçek yazılar bozulmasın. |
| `BARE_RE` | `re.compile(r"^(?:\d+(?:[.,]\d+)?\|[.,]\d+)$")` | Birimsiz sayılar (parse_bare). Eğitim etiketlerinde dirence en yakın birimsiz sayılar çoğunlukla değer (470, 100, 330, 220); 1-16 arası ise entegre bacak numarası. Neden 20: bacak numaraları bunun altında. Kondansatörde yalnız ondalıklı küçük sayılar ("0,1", ".047"). |
| `MAX_BARE_DIGITS` | `2` | Birimsiz sayıda en çok bu kadar anlamlı rakam olabilir. Neden 2: standart direnç değerleri (E24: 47, 560, 4.7) iki rakamlıdır; OCR "680Ω"yi "6808", "100Ω"yi "1009" okuyor, bu kural onları eliyor. |
| `MAX_BARE_MICROFARAD` | `10` | Neden: "0,22", "4,7" µF yazımı; daha büyüğü pF da olabilir, belirsiz. |
| `CLASS_UNIT` | `{"resistor": "Ω", "capacitor.unpolarized":…` | Eleman sınıfı → kabul edilen birim. Neden: en yakın eleman yanlış olabilir, ama farad bir dirence ait olamaz. |
| `PREFIX_UNITS` | `{"k": {"Ω"}, "K": {"Ω"}, "M": {"Ω"}, "p": …` | Birimi yazılmamış değerlerde ön ekin uyduğu birimler ("10k" yalnız direnç, "10n" kondansatör ya da bobin olabilir). |
| `REF_CLASSES` | `{"R": {"resistor"}, "P": {"resistor"}, "RV…` | Eleman adının harf kısmı → sınıflar (R1 → direnç). Şemalarda yaygın adlandırma. |
| `REF_FIXES` | `[(re.compile(r"^(R\|C\|L\|D\|Q\|T\|U\|S\|IC\|SW)[Il…` | Eleman adlarında rakam yerine okunan harfler: DI → D1, CS → C5. V hariç (VI 41 kez gerçek yazı), S → 5 yalnız C ve D'de (RS 112 kez gerçek yazı). 1C3 → IC3. |
| `NOT_COMPONENTS` | `{"text", "junction", "crossover", "terminal"}` | Değer ya da ad taşımayan sınıflar; yazılar bunlara bağlanmaz. |
| `MATCH_METHOD` | `os.environ.get("OCR_MATCH_METHOD", "genel")` | Bağlama yöntemi: "genel" (Macar algoritması) ya da "acgozlu". Neden genel: doğrulama çizerlerinde (480 görüntü) iki yöntem 22 yazıda ayrıştı; incelenen bütün ayrışmalarda genel doğruydu. Testte (elle bakılan 10 görüntü) yanlış bağlantı 6 → 2. |
| `TIE_WEIGHT` | `1e-3` | Genel atamada eşitlik bozucu: kenar uzaklığı eşitse (ikisi de değiyorsa) merkezi yakın olan seçilsin. Küçük olmalı ki kenar uzaklığını ezmesin. |
| `FORBIDDEN_COST` | `1e12` | Aday olmayan çiftin bedeli. Neden sonlu: linear_sum_assignment sonsuz bedelle her durumda çalışmıyor. |
| `CONTEXT_MARGIN` | `float(os.environ.get("OCR_CONTEXT_MARGIN",…` | Bağlamlı çözmede pay (log olasılık): elemana uyan aday en olası okumadan en çok bu kadar düşükse seçilir. 0 = kapalı. Neden 3: doğrulamada ince ayarlı modelle doğru değer 0,930 → 0,944, yanlış 0,041 → 0,039 (5'te yanlış arttı). Testte bir kez: doğru +1,4 puan, yanlış +0,3 puan (küçük ve karışık katkı; Aşama 5c). Kapatmak için OCR_CONTEXT_MARGIN=0. |
| `MAX_MATCH_DISTANCE` | `1.5` | Yazı elemandan en fazla bu kadar uzakta olabilir (elemanın uzun kenarının katı). Neden: uzak yazı başka bir şeye aittir. |

</details>

| İşlev | Satır | Ne yapar |
|---|---|---|
| `crop_text` | 97 | Yazı kutusunu kenar boşluğuyla keser. |
| `rotations` | 111 | Okunacak yönleri döndürür: {açı: kırpıntı}. |
| `load_paddle` | 120 | PaddleOCR'ın yalnız tanıma modelini yükler. |
| `flush_denormals` | 127 | İşlemcide alt normal (sıfıra çok yakın) sayıları sıfır sayar (flush-to-zero), varsa PyTorch üzerinden. |
| `read_paddle` | 142 | Kırpıntıları PaddleOCR ile okur. |
| `read_paddle_topk` | 150 | read_paddle gibi okur; ayrıca her kırpıntının adım başına en olası K karakterini döndürür (ctc.compress). |
| `paddle_characters` | 173 | Modelin karakter listesi (0: blank). |
| `reading_variants` | 178 | Kuralların bir okuma için önerdiği düzeltilmiş metinler (birim hataları, rakama benzeyen harfler, ad düzeltmeleri). |
| `nearby_classes` | 191 | Yazı kutusunun bağlanabileceği uzaklıktaki eleman sınıfları (match_texts ile aynı sınır). |
| `fits_context` | 197 | Metin yakındaki elemanlardan birine değer ya da ad olarak bağlanabilir mi? |
| `decode_in_context` | 203 | Bağlamlı çözme: okuma yakındaki elemana uymuyorsa CTC adayları arasından uyanı arar. |
| `load_easyocr` | 216 | EasyOCR'ın yalnız tanıma modelini yükler (karşılaştırma için). |
| `read_easyocr` | 222 | Kırpıntıları EasyOCR ile okur. |
| `pick_rotation` | 232 | Aynı kırpıntının farklı yönlerdeki okumalarından birini seçer. |
| `normalize_text` | 241 | Boşlukları atar ve aynı görünen Unicode karakterleri birleştirir. |
| `apply_rules` | 246 | Uyan ilk düzeltme kuralını uygular. |
| `parse_strict` | 254 | Metni düzeltme yapmadan değere çevirir. |
| `parse_value` | 275 | Okunan metni elektriksel değere çevirir; tipik OCR hatalarını düzeltir. |
| `parse_bare` | 295 | Birimsiz sayıyı elemanın sınıfına göre değere çevirir: direncin yanındaki "470" → 470 Ω, kondansatörün yanındaki "0,1" → 0,1 µF. |
| `read_value` | 313 | Bir elemana bağlanmış yazının değeri: birimliyse parse_value, değilse parse_bare. |
| `same_value` | 318 | İki değer aynı mı? |
| `parse_reference` | 326 | Eleman adını (R1, C2) ayrıştırır. |
| `value_fits_class` | 335 | Değerin birimi (yoksa ön eki) bu eleman sınıfına uyuyor mu? |
| `box_distance` | 343 | İki kutu arası uzaklık. |
| `candidate_pairs` | 350 | Türü uyan ve yeterince yakın (yazı, eleman) çiftleri. |
| `assign_greedy` | 367 | En yakın çiftten başlayarak atar (eşitlikte merkezi yakın olan önce). |
| `assign_global` | 378 | Bütün atamaları birlikte seçer: önce bağlanan yazı sayısı en çok, sonra toplam uzaklık en az (Macar algoritması). |
| `bare_matches` | 400 | Boşta kalan birimsiz sayıları, en yakın elemanları direnç ya da kondansatörse ve değeri yoksa ona bağlar: [(i, j, "deger", uzaklık)]. |
| `match_texts` | 421 | Yazıları elemanlara atar. |
| `format_value` | 434 | Değeri okunur yazar: 4700 ve resistor → "4.7 kΩ". |
| `read_texts` | 444 | Tespitlerdeki text kutularını PaddleOCR ile okur. |
| `assign_values` | 467 | Okunan yazıları elemanlara bağlar. |

### `src/ctc.py` (112 satır, 6 işlev)

**Katman:** 1 (bizim algoritma, hazır OCR'ın olasılıkları üzerinde)

**Ne yapar:** OCR'ın her zaman adımındaki karakter olasılıklarından alternatif okumalar üretir ve puanlar (bağlamlı çözme).

**Neden bu yöntem:**
- Okuma yanındaki elemana uymuyorsa (direncin yanında "nF"), görüntüyle de uyuşan başka bir okuma aranır. Kuralın önerisini körü körüne uygulamak yerine CTC ileri algoritmasıyla görüntüdeki olasılığı ölçülür.
- Pay (3 log olasılık) doğrulamada seçildi. Katkı küçük: testte doğru +1,4–1,8 puan, yanlış +0,3–0,4 puan.
- İleri algoritma küçük örneklerde kaba kuvvetle birebir aynı sonucu verdi (doğruluk denetimi).

**Derste karşılığı:** CTC (bağlantısal zamansal sınıflandırma), dinamik programlama (ileri algoritma), ışın araması, log olasılık.

**Ara çıktı:** —

<details><summary>Kritik parametreler</summary>

| Sabit | Değer | Neden |
|---|---|---|
| `TOP_K` | `5` | Adım başına saklanan karakter sayısı. Neden 5: olasılığın neredeyse tamamı ilk birkaç karakterde. |
| `BEAM_WIDTH` | `10` | Işın aramasında tutulan aday sayısı. |
| `MIN_PROB` | `1e-8` | Saklanmayan karakterlere verilen en düşük olasılık (log(0) olmasın). |
| `TRAILING_BLANK` | `0.999` | Sondaki bu kadar emin "boş" adımlar atılır (toplu okumadaki dolgu; olabilirliği değiştirmez). |
| `BLANK` | `0` | PaddleOCR karakter listesinde 0. sıra "blank". |

</details>

| İşlev | Satır | Ne yapar |
|---|---|---|
| `compress` | 20 | (T, C) olasılık tablosunu adım başına en olası k karaktere indirir. |
| `emission_table` | 30 | Adım başına {karakter: log olasılık} ve saklanmayanlar için taban log olasılığı. |
| `log_likelihood` | 38 | CTC ileri algoritması: label (karakter sırası numaraları) metninin bu görüntüden çıkma log olasılığı. |
| `beam_search` | 63 | CTC önek ışın araması (yalnız saklanan K karakter üzerinde). |
| `candidates` | 89 | Aday metinler ve log olasılıkları: ışın araması + her ışın adayının kural düzeltmeleri (CTC ile yeniden puanlanır). |
| `choose` | 105 | En olası metni ya da ona `margin` (log olasılık) kadar yakın olup accept(metin) koşulunu sağlayan en iyi adayı seçer. |

### `src/supply.py` (113 satır, 6 işlev)

**Katman:** 1 (bizim kurallar)

**Ne yapar:** Açık uçların yanındaki "GND", "+12V" gibi yazıları besleme bilgisine çevirir; yukarı bakan besleme okunu toprak sanmaz; yanında "+3.7V" yazan kondansatörü pil yapar.

**Neden bu yöntem:**
- CGHD çizimlerinin çoğunda besleme sembol değil yazıyla belirtiliyor; yazılar kullanılmazsa netlistte kaynak ve 0 düğümü yok (topraksız devre testte 25 → 11).
- Besleme oku: model yukarı bakan oku toprak sınıfına koyuyordu, bütün beslemeler 0'da birleşiyordu. Teli alttan giren kutu açık uç sayılır (53 kutuda 10 değişti, 10'u da gerçekte toprak değil).
- Pil: tek çizgi çiftli pil ile kondansatör aynı görünüyor; doğrulamada 39 pil düzeldi, 0 kondansatör bozuldu (hepsi çizer 26; testte kazanç yok).

**Derste karşılığı:** Düzenli ifade, yakınlık araması, satır profili.

**Ara çıktı:** Temiz şemada açık uçların yanındaki besleme yazıları.

<details><summary>Kritik parametreler</summary>

| Sabit | Değer | Neden |
|---|---|---|
| `NAMED_RE` | `re.compile(r"^(\+?VCC\|\+?VDD\|\+VOLTS?\|V\+\|…` | Adı yazılıp gerilimi yazılmayan besleme: "VCC", "+VOLTS", "V+". Gerilim varsayılır ve netlistte işaretlenir. |
| `VOLTAGE_RE` | `re.compile(r"^(?:([+-])(\d+(?:[.,]\d+)?)(?…` | Gerilimi yazılı besleme: "+12V", "-15V", "12V", "+12", "+9VDC". Birimsiz sayı ancak işaretliyse sayılır ("12" bacak no olabilir). |
| `SIGNED_VOLTAGE_RE` | `re.compile(r"^\+\d+(?:[.,]\d+)?V$", re.IGN…` | İşaretli ve birimli gerilim: "+3.7V" (pil ayırt etmede; batteries_from_text). |
| `MAX_SUPPLY` | `60` | Bundan büyük gerilim (V) DC besleme sayılmaz. Neden 60: açık uçtaki "230V" şebeke gerilimidir (AC); şemalardaki DC beslemeler 3-48 V. |
| `REACH` | `1.5` | Yazı ile açık uç arası en büyük uzaklık (yazı kutusunun uzun kenarının katı). Neden 1,5: doğrulama görüntülerinde besleme yazıları bu uzaklığın içinde; daha uzağı başka elemanın değeri olabiliyor. |
| `ARROW_STRIP` | `(0.07, 0.35)` | Yukarı bakan besleme oku: telin arandığı şeridin kutudan uzaklığı ve bitişi (kutunun uzun kenarının oranı) ile yanlardan atılan pay (en oranı). Neden 0,07-0,35: kutu çizgiye tam oturmuyor, dibi atlanır; daha uzağa bakılırsa komşu elemana değilir. Neden 0,25: yandan geçen teller sayılmasın. |

</details>

| İşlev | Satır | Ne yapar |
|---|---|---|
| `parse_supply` | 30 | Yazıyı besleme bilgisine çevirir: {"tur": "toprak"} ya da {"tur": "kaynak", "gerilim": V veya None}; değilse None. |
| `wire_share` | 44 | Verilen dikdörtgende mürekkep olan satırların oranı (0-1). |
| `arrows_to_terminals` | 50 | Teli alttan giren "toprak" kutularını açık uca (terminal) çevirir. |
| `batteries_from_text` | 69 | Yanında "+3.7V" gibi işaretli gerilim yazan kondansatörleri pile çevirir. |
| `terminal_supplies` | 90 | Besleme yazısı bağlanan açık uçlar: {açık uç sırası: besleme bilgisi}. |
| `supply_nodes` | 97 | Besleme yazılarını en yakın açık ucun düğümüne bağlar. |

### `src/netlist.py` (350 satır, 19 işlev)

**Katman:** 1 (bizim)

**Ne yapar:** Elemanlar + değerler + düğümler + roller → SPICE metni, JSON, malzeme listesi ve uyarılar.

**Neden bu yöntem:**
- Okunamayan değer uydurulmaz: `.param` ile varsayılan konur, satır "VARSAYILAN" diye işaretlenir.
- 0 düğümü: toprak / "GND" → ilk kaynağın − ucu → en kalabalık düğüm.
- Topraktan kopuk düğüm SPICE'ı çözümsüz bırakır; uyarı yazılır ve yalnız o zaman 1 TΩ kaçak direnç (`rshunt`) eklenir.
- Hiçbir tele değmeyen eleman öbekleri atılır (ok, harf gibi yanlış tespitler).
- Transistör tipi yalnız okunan parça adından; ok yönünden ölçüm denendi ve alınmadı. Op-amp ideal bağımlı kaynakla (kazanç 1e5).

**Derste karşılığı:** Graf → devre (düğüm analizi), SPICE sözdizimi, çalışma noktası analizi.

**Ara çıktı:** `.cir`, JSON, malzeme listesi (CSV) indirmeleri; uygulamada Netlist sekmesi.

<details><summary>Kritik parametreler</summary>

| Sabit | Değer | Neden |
|---|---|---|
| `DEFAULT_VALUES` | `{"R": 1e3, "C": 1e-6, "L": 1e-3, "V": 5.0,…` | Değer okunamazsa konan varsayılanlar. Neden bu değerler: yaygın ders devrelerinde tipik büyüklükler; çalışma noktası analizi çözülebilsin diye. Hepsi çıktıda "VARSAYILAN" diye işaretlenir. |
| `SPICE_SUFFIXES` | `(("T", 1e12), ("G", 1e9), ("Meg", 1e6), ("…` | SPICE ön ekleri (SPICE'ta "M" mili demektir; mega "Meg"). |
| `PNP_PART_RE` | `re.compile(r"^(BC55[6-9]\|BC560\|BC32[78]\|BC…` | Bilinen PNP parça adları (OCR'ın okuduğu yakındaki yazıdan). Neden liste: ok yönünü çizimden çıkarmak güvenilmez; ders şemalarında parça adı sık yazılıyor. Listede yoksa NPN varsayılır (uyarıyla). |
| `PART_RE` | `re.compile(r"^(TIP\|BC\|BD\|BF\|2N\|MJE?\|S8\|S9)…` | Transistör parça adı biçimi (PNP listesinde yoksa NPN demektir). Neden: TIP31C gibi bilinen bir ad okunmuşsa NPN de ölçülmüş sayılır; hiçbir ad okunmamışsa NPN yalnız varsayımdır (uyarı yazılır). |
| `PART_SEARCH_DISTANCE` | `1.5` | Yakındaki parça adı araması: transistör kutusunun uzun kenarının bu katı kadar uzaklık. |
| `MODELS` | `{"DMOD": ".model DMOD D", "QNPN": ".model …` | Varsayılan modeller (ad → satır). Neden genel modeller: parça adı çoğu şemada yok; çalışma noktası için yeterli. |
| `NGSPICE_ERRORS` | `(("bos_devre", r"pl_dvecs != null"), ("kis…` | ngspice günlüğündeki hata türleri (sırayla aranır; ilk uyan yazılır). "error = 7" hariç: MOS model tablosunun olağan çıktısı. |
| `SKIPPED_NAMES` | `{"other_component": "Tanınmayan bir eleman…` | Simülasyona girmeyen iki uçlu sınıfların uyarıda yazılan adları. |
| `RSHUNT_LINE` | `".options rshunt=1e12"` | Her düğüme toprağa 1 TΩ ekler. Neden: boşta düğüm varken çözüm bulunabilsin; devre akımlarını ölçülebilir biçimde değiştirmez. Hatayı gizlememesi için yalnız boşta düğüm varken ve uyarıyla eklenir. |
| `OPAMP_SUBCKT` | `(".subckt OPAMP arti eksi cikis", "E1 ciki…` | İdeal op-amp: girişler arası farkı 1e5 kazançla çıkışa veren bağımlı kaynak (besleme uçları yok sayılır). |
| `PIN_ORDER` | `{"R": ("u1", "u2"), "L": ("u1", "u2"), "C"…` | SPICE satırındaki uç sırası (rol adlarıyla). Kutupsuz iki uçlularda u1, u2. |

</details>

| İşlev | Satır | Ne yapar |
|---|---|---|
| `spice_number` | 51 | Sayıyı SPICE yazımına çevirir: 4700 → "4.7k", 1e-6 → "1u", 2e6 → "2Meg". |
| `text_labels` | 61 | OCR yazılarından her elemanın adı ve değeri: {tespit sırası: {"ad", "deger"}} (ocr.match_texts ile). |
| `transistor_type` | 76 | Yakında okunan parça adından transistör tipi: "pnp", "npn" (bilinen ad) ya da None (ad okunmadı). |
| `classify_log` | 85 | ngspice günlüğünden sonuç: "basarili" ya da hata türü. |
| `node_names` | 94 | Düğüm numarası → SPICE adı. |
| `element_name` | 123 | OCR adı uygunsa onu (R1), değilse sıradaki boş adı verir; adlar tekil kalır. |
| `value_text` | 143 | Elemanın SPICE değer alanı ve kaynağı ("ocr" / "elle" / "varsayilan"). |
| `model_name` | 155 | Yarı iletken elemanın model adı (D, Q, M için); diğerlerinde boş. |
| `build_element` | 164 | Tek elemanın netlist kaydı: {"ad", "sinif", "uclar": {rol: düğüm adı}, "deger", "kaynaklar", "uyarilar", "satir"}. |
| `unwired_elements` | 197 | Hiçbir tele değmeyen eleman öbekleri: sıra kümesi. |
| `supply_lines` | 217 | Besleme yazılarından kaynak satırları: ([satır], [uyarı]). |
| `build` | 233 | Bütün netlist: {"elemanlar", "atlananlar", "uyarilar", "besleme" (yazılardan eklenen kaynak satırları), "spice"}. |
| `spice_text` | 268 | SPICE metni: başlık, uyarılar, parametreler, elemanlar, modeller, op-amp alt devresi, .op analizi. |
| `floating_nodes` | 280 | 0 düğümüne doğru akım yolu olmayan SPICE düğümleri (sıralı liste). |
| `open_circuit_warnings` | 303 | Simülasyona girmeyen ama iki ayrı düğüme bağlı elemanlar (ampermetre, anahtar, lamba) için uyarılar. |
| `floating_warning` | 316 | Topraktan kopuk düğüm varsa uyarı listesi (en çok bir metin): düğümler ve onlara bağlı elemanlar. |
| `bill_of_materials` | 326 | Malzeme listesi: [{"ad", "sinif", "deger", "deger_kaynagi"}], ada göre sıralı. |
| `count_parts` | 332 | Adetli malzeme listesi: [{"sinif", "deger", "adet", "adlar"}]. |
| `to_json` | 341 | Netlistin JSON metni: elemanlar (ad, tür, değer, uç → düğüm) ve düğümler (düğüm → bağlı uçlar, "R1.u1" biçiminde). |

### `src/schematic.py` (364 satır, 19 işlev)

**Katman:** 1 (bizim)

**Ne yapar:** Çıkarılan devreyi, elemanlar fotoğraftaki yerinde kalacak biçimde standart sembollerle yeniden çizer.

**Neden bu yöntem:**
- Kullanıcı sonucu fotoğrafla yan yana görüp hatayı bulabilsin diye yerleşim korunur.
- Çizimin genel eğimi geri alınır; yatay/dikeye yakın teller en küçük kareler ile hizalanır (elemanlar yerinden olabildiğince az oynar).
- Aynı düğümün kopuk parçaları en yakın uçlarından bağlanır: şema netlistle aynı bağlantıları göstersin.
- Okunamayan değer "?" yazılır.

**Derste karşılığı:** Afin dönüşüm (döndürme matrisi), en küçük kareler, kenar yumuşatma (büyük çizip küçültme).

**Ara çıktı:** Temiz şema PNG (Netlist sekmesi; orijinalle yan yana).

<details><summary>Kritik parametreler</summary>

| Sabit | Değer | Neden |
|---|---|---|
| `UNIT_PX` | `110` | Sembol boyunun çıktıdaki karşılığı (piksel). Neden: yazılar ve uçlar telefon ekranında da okunuyor. |
| `MAX_SIDE_PX` | `2400` | Çıktının en büyük kenarı; büyük şemalarda sembol boyu buna göre küçülür. |
| `OVERSAMPLE` | `2` | Kenar yumuşatma: bu kat büyük çizilip küçültülür (PIL çizgileri yumuşatmıyor). |
| `MARGIN` | `0.9` | Çizimin çevresindeki boşluk (sembol boyu). |
| `FONT_SIZE` | `0.17` | Yazı boyu (sembol boyunun oranı). |
| `SNAP_REACH` | `0.5` | Tel ucu bu uzaklıktaki (sembol boyunun oranı) aynı düğümdeki nesneye bağlanır; daha uzaktaysa serbest köşedir. |
| `CORNER_MERGE` | `0.3` | Bu kadar yakın serbest köşeler tek köşe sayılır. |
| `STRAIGHT_DEG` | `30` | Tel yataydan/dikeyden en çok bu kadar sapıyorsa düzeltilir (derece). Neden 30: eğik çekilmiş C77 çiziminde sapma ~17°. |
| `KEEP_WEIGHT` | `3.0` | Telin kendi yönündeki boyunu koruma ağırlığı; hizalama elemanı telin öbür yanına atmasın diye. |
| `MIN_WIRE` | `0.15` | Düzeltmeden sonra tel en az bu kadar uzun kalsın (sembol boyu). |
| `ALIGN_WEIGHT` | `30.0` | Hizalama denklemlerinin, "yerinde kal" denklemlerine göre ağırlığı. |
| `MIN_UNIT_RATIO` | `0.02` | Eleman hiç yoksa sembol boyu için görüntü kenarının oranı. |
| `POINT_CLASSES` | `{"junction", "terminal", "crossover"}` | sembolü olmayan, tek noktalı nesneler |

</details>

| İşlev | Satır | Ne yapar |
|---|---|---|
| `unit_size` | 35 | Sembol boyu (özgün piksel): çizilecek elemanların ortanca uzun kenarı. |
| `axis_direction` | 42 | Vektörün en yakın ana yönü: (±1, 0) ya da (0, ±1). |
| `pin_matrix` | 48 | Temel duruşu (birinci uç solda) çizimdeki duruşa çeviren 2x2 matris. |
| `element_pins` | 60 | Elemanın sembol matrisi ve uçları: (matris, [(düğüm, birim konum)]). |
| `drawn_wires` | 92 | Çizimde gerçekten bulunan teller: [(tel, düğüm)]. |
| `tilt_matrix` | 101 | Çizimin genel eğimini geri alan 2x2 dönme matrisi. |
| `build_objects` | 115 | Çizilecek nesneler (level: tilt_matrix): {sıra: {"sinif", "xy", "matris", "uclar": [(düğüm, birim konum)], "kutu"}}; konumlar sembol boyu biriminde. |
| `attach_end` | 137 | Tel ucunu nesne ucuna ya da serbest köşeye bağlar. |
| `build_links` | 159 | Teller → [(nesne, uç, nesne, uç, eksen)]; eksen "yatay", "dikey" ya da None (çapraz). |
| `connect_parts` | 175 | Aynı düğümün çizimde kopuk kalan parçalarını en yakın uçlarından bağlar: çizim netlistle aynı bağlantıları göstersin. |
| `straighten` | 198 | Yatay/dikey tellerin iki ucunu hizalar (en küçük kareler); nesneler yerinden olabildiğince az oynar. |
| `wire_path` | 224 | Telin çizim yolu: hizalıysa düz, küçük kayma kaldıysa tek basamaklı, çaprazsa düz çizgi. |
| `Canvas` | 235 | Sembol birimiyle çizilen görüntü. |
| `element_caption` | 285 | Elemanın şemadaki yazısı: (ad, değer). |
| `draw_element` | 292 | Elemanı ve yazısını çizer; sembolü olmayan sınıf (entegre vb.) adı içinde yazan dikdörtgendir. |
| `draw_points` | 311 | Birleşim noktaları (üç ya da daha çok tel), açık uçlar ve besleme yazıları. |
| `supply_labels` | 326 | Açık uçların yanına yazılacak besleme yazıları: {açık uç sırası: "+12V"}. |
| `layout` | 331 | Nesnelerin düzeltilmiş konumları ve aralarındaki teller: (nesneler, bağlantılar). |
| `render` | 345 | Temiz şemayı çizer. |

### `src/symbols.py` (125 satır, 17 işlev)

**Katman:** 1 (bizim)

**Ne yapar:** Temiz şemanın eleman sembolleri, birim koordinatta çizgi listeleri olarak.

**Neden bu yöntem:**
Hazır sembol dosyası yerine birkaç satırlık çizim: döndürme ve ölçekleme tek bir 2×2 matrisle yapılabiliyor.

**Derste karşılığı:** Vektör grafik, dönüşüm matrisi.

**Ara çıktı:** —

<details><summary>Kritik parametreler</summary>

| Sabit | Değer | Neden |
|---|---|---|
| `SYMBOLS` | `{"resistor": (resistor(), TWO_PINS), "indu…` | Sınıf → (şekiller, uçlar). İki uçlularda uçlar sıralı ikili, çok uçlularda {rol: konum}. |

</details>

| İşlev | Satır | Ne yapar |
|---|---|---|
| `line` | 10 | Kırık çizgi şekli. |
| `arrow` | 15 | Ucu dolu ok başı (yalnız baş; gövde ayrıca çizilir). |
| `leads` | 22 | İki uçlu elemanın sol ve sağ bağlantı çizgileri; gövde ±inner arasında. |
| `plus` | 27 | "+" işareti. |
| `resistor` | 32 | Zikzak direnç. |
| `inductor` | 38 | Dört yarım çemberli bobin. |
| `capacitor` | 45 | İki plakalı kondansatör; kutupluda + işareti birinci uçta. |
| `diode` | 50 | Diyot (üçgen anottan katoda bakar); LED'de iki ok eklenir. |
| `battery` | 58 | İki hücreli pil; uzun plaka + uçta (solda). |
| `source` | 64 | Daire içinde +/− (DC) ya da sinüs (AC) kaynak. |
| `current_source` | 72 | Daire içinde ok (birinci uçtan ikinciye akan akım); AC'de yanında sinüs. |
| `switch` | 79 | Açık anahtar. |
| `lamp` | 84 | Çarpılı daire lamba. |
| `bjt` | 90 | BJT: baz solda, kollektör üstte, emetör altta; ok NPN'de dışa, PNP'de içe bakar. |
| `fet` | 98 | N kanallı MOSFET: kapı solda, savak üstte, kaynak altta. |
| `opamp` | 104 | Op-amp üçgeni: "−" sol üst, "+" sol alt, çıkış sağda. |
| `ground` | 110 | Toprak; tek ucu üstte (0, 0). |

### `src/falstad.py` (157 satır, 11 işlev)

**Katman:** 1 (bizim)

**Ne yapar:** Devreyi, temiz şemadaki yerleşimiyle Falstad (CircuitJS) metnine çevirir; tarayıcıda simüle edilebilir.

**Neden bu yöntem:**
- Kullanıcı devreyi kurmadan çalıştırabilsin. Izgaraya oturtmada iki düğüm aynı noktaya düşerse bağlantı bozulur; o zaman yanlış devre vermek yerine hiç verilmez (yerelde 28/28 uyuştu).
- C302'de akım 5,909 A, elle hesapla aynı.

**Derste karşılığı:** Izgara kuantalama, yol bulma (dik köşeli tel).

**Ara çıktı:** Falstad bağlantısı (Netlist sekmesi).

<details><summary>Kritik parametreler</summary>

| Sabit | Değer | Neden |
|---|---|---|
| `GRID` | `16` | Programın ızgarası (piksel); uçlar bu adımın katında olmalı. |
| `UNIT` | `8 * GRID` | Sembol boyunun karşılığı. Neden 8 adım: op-amp ve transistörün sabit uç aralığı (32) sembole sığıyor. |
| `SIDE` | `GRID` | Transistör ve op-amp'ın yan uçlarının eksenden uzaklığı (programda sabit). |
| `HEADER` | `"$ 1 0.000005 10 50 5 43"` | Adım süresi, hız, akım hızı, gerilim aralığı: programın varsayılanları. |
| `SUPPLY_LENGTH` | `2 * GRID` | Toprak ve besleme oklarının boyu. |

</details>

| İşlev | Satır | Ne yapar |
|---|---|---|
| `snap` | 20 | Sembol birimindeki noktayı ızgaraya oturtur: (x, y) tamsayı piksel. |
| `side_pins` | 25 | Transistör ya da op-amp'ın yan uçları: (a, b). |
| `shifted` | 32 | Noktayı kaydırır. |
| `two_pin_line` | 37 | İki uçlu elemanın satırı. |
| `three_pin_element` | 50 | Transistör/op-amp satırı ve uçlarının konumları. |
| `element_lines` | 74 | Nesnenin satırları ve uç konumları: ([satır], {uç sırası: nokta}). |
| `label` | 95 | Yazı satırı (simülasyona girmez). |
| `route` | 101 | İki nokta arasındaki tel parçaları. |
| `connections_match` | 113 | Yazılan teller ve uçlar, netlistin düğümlerini aynen veriyor mu? |
| `build` | 129 | Falstad metni ya da None (ızgarada iki düğüm aynı noktaya düşüp bağlantı bozulursa; yanlış devre vermektense verilmez). |
| `link` | 155 | Devreyi doğrudan açan adres. |

### `src/corrections.py` (146 satır, 12 işlev)

**Katman:** 1 (bizim)

**Ne yapar:** Kullanıcının elle düzeltmelerini (tür, değer, bağlama, ayırma, kutup çevirme) otomatik sonuca uygular.

**Neden bu yöntem:**
- Düzeltme listesi her seferinde özgün sonuca baştan uygulanır: geri alma kolay, sonuç tekrarlanabilir.
- Fotoğraf, tespit ve OCR tekrarlanmaz (düzeltme 0,05–0,6 sn).
- Bilinmeyen tür, 0 Ω ve birimi türe uymayan değer reddedilir (sessiz yok sayma yok).

**Derste karşılığı:** Değişmez veri (özgün sonuç korunur), olay listesi.

**Ara çıktı:** Düzelt ekranı (web uygulaması).

<details><summary>Kritik parametreler</summary>

| Sabit | Değer | Neden |
|---|---|---|
| `KINDS` | `{"sinif", "deger", "bagla", "ayir", "cevir"}` | Tanınan düzeltme türleri. |
| `CLASSES` | `[*netlist.SPICE_PREFIX, "gnd", "terminal",…` | Kullanıcının seçebileceği sınıflar: netlistte karşılığı olanlar, toprak ve simülasyona girmeyen ama çizilenler. |
| `FLIPPED` | `{"anot": "katot", "katot": "anot", "arti":…` | Çevrilince yer değiştiren rol çiftleri: iki uçluların kutupları, transistörde kollektör-emetör, op-amp'ta girişler. |

</details>

| İşlev | Satır | Ne yapar |
|---|---|---|
| `check_kinds` | 17 | Tanınmayan düzeltme türünde ValueError. |
| `element_index` | 23 | Düzeltmedeki eleman sırasını denetler; listede yoksa ValueError. |
| `apply_classes` | 30 | Tür düzeltmeleri uygulanmış yeni tespit listesi. |
| `typed_value` | 41 | Kullanıcının yazdığı değer (ocr.parse_value biçiminde); anlaşılmazsa ya da birimi türe uymazsa None. |
| `edited_values` | 55 | Elle girilen değerler: {eleman sırası: ocr.parse_value çıktısı}. |
| `edge_point` | 68 | Ucu, kutu merkezinden dışa doğru kutunun kenarına taşır. |
| `apply_flips` | 81 | Kutup çevirme düzeltmeleri uygulanmış yeni roller. |
| `find_end` | 95 | Düzeltmedeki uca karşılık gelen kayıt: o elemanın en yakın ucu. |
| `connect` | 104 | İki ucu tek düğümde birleştirir (nets yerinde değişir). |
| `new_node` | 119 | Kullanılmayan düğüm numarası. |
| `separate` | 124 | Ucu düğümünden ayırıp kendi düğümüne koyar (nets yerinde değişir); elemanın aynı düğümdeki öbür uçları yerinde kalır. |
| `apply_links` | 134 | Bağlama ve ayırma düzeltmeleri uygulanmış yeni nets (wires.extract_nets biçiminde). |

### `src/pipeline.py` (113 satır, 7 işlev)

**Katman:** Hepsini birleştirir

**Ne yapar:** Ana akış: fotoğraf → tespit → tel maskesi → OCR → düğümler → roller → netlist, temiz şema, Falstad.

**Neden bu yöntem:**
- Sunucu ve Streamlit aynı kodu kullansın diye ayrı dosya (taşıma öncesi/sonrası 10 API yanıtı aynı).
- İki aşama: `analyze` ağır ve bir kez; `build_circuit` hızlı ve her düzeltmede.

**Derste karşılığı:** Boru hattı (pipeline) tasarımı.

**Ara çıktı:** Bütün görseller bu akıştan.

<details><summary>Kritik parametreler</summary>

| Sabit | Değer | Neden |
|---|---|---|
| `MATCH_COLOR` | `(200, 60, 0)` | Değerler görselindeki çizim rengi (BGR) ve görselin uzun kenarına göre çizgi kalınlığı. Neden oran: fotoğraf boyutu değişken. |
| `NAME_COLOR` | `(0, 0, 255)` | Eleman adlarının rengi (BGR). Neden kırmızı: düğüm renkleri kırmızı bandın dışında, adlarla karışmıyor; kâğıt üstünde seçiliyor. |

</details>

| İşlev | Satır | Ne yapar |
|---|---|---|
| `detect_upright` | 17 | Tespit yapar; fotoğraf yan duruyorsa çevirip yineler. |
| `straighten` | 27 | Tespit yapar; fotoğraf yan ya da eğikse düzeltip yeniden tespit eder. |
| `analyze` | 43 | Fotoğraf başına bir kez yapılan ağır işler: tespit, tel maskesi, yazı okuma. |
| `trace` | 57 | Tel düğümleri ve yön açıları; yalnız tür düzeltmesi değişince yeniden hesaplanır (bağlantı düzeltmesi anında yanıt versin). |
| `build_circuit` | 67 | Analiz + elle düzeltmeler → devre. |
| `draw_values` | 91 | Elemanları numaralarıyla, bağlanan yazılara giden çizgilerle çizer. |
| `draw_names` | 106 | Netlistteki eleman adlarını (R1, Q2...) kutuların sol üstüne yazar. |

### `server/api.py` (308 satır, 20 işlev)

**Katman:** Arayüz

**Ne yapar:** Mobil/web uygulamasının konuştuğu FastAPI sunucusu: /saglik, /tespit, /degerler, /baglantilar, /netlist, /duzelt.

**Neden bu yöntem:**
- Model ve işleme dizüstünde, telefon yalnız fotoğraf gönderir.
- Modeller açılışta yüklenir (ilk istek zaman aşımına düşüyordu). Windows'ta paddle PyTorch'tan önce yüklenirse DLL hatası verir; sıra bu yüzden sabit.
- Yükleme sınırı 50 MB, uzun kenar 4096; CORS yalnız yerel ağ adresleri.
- Son 3 analiz bellekte ve diskte (`.cache/analizler`); sunucu yeniden başlasa da düzeltme çalışır. pickle yalnız sunucunun kendi yazdığı dosyadan, kimlik 32 onaltılık karakter değilse dosyaya bakılmaz.

**Derste karşılığı:** İstemci–sunucu, REST, base64 görüntü aktarımı.

**Ara çıktı:** JSON yanıtlar; görseller base64 JPEG/PNG.

<details><summary>Kritik parametreler</summary>

| Sabit | Değer | Neden |
|---|---|---|
| `RESULT_MAX_SIDE` | `1600` | Telefona geri gönderilen görselin uzun kenarı. Neden: telefon fotoğrafları ~4000 px; aynen göndermek Wi-Fi'da yavaş, ekranda da bu kadar çözünürlük gerekmiyor. |
| `RESULT_JPEG_QUALITY` | `85` | Geri gönderilen JPEG kalitesi. Neden: 85 kutu yazılarını okunur bırakıp boyutu küçük tutuyor. |
| `MAX_UPLOAD_BYTES` | `50 * 1024 * 1024` | Kabul edilen en büyük yükleme (bayt). Neden: yanlışlıkla dev dosya gönderilip belleğin dolmasını önlemek; 48-50 MP telefon JPEG'leri 25 MB'ı aşabildiği için 50. |
| `WEB_ORIGIN_REGEX` | `r"http://(localhost\|127\.0\.0\.1\|192\.168\…` | Tarayıcıdan (uygulamanın web sürümü) istek kabul edilen adresler: bu bilgisayar ve ev/okul ağları. Neden: tarayıcı başka porttaki sunucuya CORS izni olmadan istek göndermez; telefon uygulaması bundan etkilenmez. |
| `ORIENTATION_PATH` | `Path(os.environ.get("ORIENTATION_PATH", Pa…` | Yön modeli (Aşama 7, Kaggle 9 çıktısı). Yoksa roller temel duruşla varsayılır ve yanıtta uyarı döner. |
| `WARM_UP_SIDE` | `640` | Açılış ısınmasında kullanılan boş görüntünün kenarı (px). Neden: YOLO girdi boyutu 1280'in altında, hızlı. |
| `NGSPICE_TIMEOUT` | `20` | ngspice denetiminin zaman sınırı (saniye). Neden: çalışma noktası küçük devrede anında biter; takılırsa istek beklemesin. |
| `MAX_ANALYSES` | `3` | Elle düzeltme için bellekte tutulan son analiz sayısı. Neden 3: 12 MP fotoğrafın analizi ~50 MB; tek kullanıcılı demoya yeter. |
| `ANALYSIS_DIR` | `Path(os.environ.get("ANALYSIS_DIR", Path(_…` | Analizlerin diske yazıldığı klasör. Neden: sunucu yeniden başlayınca (kod değişikliği, kapanma) elle düzeltme ekranı "analiz kalmamış" hatası veriyordu. Diskte de yalnız son MAX_ANALYSES analiz tutulur. |
| `KEY_PATTERN` | `re.compile(r"[0-9a-f]{32}")` | uuid4().hex; başka biçimdeki kimlikle dosya yolu kurulmasın diye |
| `MAX_CORRECTIONS` | `500` | Bir istekteki en çok düzeltme; hatalı istemci sunucuyu kilitlemesin diye üst sınır. |
| `HIDDEN_IN_EDITOR` | `{"text", "junction", "crossover"}` | Düzeltme ekranında gösterilmeyen sınıflar. Neden: birleşim ve kesişimler eleman değil; bağlantı eleman uçlarından düzeltilir. |

</details>

| İşlev | Satır | Ne yapar |
|---|---|---|
| `warm_up` | 58 | Açılışta bütün modelleri yükler. |
| `get_model` | 83 | Modeli ilk istekte bir kez yükler ve saklar. |
| `get_ocr` | 93 | OCR modelini ilk istekte bir kez yükler. |
| `get_orientation` | 100 | Yön modelini ilk istekte yükler; dosya yoksa None (roller varsayılana düşer, uyarıyla). |
| `check_spice` | 107 | ngspice kuruluysa çalışma noktası analizini koşar. |
| `read_image` | 126 | Yüklenen dosyayı BGR görüntüye çevirir; çok büyükse 413, okunamıyorsa 400 döner. |
| `draw_numbers` | 137 | Elemanların numarasını kutularının sol üstüne yazar (listedeki numaralarla görseli eşleştirmek için). |
| `encode_png` | 148 | Temiz şemayı base64 PNG metnine çevirir. |
| `encode_result_image` | 154 | Kutulu görseli küçültüp base64 JPEG metnine çevirir (JSON içinde göndermek için). |
| `health` | 164 | Telefon bağlantıyı test etsin diye: sunucu ayakta mı, model dosyası var mı. |
| `detect_endpoint` | 171 | Fotoğrafı alır, elemanları tespit eder; tespitleri, sınıf sayılarını ve düzeltilmiş fotoğrafı döndürür. |
| `values_endpoint` | 183 | Yazıları okuyup elemanlara bağlar; ad ve değerleri, bağlanmayan yazıları ve çizilmiş görseli döndürür. |
| `connections_endpoint` | 201 | Elemanları bulur, tel bağlantılarını (düğümleri) çıkarır; düğüm listesini ve renkli düğüm görselini döndürür. |
| `netlist_endpoint` | 219 | Uçtan uca: tespit → yön → tel düğümleri → uç rolleri → OCR → SPICE (+ malzeme listesi, ngspice denetimi varsa). |
| `save_analysis` | 234 | Analizi belleğe ve diske yazar; ikisinde de en eskiler atılır (en çok MAX_ANALYSES). |
| `load_analysis` | 246 | Analizi bellekten, yoksa diskten okur (sunucu yeniden başlamışsa). |
| `Corrections` | 263 | /duzelt isteği: analiz kimliği ve özgün sonuca sırayla uygulanacak bütün düzeltmeler (src/corrections.py biçiminde). |
| `correct_endpoint` | 270 | Elle düzeltmeleri uygulayıp netlisti ve şemayı yeniler. |
| `edit_info` | 281 | Düzeltme ekranının verisi: seçilebilir elemanlar (kutu, ad, değer), uçlar (konum, düğüm rengi) ve tür listesi. |
| `netlist_response` | 296 | Analiz + düzeltmeler → /netlist ve /duzelt'in ortak yanıtı. |

### `app.py` (167 satır, 11 işlev)

**Katman:** Arayüz

**Ne yapar:** Streamlit arayüzü: yüklenen fotoğrafın bütün adımlarını beş sekmede gösterir (ön işleme, elemanlar, değerler, bağlantılar, netlist).

**Neden bu yöntem:**
Sunumda ara adımları göstermek için; hesap `src/pipeline.py`'de, burada yalnız gösterim. Elle düzeltme web uygulamasında.

**Derste karşılığı:** —

**Ara çıktı:** Beş sekme; .cir, JSON, CSV indirme.

<details><summary>Kritik parametreler</summary>

| Sabit | Değer | Neden |
|---|---|---|
| `CACHED_PHOTOS` | `3` | Bellekte tutulan son fotoğraf sayısı. Neden 3: 12 MP fotoğrafın analizi ~100 MB tutuyor. |
| `STEP_COLUMNS` | `3` | Ön işleme adımları yan yana kaç sütunda gösterilir: 6 adım iki satıra sığıyor. |
| `STEPS` | `[("01_gri.png", "1. Gri tonlama"), ("02_pe…` | preprocess'in yazdığı ara çıktılar: (dosya adı, açıklama). |

</details>

| İşlev | Satır | Ne yapar |
|---|---|---|
| `load_models` | 27 | Üç modeli bir kez yükler: (tespit, yön ya da None, OCR). |
| `preprocessing_steps` | 35 | Aşama 3 zincirinin ara görüntüleri: ([(açıklama, görüntü)], kâğıt bulundu mu). |
| `analyze_photo` | 48 | Bütün akış: (analiz, devre), bkz. |
| `show_image` | 55 | BGR ya da gri görüntüyü sütun genişliğinde gösterir. |
| `show_preprocessing` | 63 | 1. |
| `show_elements` | 78 | 2. |
| `show_values` | 88 | 3. |
| `show_connections` | 104 | 4. |
| `show_downloads` | 114 | Netlist çıktılarının indirme düğmeleri ve Falstad bağlantısı. |
| `show_netlist` | 127 | 5. |
| `main` | 140 | Sayfa: fotoğraf yükleme ve beş sekme. |

## Eğitim ve değerlendirme (Kaggle'da çalışır)

### `src/extra_data.py` (223 satır, 13 işlev)

**Katman:** 2 (eğitim verisi hazırlığı, Kaggle'da)

**Ne yapar:** Eğitim kümesine Digitize-HCD çizimlerini ve sentetik (kopyala-yapıştır) görüntüleri ekler.

**Neden bu yöntem:**
- Az örnekli sınıflar (DC/AC kaynak, op-amp) ve akım kaynağı için. HCD'de birleşim noktası etiketsiz; önceki modelle sözde etiketlendi (güven ≥ 0,5).
- HCD'nin ayrılan kısmı numaraya göre (rastgele değil): aynı devrenin çizimleri yakın numaralarda.
- Sonuç: doğrulama mAP arttı, test düştü; ana model değişmedi. Akım kaynağı modeli (Kaggle 15) bu kodla eğitildi.

**Derste karşılığı:** Veri çoğaltma, sözde etiketleme, kopyala-yapıştır sentez.

**Ara çıktı:** `outputs/kaggle11_hcd/`, `outputs/kaggle15_tam/onizleme/` (yerel).

<details><summary>Kritik parametreler</summary>

| Sabit | Değer | Neden |
|---|---|---|
| `HCD_MAP` | `{"BJT-NPN": "transistor.bjt", "BJT-PNP": "…` | Digitize-HCD sınıfı → bizim sınıf. "V-DC (one port)" besleme oku: CGHD'de açık uç (terminal) ve yanında "+12V" yazısı karşılığı. Akım kaynağı için sınıfımız yok → other_component (CGHD eşlemesinde de öyle). Zener CGHD eşlemesinde de diyot. |
| `CURRENT_MAP` | `{**HCD_MAP, "I-AC": "current.ac", "I-DC": …` | Akım kaynağı deneyi (Kaggle 15): iki yeni sınıf. CGHD'de akım kaynağı etiketi hiç yok, örneklerin tümü HCD'den gelir. |
| `HOLDOUT_SPLIT` | `"hcd_val"` | Eğitime girmeyen HCD çizimlerinin klasör adı (images/hcd_val, labels/hcd_val). |
| `PSEUDO_CLASSES` | `{"junction", "terminal", "crossover"}` | HCD'de etiketlenmemiş sınıflar, önceki modelimize işaretletilir. Neden: etiketsiz bırakılan nesneyi model "arka plan" öğrenirdi. |
| `PSEUDO_CONF` | `0.5` | Sözde etiket için güven eşiği. Neden uygulamadaki 0,25'ten yüksek: yanlış etiket, eksik etiketten zararlı. |
| `PSEUDO_MAX_OVERLAP` | `0.2` | Elle konmuş bir kutuyla bu kadar örtüşen sözde etiket atılır (aynı nesne iki kez sayılmasın). |
| `RARE_CLASSES` | `("operational_amplifier", "voltage.dc", "v…` | Sentetik: az örnekli sınıfların gerçek çizimleri başka eğitim görüntülerinin boş yerlerine yapıştırılır. |
| `SYNTHETIC_IMAGES` | `1500` | Üretilecek görüntü sayısı. Neden: ~2.300 gerçek görüntünün altında kalsın, gerçek veri çoğunlukta olsun. |
| `PLACE_TRIES` | `40` | Boş yer için deneme sayısı; bulunamazsa o yapıştırma atlanır. |
| `SCALE_RANGE` | `(0.8, 1.3)` | Hedef görüntünün ortanca eleman boyuna göre ölçek. |
| `MIN_CROP_PX` | `24` | Bundan küçük kırpıntılar büyütülünce bulanık kalıyor. |
| `CROP_PAD` | `0.04` | Kırpıntıya kutunun dışından eklenen pay (çizgi ucu kesilmesin). |
| `PAPER_KERNEL_RATIO` | `0.2` | Kırpıntıdaki kâğıt rengi bu pencerede (uzun kenarın oranı) tahmin edilir. Neden tek renk yetmez: gölgeli kırpıntı, yapıştırıldığı yerde dikdörtgen leke bırakıyordu (deneme koşusunda görüldü); model sembol yerine lekeyi öğrenebilirdi. |
| `PAPER_LEVEL` | `0.85` | Kâğıdın bu oranından açık pikseller kâğıt sayılır. |

</details>

| İşlev | Satır | Ne yapar |
|---|---|---|
| `write_label` | 46 | Kutuları YOLO etiket dosyasına yazar. |
| `read_label` | 53 | YOLO etiket dosyasını piksel kutularına çevirir. |
| `overlap` | 60 | İki kutunun kesişiminin küçük olan kutunun alanına oranı. |
| `pseudo_boxes` | 68 | Önceki modelin PSEUDO_CLASSES tahminlerinden, elle konmuş kutularla örtüşmeyenler. |
| `add_classes` | 79 | dataset.yaml'ın sınıf listesinin SONUNA yeni sınıflar ekler. |
| `holdout_files` | 90 | Eğitime girmeyecek HCD dosyaları: çizim numarasına göre sondaki ratio kadarı. |
| `add_hcd` | 100 | Digitize-HCD'yi eğitim kümesine ekler (hcd_*.jpg). |
| `collect_crops` | 136 | Az örnekli sınıfların eğitimdeki yerleri. |
| `ink_layer` | 151 | Kırpıntının kâğıda göre geçirgenliği (0-1, HxWx3): mürekkep koyu, kâğıt 1. |
| `free_place` | 167 | Hiçbir kutuyla örtüşmeyen rastgele sol üst köşe; bulunamazsa None. |
| `paste_one` | 179 | Bir kırpıntıyı görüntüye çarparak yapıştırır. |
| `add_synthetic` | 194 | Eğitim görüntülerinin boş yerlerine az örnekli elemanlar yapıştırıp sen_*.jpg olarak ekler. |
| `preview` | 215 | Eklenen görüntülerden kutulu örnekler kaydeder (gözle denetim için). |

### `src/ocr_train.py` (173 satır, 10 işlev)

**Katman:** 3'ün ince ayarı (Kaggle'da)

**Ne yapar:** PaddleOCR tanıma modelini ince ayarlamak için eğitim/doğrulama çizerlerinin yazı kırpıntılarını hazırlar.

**Neden bu yöntem:**
- Test çizeri gelirse durur (sızıntı denetimi). 25 karakterden uzun etiketler atılır (çoğu Almanca açıklama).
- Dönük yazıların dönme yönü CGHD belgesinde yazmıyor; iki yön temel modelle okunup daha çok tam eşleşme veren seçilir.
- En iyi dönem doğrulama çizerlerinde (2.) seçildi; 20 dönem gereksizdi.

**Derste karşılığı:** İnce ayar (transfer öğrenme), doğrulamayla erken seçim.

**Ara çıktı:** `outputs/kaggle6_ocr_egitim/`.

<details><summary>Kritik parametreler</summary>

| Sabit | Değer | Neden |
|---|---|---|
| `IMAGE_LIMIT` | `int(os.environ.get("OCR_TRAIN_IMAGE_LIMIT"…` | Deneme çalıştırması için çizer başına görüntü sınırı (0 = hepsi). Neden: kurulum hatası tam veri indirilmeden görülsün. |
| `TEST_DRAFTERS` | `{5, 24, 25, 27, 31}` | Aşama 1'de seçilen test çizerleri. Neden burada da: test verisi eğitime sızarsa sonuçlar geçersiz olur; sızarsa dur. |
| `DOWNLOAD_BATCH` | `100` | Bir seferde indirilip kırpılan görüntü sayısı (disk ~150 MB). |
| `MIN_CROP_SIDE` | `4` | Bundan küçük kırpıntı okunamaz; etiket hatası sayılır. |
| `MAX_TEXT_LENGTH` | `25` | PP-OCRv6 eğitim ayarındaki max_text_length; daha uzun etiket eğitimde atılırdı. |
| `ROTATION_PROBE` | `200` | Dönme yönünü belirlemek için okunan 90° etiketli yazı sayısı. |
| `JPEG_QUALITY` | `95` | Kırpıntılar küçük; yüksek kalite ince harf çizgilerini korur. |

</details>

| İşlev | Satır | Ne yapar |
|---|---|---|
| `label_text` | 37 | Etiketi eğitim biçimine getirir: eş görünümlü karakterler birleşir, fazla boşluk tek boşluk olur. |
| `collect_boxes` | 42 | Eğitim ve doğrulama görüntülerindeki metni yazılı text kutularını toplar. |
| `keep_reason` | 60 | Etiket eğitimde kullanılabilir mi? |
| `upright` | 67 | Etiketteki dönme açısına göre kırpıntıyı düz okunur hâle getirir. |
| `fetch_images` | 78 | Görüntüleri indirir (ocr_eval.DATA altına). |
| `choose_direction` | 83 | 90° etiketli yazılarda iki dönme yönünü temel modelle okuyup daha çok tam eşleşme vereni seçer. |
| `save_crops` | 103 | Bir parça görüntünün yazılarını kırpıp kaydeder. |
| `build` | 118 | Veri setini kurar: dönme yönünü seçer, görüntüleri parça parça indirip kırpar, etiket listelerini ve raporu yazar. |
| `write_lists` | 138 | train_list.txt / val_list.txt ve atılan etiketlerin raporunu yazar. |
| `compare_models` | 152 | Doğrulama kırpıntılarında resmî ve ince ayarlı modeli BİZİM okuma yolumuzla (TextRecognition) karşılaştırır. |

### `src/orientation_train.py` (138 satır, 8 işlev)

**Katman:** 2 (Kaggle'da)

**Ne yapar:** Yön sınıflandırıcısının kırpıntı verisini kurar, eğitir ve ölçer.

**Neden bu yöntem:**
Eğitimde her kırpıntı dört döndürülmüş kopyayla çoğaltılır; çapraza yakın etiketler (sınıra 15°'den yakın) alınmaz. En iyi dönem doğrulama doğruluğuyla.

**Derste karşılığı:** Veri çoğaltma, sınıflandırma doğruluğu.

**Ara çıktı:** `outputs/kaggle9_yon/yon/yon_sonuclari.csv` (yerel).

<details><summary>Kritik parametreler</summary>

| Sabit | Değer | Neden |
|---|---|---|
| `LIMIT` | `int(os.environ.get("ORIENT_LIMIT", 0))` | >0: çizer başına en çok bu kadar görüntü (deneme sürümü) |
| `TEST_DRAFTERS` | `{5, 24, 25, 27, 31}` | Eğitime asla girmez (bölme kuralı); gelirse durulur. |
| `TRAIN_ARGS` | `dict(imgsz=orientation.CROP_SIZE, epochs=i…` | Eğitim ayarları. Neden: yatay/dikey çevirme yön etiketini bozar (kapalı); rastgele kırpma uçları kesmesin diye alan %80-100; RandAugment kapalı (içinde döndürme var). Model: yolo26s-cls ön eğitimli ağırlıklar (Ultralytics). |

</details>

| İşlev | Satır | Ne yapar |
|---|---|---|
| `find_one` | 33 | /kaggle/input altında desene uyan ilk dosya. |
| `read_objects` | 40 | XML'deki nesneler: [(ad, rotation ya da None, [x1, y1, x2, y2])]. |
| `labelled_objects` | 50 | Bir görüntünün yönü etiketli, yönü önemli nesneleri: [(bizim sınıf, açı, arşivdeki kutu)]. |
| `save_samples` | 61 | Kırpıntıyı kaydeder; eğitimde 4 döndürülmüş kopyası. |
| `chosen_rows` | 72 | Kullanılacak görüntüler: uyumlu olanlar (deneme sürümünde çizer başına LIMIT tane). |
| `build` | 81 | Kırpıntı veri setini kurar: veri/{train,val,test}/{açı}/*.jpg ve etiketler.csv. |
| `train` | 105 | Sınıflandırıcıyı eğitir; en iyi dönemi doğrulama doğruluğu seçer (Ultralytics best.pt). |
| `evaluate` | 112 | best.pt ile doğrulama ve test kırpıntılarını tahmin eder. |

### `src/threshold_eval.py` (189 satır, 12 işlev)

**Katman:** 1'in değerlendirmesi (Kaggle'da, CPU)

**Ne yapar:** Dört eşikleme yöntemini segmentasyon maskeleriyle karşılaştırır, parametreleri eğitim maskelerinde seçer.

**Neden bu yöntem:**
- Ölçü F1 (Dice) ve IoU; piksel doğruluğu boş sayfaya 0,966 verdiği için seçimde kullanılmadı.
- Seçilen değer aralığın ucundaysa uyarı verilir (en iyisi aralığın dışında olabilir).
- Hata ve düzeltme: çift boyutlu çekirdek maskeyi 1 piksel kaydırıyordu (`morph_kernel` tek sayı yapıldı).

**Derste karşılığı:** Segmentasyon metrikleri (Dice/F1, IoU, precision, recall), parametre taraması.

**Ara çıktı:** `outputs/esikleme_karsilastirma.csv`, `outputs/kaggle4_esikleme/asama3/`.

<details><summary>Kritik parametreler</summary>

| Sabit | Değer | Neden |
|---|---|---|
| `MASK_THRESHOLD` | `128` | Maskeler JPEG olduğu için ara gri değerler içeriyor; orta nokta ikiye ayırır. |
| `MAX_ASPECT_DIFF` | `0.01` | Maske ile görüntünün en-boy oranı bundan fazla ayrılırsa çift kullanılmaz (yanlış hizalı maske metrikleri bozar). |
| `FIXED_VALUES` | `(60, 80, 100, 120, 140, 160, 180)` | Denenen değerler. Neden bu aralıklar: başlangıç değerlerinin altını ve üstünü kapsar; en iyi değer uçta çıkarsa rapor uyarır. |
| `FIRST_ROUND_BEST` | `[("sabit", True, {"value": 100}), ("otsu",…` | İkinci tur: ilk turdaki tam aramada (296 ayar) sabit, Otsu ve adaptif için seçilenler aynen alınır; gölge+adaptifin en iyi değeri aralığın ucunda çıktığı için yalnız onun çevresi genişletilir. Neden: tam arama 90 dakika sürüyor. |

</details>

| İşlev | Satır | Ne yapar |
|---|---|---|
| `method_configs` | 35 | Denenecek (yöntem, clahe, parametre) listesini üretir. |
| `refined_configs` | 47 | İkinci turun ayarları: ilk turun seçtikleri + gölge+adaptif için genişletilmiş arama. |
| `clean_configs` | 53 | Denenecek temizlik ayarları; ilk sıradaki (hepsi 0) "temizlik yok" demektir. |
| `scores` | 59 | İki mantıksal maskeden F1 (Dice), IoU, piksel doğruluğu, precision, recall hesaplar. |
| `load_pair` | 68 | Görüntü ve maskeyi aynı yön ve boyutta okur. |
| `evaluate_one` | 94 | Tek görüntüde verilen ayarların hepsini dener. |
| `evaluate` | 112 | Bütün görüntüleri paralel değerlendirir. |
| `best_per_method` | 119 | Her yöntem için görüntü başına F1 ortalaması en yüksek ayarı seçer. |
| `tune` | 125 | Eğitim maskelerinde önce eşikleme, sonra temizlik ayarını seçer. |
| `edge_warnings` | 146 | Seçilen değer denenen aralığın ucundaysa uyarı üretir (en iyi değer aralığın dışında olabilir). |
| `summarize` | 157 | Bölme ve ayar başına ortalama metrikler, F1 medyanı ve en kötü çizerin F1'i. |
| `comparison_figure` | 171 | Bir görüntü için fotoğraf, maske ve yöntem sonuçlarını F1 değerleriyle yan yana kaydeder. |

### `src/ocr_eval.py` (464 satır, 32 işlev)

**Katman:** 3'ün değerlendirmesi (Kaggle'da)

**Ne yapar:** OCR'ı ölçer: tam eşleşme, CER, değer doğru/yanlış/çevrilemeyen; gerçek ve YOLO kutularıyla; bağlamlı çözmenin payını doğrulamada seçer.

**Neden bu yöntem:**
- Uçtan uca ölçümde bulunamayan yazı boş okunmuş sayılır, yani tespit kaçağı da hataya girer.
- Hata ve düzeltme: olasılık dosyasının anahtarları başka sıradaydı, her okumaya başka yazının olasılığı geliyordu (`remap_keys`).

**Derste karşılığı:** CER (karakter hata oranı), Levenshtein uzaklığı, IoU ile eşleme.

**Ara çıktı:** `outputs/ocr_sonuclari.csv`, `outputs/kaggle7_ocr_aday/asama5c/`.

<details><summary>Kritik parametreler</summary>

| Sabit | Değer | Neden |
|---|---|---|
| `TRAIN_CIRCUITS_PER_DRAFTER` | `int(os.environ.get("OCR_TRAIN_N", 6))` | Eğitim çizeri başına alınan şema sayısı. Neden: her çizerden eşit örnek; aynı şemanın tekrar fotoğrafları alınmaz. |
| `INCLUDE_VAL` | `os.environ.get("OCR_VAL", "0") == "1"` | Doğrulama çizerlerini de oku (Aşama 5c: aday seçimi ve bağlama yöntemi doğrulamada seçilir, testte bir kez ölçülür). |
| `TEST_LIMIT` | `int(os.environ.get("OCR_TEST_N", 0))` | 0 = bütün test görüntüleri; küçük yerel deneme için sınırlanabilir. |
| `TUNE_SAMPLES` | `int(os.environ.get("OCR_TUNE_N", 1500))` | Ayar seçiminde okunan yazı sayısı. |
| `ROTATED_STATUSES` | `("exif_donmus", "xml_yanlis_exif_donmus")` | Kutuların EXIF uygulanmış görüntüye göre olduğu durumlar. |
| `IOU_MATCH` | `0.5` | YOLO kutusunun gerçek kutuyla eşleşme eşiği (mAP50 ile aynı ölçüt). |
| `YOLO_IMG_SIZE` | `1280` | Uygulamadaki modelle aynı. |
| `CHUNK` | `512` | Bir seferde belleğe alınan kırpıntı sayısı. |
| `CONTEXT_MARGINS` | `(0.5, 1.0, 2.0, 3.0, 5.0, 8.0)` | Doğrulamada denenen paylar (log olasılık; 1 ≈ e kat daha az olası). |

</details>

| İşlev | Satır | Ne yapar |
|---|---|---|
| `read_manifest` | 42 | kaggle-1 çıktısından bölme listesini ve etiket arşivini bulur. |
| `choose_images` | 48 | Bütün test görüntüleri + eğitim çizerlerinden şema başına bir fotoğraf seçer. |
| `load_image` | 58 | Görüntüyü etiket kutularıyla aynı yönde okur (veri hazırlamadaki kuralın aynısı). |
| `prepare` | 67 | Görüntüleri indirir; gerçek kutuları (text ve diğer elemanlar) CSV'ye yazar. |
| `run_yolo` | 93 | Test (ve OCR_VAL=1 ise doğrulama) görüntülerinde eğitilmiş modeli çalıştırır; bütün tespitleri kaydeder. |
| `load_engine` | 108 | OCR motorunu GPU varsa GPU'da yükler. |
| `read_boxes` | 122 | Kutuları okur. |
| `final_text` | 153 | Her satır için yönlerden seçilen metni döndürür. |
| `truth_texts` | 162 | Metni yazılı gerçek text kutuları. |
| `tune` | 168 | Kenar boşluğunu EĞİTİM çizerlerinden örneklenen yazılarda seçer (en yüksek tam eşleşme). |
| `read_all` | 183 | Seçilen boşlukla gerçek kutuları (eğitim örneği + test) ve YOLO'nun text kutularını okur. |
| `save_arrays` | 199 | {(satır, açı): (ids, probs)} sözlüğünü tek npz dosyasına yazar (değişken uzunluklu diziler uç uca eklenir). |
| `load_arrays` | 207 | save_arrays'in tersi. |
| `read_candidates` | 219 | Resmî ve (varsa) ince ayarlı PaddleOCR ile doğrulama+test gerçek kutularını ve YOLO kutularını okur; adayları saklar. |
| `components_by_image` | 241 | Görüntü adı → [{"kutu", "sinif"}] elemanlar. |
| `chosen_angle` | 249 | final_text'in seçtiği metnin açısı (olasılık tablosu o açının okumasından alınır). |
| `context_cache` | 257 | Bağlama uymayan okumaların CTC adaylarını bir kez hesaplar. |
| `apply_context` | 273 | Önbellekteki adaylardan pay ile seçim yapar. |
| `load_model_readings` | 283 | k7 çıktısından bir modelin okumalarını, olasılık tablolarını ve karakter listesini yükler. |
| `remap_keys` | 295 | Olasılık anahtarlarını kutu tablosunun satır numarasından okuma CSV'sinin sırasına çevirir. |
| `tune_context` | 312 | Bağlamlı çözmenin payını DOĞRULAMA çizerlerinde seçer (gerçek kutular, değer doğruluğu). |
| `score_context` | 329 | Resmî/ince ayarlı model × bağlamlı çözme açık/kapalı × gerçek/YOLO kutu ölçümü. |
| `edit_distance` | 353 | Levenshtein uzaklığı: a'yı b'ye çevirmek için gereken en az ekleme, silme, değiştirme sayısı. |
| `text_metrics` | 364 | CER (toplam düzenleme / toplam gerçek karakter) ve tam eşleşme oranı. |
| `load_readings` | 372 | Kaydedilmiş okumaları yükler ve yönlerden seçilen metni "okunan" sütununa yazar. |
| `text_kind` | 381 | Gerçek metnin türü: deger (10k), ad (R1) veya diger. |
| `value_metrics` | 390 | Gerçekte değer olan yazılarda: doğru sayı, yanlış sayı ve değere çevrilemeyen oranları. |
| `parse_without_rules` | 399 | Düzeltme kuralları olmadan ayrıştırma (kuralların katkısını ölçmek için). |
| `pair_with_truth` | 404 | YOLO kutularını gerçek kutularla IoU ≥ IOU_MATCH ile bire bir eşler. |
| `score` | 422 | Bütün son metrikleri hesaplayıp CSV'ye yazar. |
| `smoke_test` | 446 | Motoru yükleyip üzerine "10k" yazılmış yapay bir görüntüyü okutur. |
| `smoke_test_torch` | 453 | PyTorch tarafını (YOLO ve EasyOCR) dener. |

### `src/wires_eval.py` (263 satır, 16 işlev)

**Katman:** Değerlendirme (Kaggle'da)

**Ne yapar:** Bağlantı referansını CGHD maske ve poligonlarından üretir, tahminleri eleman çifti P/R/F1 ile puanlar.

**Neden bu yöntem:**
- CGHD'de yalnız 12 LTspice dosyası var; referans maske + poligondan (hazır `cghd_ref`, yayımlanan referansla 63/63 görüntüde birebir).
- Bazı fotoğraflar EXIF ile dönük; maskenin hangi yönde kaydedildiği belli değil. Gerçek kutularla en çok eşleşen çerçeve seçilir.
- Elemanlar IoU ile Macar algoritmasıyla bire bir eşlenir; eşleşmeyen tahminin çiftleri yanlış sayılır.

**Derste karşılığı:** Graf karşılaştırma (çift tabanlı F1), atama problemi.

**Ara çıktı:** `outputs/kaggle8_tel_v2/asama6/` (tel_ozet.csv).

<details><summary>Kritik parametreler</summary>

| Sabit | Değer | Neden |
|---|---|---|
| `LIMIT` | `int(os.environ.get("WIRES_LIMIT", 0))` | 0 = hepsi; deneme sürümünde küçük tutulur. |
| `IOU_MATCH` | `0.3` | Referans poligonu ile kutunun eşleşme eşiği. Neden 0,3: poligonlar kaba çizilmiş (yazarlarla aynı eşik). |
| `VARIANTS` | `[(True, "gri"), (False, "gri"), (True, "ik…` | Denenen ayarlar: (kesişim elemanı verilsin mi, tel çıkarıcının girdisi). |
| `MAIN_DETECTOR_KERNEL` | `"kaggle-3-egitim-1280"` | Ana tespit modelini eğiten not defteri (models/best.pt = Kaggle 3). |
| `YOLO_CONF` | `0.25` | Uygulamadaki eşikle aynı. |

</details>

| İşlev | Satır | Ne yapar |
|---|---|---|
| `rows` | 34 | Maskesi ve poligonu olan doğrulama/test görüntüleri (manifest satırları). |
| `prepare` | 41 | Görüntü, maske ve poligon dosyalarını Zenodo zip'inden indirir (klasör yapısı korunur). |
| `frame_candidates` | 52 | Maske çerçevesindeki kutunun bizim görüntü çerçevemizdeki olası karşılıkları: {ad: kutu}. |
| `reference_one` | 70 | Tek görüntünün referans bağlantıları. |
| `build_references` | 90 | Bütün görüntülerin referanslarını referans.json'a yazar. |
| `truth_detections` | 101 | Görüntünün gerçek (XML) kutuları, bizim sınıf adlarıyla. |
| `find_weights` | 112 | Adı verilen Kaggle not defterinin eğittiği tespit modelini bulur; 1 tane değilse durur (yanlış model ölçülmesin). |
| `run_yolo` | 123 | Görüntülerde eğitilmiş YOLO modelini çalıştırır. |
| `predict` | 137 | Her görüntü × kutu kaynağı × ayar için düğümleri çıkarır. |
| `is_electrical` | 166 | Bizim sınıf elektriksel mi? |
| `match_boxes` | 173 | IoU ile bire bir eşleme (Macar algoritması). |
| `reference_elements` | 186 | Referansın elektriksel elemanları seçilen çerçevede: {referans sırası: kutu}. |
| `choose_frame` | 197 | Gerçek kutularla en çok eşleşen çerçeve dönüşümünü seçer. |
| `pair_counts` | 206 | Tek görüntü için doğru/yanlış/kaçan çift sayıları. |
| `score` | 226 | Bütün tahminleri puanlar. |
| `summarize` | 247 | Bölme × kaynak × ayar için mikro precision/recall/F1 ve tam doğru devre oranı. |

### `src/netlist_eval.py` (209 satır, 12 işlev)

**Katman:** Değerlendirme (Kaggle'da, puanlama yerelde)

**Ne yapar:** 94 görüntüde uçtan uca netlist üretir, ngspice ile çözer ve bağlantı F1, tam devre, ngspice, değer ve rol oranlarını puanlar.

**Neden bu yöntem:**
Gerçek kutu (üst sınır), düz YOLO ve uygulamadaki tespit ayrı ayrı ölçülür; böylece tespit hatasının bağlantıya maliyeti görülür.

**Derste karşılığı:** Uçtan uca değerlendirme, ablasyon (bir adımı kapatıp ölçmek).

**Ara çıktı:** `outputs/kaggle10_*/asama7/netlist_ozet.csv`.

<details><summary>Kritik parametreler</summary>

| Sabit | Değer | Neden |
|---|---|---|
| `CURRENT_KERNEL` | `"kaggle-15-akim"` | Akım kaynağı modelini eğiten not defteri (models/akim.pt = Kaggle 15); girdilerde yoksa yalnız ana model. |
| `VARIANTS` | `{"-onceki": False, "": True}` | Ölçülen ayarlar: yanlış birleşme kuralları (wires.py: köprüdeki birleşim, saran kutu, değmeyen mürekkep) kapalı / açık. Önceki eklemelerin katkısı önceki koşularda ölçüldü (outputs/kaggle10_*); "" = uygulamadaki hâl. |
| `NGSPICE_TIMEOUT` | `30` | saniye; çalışma noktası küçük devrede anında biter, takılan çözüm hata sayılır. |
| `RSHUNT_LINE` | `".options rshunt=1e12"` | Boşta düğüm deneyi: her düğümden 0'a 1 TΩ. Neden: kopuk tel yüzünden çözülemeyen devreleri diğer hatalardan ayırır; direnç gerçek akımları değiştirmeyecek kadar büyük. Netlist bu satırı artık boşta düğüm varken uyarıyla kendisi de ekliyor (netlist.RSHUNT_LINE); bu ölçümden sonraki koşularda "sonuc" sütunu eskisiyle karşılaştırılamaz. |

</details>

| İşlev | Satır | Ne yapar |
|---|---|---|
| `k7_folder` | 35 | Kaggle 7 çıktısının (okumalar) klasörü. |
| `texts_by_image` | 40 | Kaggle 7 ince ayarlı okumalarından, bağlamlı çözme uygulanmış yazılar: {görüntü: [{"kutu", "metin"}]}. |
| `run_one` | 50 | Tek görüntü × kutu kaynağı için roller ve netlist (angles={} → yönsüz). |
| `run_variants` | 61 | Aynı görüntüde VARIANTS'taki her ayarla netlist. |
| `scaled_detector` | 77 | Uygulamadaki tespit: ana model + (girdilerde varsa) akım kaynağı modeli (detection.load_detector). |
| `detect_boxes` | 86 | YOLO kutuları: düz (önceki ölçümlerle aynı) ve uygulamadaki ölçek düzeltmeli. |
| `build_all` | 95 | Bütün görüntüler için netlist üretir. |
| `simulate` | 122 | Tek .cir dosyasını ngspice ile çözer. |
| `run_ngspice` | 132 | Her .cir dosyasında ngspice çalışma noktası analizi. |
| `image_row` | 147 | Tek görüntü × kaynak için ölçüm satırı: bağlantı çiftleri, değer kaynakları, rol yöntemleri, ngspice sonucu. |
| `score` | 164 | Yerel puanlama. |
| `summarize` | 183 | Bölme × kaynak özeti: bağlantı F1, ngspice başarı oranı, OCR'dan gelen değer oranı, ölçülen rol oranı. |

### `src/model_compare.py` (91 satır, 6 işlev)

**Katman:** Değerlendirme (Kaggle'da)

**Ne yapar:** Farklı tespit modellerini aynı zincirde, yalnız doğrulama görüntülerinde bağlantı F1'iyle karşılaştırır.

**Neden bu yöntem:**
mAP yetmez: projenin çıktısı devre. Test seçime karışmasın diye yalnız 55 doğrulama görüntüsü.

**Derste karşılığı:** Model seçimi, eşli karşılaştırma, bootstrap güven aralığı.

**Ara çıktı:** `outputs/kaggle14_model/model_secimi/`, `outputs/kaggle16_akim/` (yerel).

<details><summary>Kritik parametreler</summary>

| Sabit | Değer | Neden |
|---|---|---|
| `DEFAULT_MODELS` | `"k3=kaggle-3-egitim-1280,k12=kaggle-12-ek-…` | Karşılaştırılan modeller: {kısa ad: ağırlığı üreten Kaggle not defteri}. Varsayılan Kaggle 14'ün üçlüsüdür; MODELS ortam değişkeni ("ad=not_defteri,ad=not_defteri") başka bir karşılaştırma için bunu değiştirir (Kaggle 16). |
| `WIRE_INPUT` | `"cizgi_temiz"` | Uygulamadaki tel girdisi. |

</details>

| İşlev | Satır | Ne yapar |
|---|---|---|
| `prepare` | 24 | Yalnız doğrulama görüntülerini indirir (goruntuler.csv). |
| `find_weights` | 30 | Adı verilen not defterinin eğitilmiş modelini bulur. |
| `detect` | 38 | Her modelle, uygulamadaki tespit işleviyle kutular. |
| `build_image` | 50 | Tek görüntü × model için netlist (uygulamadaki ayarlarla). |
| `build_all` | 61 | Bütün görüntü × model çiftleri için netlist. |
| `score` | 81 | Puanlama: bağlantı F1'i, tam devre ve ngspice oranları (netlist_ozet.csv, netlist_puanlar.csv). |

### `src/zenodo_zip.py` (95 satır, 4 işlev)

**Katman:** Yardımcı

**Ne yapar:** 5 GB'lık CGHD zip'inden yalnız istenen dosyaları HTTP aralık isteğiyle indirir.

**Neden bu yöntem:**
Ham veri yerel diske indirilmiyor; Kaggle'da da yalnız gereken görüntüler. Her dosya CRC ile doğrulanır, geçici hatada yeniden denenir.

**Derste karşılığı:** —

**Ara çıktı:** —

<details><summary>Kritik parametreler</summary>

| Sabit | Değer | Neden |
|---|---|---|
| `MAX_TRIES` | `10` | Neden: Zenodo yoğunken 429/5xx dönüyor veya bağlantıyı yarıda kesiyor (Aşama 3'te görüldü). |
| `THREADS` | `3` | Neden az: Zenodo'nun istek sınırını zorlamamak için. |
| `LOCAL_HEADER` | `30` | Zip yerel başlığının sabit kısmı (bayt). |
| `HEADER_MARGIN` | `1024` | Başlıktaki ad ve ek alanlar için pay. |

</details>

| İşlev | Satır | Ne yapar |
|---|---|---|
| `get_range` | 23 | [start, end] bayt aralığını indirir; geçici hatada artan sürelerle bekleyip yeniden dener. |
| `RemoteZip` | 40 | zipfile dosya listesini okuyabilsin diye seek/read çağrılarını aralık isteğine çevirir (zipfile bu arayüzü ister). |
| `fetch` | 71 | Tek dosyayı tek istekle indirir, açar, CRC ile doğrular ve out_dir altına yazar. |
| `download` | 89 | names listesindeki dosyaları indirir. |

## Hazır kod: `third_party/circuit_digitization/` (katman 3)

- Kaynak: https://github.com/boscochanam/circuit-digitization, commit 1272046, MIT lisansı. 36 dosya **değiştirilmeden** alındı.
- Kullandığımız üç parça: tel parçalarını çıkarma (`benchmark/experiment_harness.py`, ayar `best_candidate_v4`: Sauvola eşikleme,
  kapama, küçük bileşen silme, bağlantılı bileşen başına PCA ile doğru), uçları elemanlara bağlama (`core/join_strategies.py`,
  `scale_completion`) ve CGHD maske + poligonlarından referans bağlantı üretme (`benchmark/revision2/cghd_ref.py`).
- Kopyalamadan önce güvenlik açısından okundu: ağ erişimi, komut çalıştırma, eval, pickle, dosya silme yok
  (`third_party/circuit_digitization/KAYNAK.md`).
- Neden hazır: tel takibinin yayımlanmış ve ölçülmüş bir çözümü vardı; zamanı girdiyi hazırlamaya ve sonucu düzeltmeye harcadık.
  Bizim eklemelerimiz test F1'ini 0,705'ten 0,794'e çıkardı.
