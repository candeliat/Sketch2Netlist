# Sketch2Netlist: El Çizimi Devre Şemalarının Dijitalleştirilmesi

*Sayısal Görüntü İşleme dönem projesi — rapor taslağı. Bütün sayılar `outputs/sonuclar_ozet.md` ile aynıdır.*

## Özet

Kâğıda elle çizilmiş elektrik devre şemalarının fotoğraflarından SPICE netlisti üreten bir sistem geliştirdik. Sistem üç ayrı
katmandan oluşur: (1) bizim yazdığımız klasik görüntü işleme (gölge düzeltme, adaptif eşikleme, morfoloji, defter çizgisi ve kalem
rengi ayıklama, mürekkep izleme, uç rolleri), (2) bizim eğittiğimiz modeller (22 sınıflı YOLO26s eleman tespiti, akım kaynağı
modeli, YOLO26s-cls yön sınıflandırıcısı) ve (3) hazır sistemler (el yazısına ince ayarladığımız PaddleOCR ve tel parçalarını
çıkaran açık kaynaklı circuit-digitization kodu). CGHD veri setinde, eğitimde hiç görülmemiş 5 çizerin test görüntülerinde eleman
tespiti mAP50 0,760, değer okuma (uçtan uca) %83,4 doğru, bağlantı yapısı (aynı düğümdeki eleman çiftleri) F1 0,793 ve 39 test
devresinin 12'si tamamen doğru çıktı. Sistem bir mobil/web uygulaması ve Streamlit arayüzüyle kullanılabiliyor; hatalar elle
düzeltilebiliyor.

## 1. Giriş

Devre şemaları derslerde ve laboratuvarda çoğunlukla elle çizilir. Bir çizimi simülasyon programına aktarmak için elemanları,
değerlerini ve bağlantıları yeniden girmek gerekir. Bu iş zaman alır ve hataya açıktır.

Problem üç alt problemden oluşur:
1. **Eleman tespiti:** Direnç, kondansatör, kaynak gibi sembollerin yerini ve türünü bulmak.
2. **Değer okuma:** "4k7", "100µF" gibi el yazısı değerleri okuyup doğru elemana bağlamak.
3. **Bağlantı çıkarma:** Hangi eleman uçlarının aynı tel ağına (düğüme) bağlı olduğunu bulmak.

Projenin hedefi, telefonla çekilmiş bir fotoğraftan çalıştırılabilir bir SPICE netlisti üretmek ve sonucu kullanıcıya temiz bir şema
olarak göstermektir. Ders kapsamı gereği büyük dil modeli ya da görsel dil modeli kullanılmadı; doğruluk algoritmalar ve
eğittiğimiz modellerle artırıldı.

## 2. İlgili çalışmalar

- **CGHD veri seti** (Thoma vd., 2021): 33 çizerden 3.000'i aşkın el çizimi şema fotoğrafı, kutu etiketleri, yazı içerikleri, bir
  kısmında segmentasyon maskesi ve eleman poligonları. Bu çalışmanın ana verisi (v16).
- **Modüler graf çıkarma** (Bayer vd., 2024): Aynı problemin akademik çözümü; şemayı ayrı modüllerle (tespit, yazı, bağlantılar)
  bir grafa çevirir. Bizim sistemimiz bu fikrin sadeleştirilmiş bir sürümüdür: eleman uçları kutu kenarlarından ve kurallarla, teller
  hazır bir kod ve kendi düzeltmelerimizle bulunur.
- **circuit-digitization** (MEDAL Research Group, MIT lisansı): Telleri bağlantılı bileşen + PCA ile düz parçalara çeviren ve uçları
  elemanlara bağlayan kod; CGHD'nin 31 insan doğrulamalı görüntüsünde F1 0,884 raporluyor. Ayrıca CGHD maske ve poligonlarından
  referans bağlantı üreten bir araç içeriyor (insanla uyumu F1 ≈ 0,97). Bu iki parçayı değiştirmeden kullandık.
- **Digitize-HCD** (Ahmed vd., 2025): 1.277 el çizimi şema; akım kaynağı ve op-amp örnekleri bakımından zengin. Ek veri olarak denendi.
- **YOLO** (Ultralytics) ve **PaddleOCR** (PP-OCRv6): Kullandığımız hazır mimari ve OCR sistemi.

## 3. Veri seti

CGHD v16: 3.269 etiketli görüntü, 33 çizer, 246.854 kutu. 59 özgün sınıf 22 sınıfa indirildi: en yaygın 20 sembol, entegre devre ve
mantık kapısı ayrı sınıf, nadir semboller `other_component`.

**Çizere göre bölme.** Her devre aynı çizer tarafından iki kez çizilmiş ve her çizimin dört fotoğrafı var. Görüntüleri rastgele
bölmek aynı çizimi hem eğitime hem teste koyar (veri sızıntısı). Bu yüzden çizerleri bütün olarak böldük: eğitim 2.309 görüntü
(%70,6), doğrulama 480 (çizer 7, 9, 11, 23, 26), test 480 (çizer 5, 24, 25, 27, 31). Bölme tohumu, her sınıfın doğrulama ve testte en az
30 kutusu olacak biçimde yalnız sınıf sayılarına bakılarak seçildi.

**Veri tuzakları.** 253 fotoğrafta etiketler EXIF ile döndürülmüş görüntüye göre; 132 XML'de görüntü boyutu yer tutucu (1000×1000).
İkisi de veri hazırlamada ayrı ayrı ele alındı ve beş doğrulama görseliyle gözle denetlendi (`outputs/kaggle1_v3/rapor/`).

**Bağlantı referansı.** Maskesi ve poligonu olan 55 doğrulama ve 39 test görüntüsü (toplam 94). CGHD'de yalnız 12 LTspice dosyası
olduğu için referans bağlantılar maske ve poligonlardan üretildi.

![Veri seti örneği](../outputs/kaggle1_v3/rapor/ornek_kutular.png)

## 4. Yöntem

![Akış](gorseller/on_isleme.jpg)

Akış: fotoğraf → dikleştirme → eleman tespiti → tel girdisinin hazırlanması → tel parçaları ve düğümler → yön ve uç rolleri →
yazı okuma ve bağlama → netlist → temiz şema. Kod: `src/pipeline.py`.

### 4.1 Katman 1: Klasik görüntü işleme (bizim yazdığımız)

**Ön işleme (`src/preprocessing.py`).**
- *Gri tonlama / en koyu kanal:* Kırmızı kalem gri tonlamada silik kalıyor; her pikselde en koyu renk kanalı alınınca çizgi kopmuyor.
- *Gölge düzeltme:* Parlaklık ≈ yüzey rengi × aydınlatma. Uzun kenarın %1'i boyunda kare çekirdekle morfolojik kapama mürekkebi
  silip zemini tahmin eder (basamak izleri Gauss bulanıklaştırmayla yumuşatılır); görüntü zemine bölünür.
- *Adaptif Gauss eşikleme:* Her piksel, komşuluğunun (uzun kenarın %40'ı) Gauss ağırlıklı ortalamasından 40 düzey koyuysa
  mürekkeptir. Parametreler 252 eğitim maskesinde seçildi.
- *Temizlik:* 100 pikselden küçük bağlantılı bileşenler silinir. Açma ve kapama denendi, görülmemiş çizerlerde zararlı çıktı.
- *Perspektif düzeltme:* Canny → kontur → 4 köşeli en büyük dış kontur → homografi. Kâğıt kenarı nadiren bulunduğu için uygulamada kapalı.

**Tel girdisinin hazırlanması.**
- *Yazıları silme:* Yazı kutuları kâğıt rengiyle boyanır; yoksa tel uçlarını kendine çekiyordu (C276'da 100 düğüm → 36).
- *Defter çizgisi silme:* Olasılıksal Hough ile uzun düz çizgiler bulunur; uzaklık dönüşümüyle ölçülen yarı kalınlığı kalemin
  %70'inden azsa silinir.
- *Kalem rengiyle ayıklama:* Kalem renkliyse (Lab a-b düzleminde kâğıttan farkı ≥ 12) kalemin rengini taşımayan mürekkep silinir.
- *Çizgili kâğıt temizliği:* Kalemin koyuluğu, rengi ve kalınlığı tespit edilen elemanların içinden öğrenilir. Kaleme benzemeyen en
  az 4 ayrı uzun çizgi varsa kâğıt çizgili sayılır ve bu çizgiler silinir; şema dışı atılır.

**Tel sonrası kurallar (`src/wires.py`).**
- *Kesişim köprüsü:* Kesişim kutusunda karşılıklı duran iki tel tek tele çevrilir; köprüyle geçen teller birleşmez.
- *Mürekkep izleme:* Eleman kutuları silinmiş mürekkepte bağlantılı bileşen etiketlenir; aynı kesintisiz mürekkep üstündeki teller
  aynı düğüme bağlanır (kısa devre yaratacak birleştirme reddedilir).
- *Yanlış birleşme kuralları:* Kesişimle aynı yerdeki birleşim noktası atılır; başka elemanları saran "diğer eleman" kutusuna uç
  verilmez; hiçbir elemana değmeyen mürekkep ve uçlara değen gerilim okları (uzaklık dönüşümüyle bir ucunda ok başı olan tel) tel sayılmaz.
- *Uç ekseni:* İki uçlu elemanın uçları, tellerin kutuya geldiği yandan belirlenir.

**Uç rolleri (`src/roles.py`, `src/emitter.py`).** Pilde uçtaki iki plakadan uzunu + uçtur. Transistörde emetör, bacak çizgisi
boyunca olağan kalınlığı aşan mürekkebin (ok başı) bulunduğu bacaktır. Op-amp'ta "+" işareti girişin hizasındaki dikey çizgiden,
akım kaynağının yönü dairenin içindeki okun uçlarının genişliğinden bulunur.

**Dikleştirme (`src/upright.py`).** Yan duruş tespit güveninden, dönme yönü OCR'dan bulunur. Eğim, tellerin yataydan sapmasının boyla
ağırlıklı ortancasıdır; 4°'den büyükse düzeltilir.

**Fotoğraf denetimi (`src/photo_check.py`).** Bulanıklık, en keskin kenarlardaki Laplace / gradyan oranıyla ölçülür; karanlık ve
küçük fotoğraf için de uyarı verilir. Yaygın "Laplace varyansı > 100" kuralı bizim verimizde net ve bulanık fotoğrafları ayırmadı.

### 4.2 Katman 2: Eğittiğimiz modeller

**Eleman tespiti.** YOLO26s, 1280 piksel girdi, Kaggle T4, batch 6, erken durdurma (sabır 25). En iyi dönem doğrulama mAP'iyle
seçildi. 1024 ile 1280 karşılaştırıldı; küçük semboller (birleşim, kesişim) için 1280 seçildi. Uygulamada elemanlar görüntüye göre
çok büyükse (yakın çekim) görüntü kâğıt rengiyle genişletilip tespit yinelenir (hedef eleman/görüntü oranı 0,06).

**Akım kaynağı modeli.** CGHD'de akım kaynağı etiketi olmadığı için Digitize-HCD'den 792 DC ve 414 AC akım kaynağı eklenerek aynı
model yeniden eğitildi (HCD'nin son %15'i ayrıldı). Bağlantı F1'inde ana modelden açıkça iyi olmadığı için yalnız akım kaynağı
kutuları için kullanılıyor; aynı yere konmuş ana model kutusu (IoU ≥ 0,5) çıkarılıyor.

**Yön sınıflandırıcısı.** Yönü önemli elemanların (diyot, LED, kutuplu kondansatör, kaynaklar, pil, transistör, op-amp) kırpıntıları
dört yöne (0/90/180/270) sınıflandırılır. Eğitim verisi her kırpıntının dört döndürülmüş kopyasıyla çoğaltıldı; çapraza yakın
(sınıf sınırına 15°'den yakın) etiketler eğitime alınmadı.

### 4.3 Katman 3: Hazır sistemler

**OCR.** PaddleOCR'ın yalnız tanıma modeli kullanılır; yazının yerini YOLO bulur. Hazır model EasyOCR'dan belirgin iyi (Ω ve µ
karakterlerini tanıyor). Eğitim ve doğrulama çizerlerinin 76.424 yazı kırpıntısıyla ince ayarlandı (en iyi dönem doğrulamada: 2).

**OCR üstündeki bizim kurallarımız (`src/ocr.py`, `src/ctc.py`).**
- *Değere çevirme:* SI ön ekleri, "4k7" gibi ara ekli yazım, tipik OCR hataları ("Ω" → "2") için eğitim okumalarından çıkarılmış
  kurallar; birimsiz sayılar elemanın türüne göre ("470" direncin yanında 470 Ω).
- *Bağlamlı CTC çözme:* Okuma yanındaki elemana uymuyorsa ışın aramasıyla diğer olası okumalar ve kural önerileri CTC ileri
  algoritmasıyla puanlanır; elemana uyan ve en olası okumadan en çok 3 log olasılık düşük olan seçilir (pay doğrulamada seçildi).
- *Yazı–eleman bağlama:* Türü uyan ve yakın çiftler arasından bağlanan yazı sayısını en çok, toplam uzaklığı en az yapan atama
  Macar algoritmasıyla seçilir.

**Tel parçaları (circuit-digitization).** Hazırladığımız ikili görüntüde bağlantılı bileşenler bulunur, her biri ana eksenine göre
düz parçaya çevrilir, uçlar eleman uçlarına ölçeğe göre bağlanır (`scale_completion`). Kod değiştirilmeden alındı, güvenlik açısından
okundu (`third_party/circuit_digitization/KAYNAK.md`).

### 4.4 Netlist ve çıktılar

`src/netlist.py` elemanları, değerleri, düğümleri ve rolleri SPICE metnine çevirir. 0 düğümü toprak sembolü ya da "GND" yazısından,
yoksa kaynağın − ucundan seçilir. Açık uçlardaki "+12V" gibi yazılar kaynak satırına dönüşür. Okunamayan değer uydurulmaz: `.param`
ile varsayılan konur ve işaretlenir. Topraktan kopuk düğüm varsa uyarı yazılır ve 1 TΩ kaçak direnç eklenir. Ayrıca JSON, malzeme
listesi, düğümleri renkli gösteren görsel, temiz şema (`src/schematic.py`) ve Falstad devresi (`src/falstad.py`) üretilir.

### 4.5 Arayüz

Telefon ya da tarayıcı fotoğrafı aynı ağdaki dizüstündeki FastAPI sunucusuna gönderir (`server/api.py`); arayüz React Native / Expo.
Sonuçlar dört sekmede gösterilir ve elle düzeltilebilir (tür, değer, bağlama, ayırma, kutup çevirme). Ara adımları göstermek için
Streamlit arayüzü (`app.py`) aynı akışı kullanır.

## 5. Deneyler ve sonuçlar

Kural: ayarlar eğitim ya da doğrulama kümesinde seçildi; test yalnız raporlandı. Her eğitim tek tohumla bir kez yapıldı.

### 5.1 Eşikleme

| Yöntem (temizlikli, piksel F1) | Eğitim (252) | Doğrulama (55) | Test (39) |
|---|---|---|---|
| Sabit eşik | 0,423 | 0,348 | 0,290 |
| Otsu | 0,319 | 0,235 | 0,239 |
| Adaptif Gauss | 0,690 | 0,590 | 0,588 |
| **Gölge düzeltme + adaptif Gauss** | **0,737** | **0,624** | **0,662** |

![Eşikleme karşılaştırması](gorseller/esikleme_karsilastirma.jpg)

Otsu, ışığı eşit olmayan fotoğrafta tek eşik seçtiği için en kötü sonucu verdi. Gölge düzeltmenin katkısı temizliksiz ölçümde küçük
(test 0,643 / 0,628). Piksel doğruluğu yöntem seçimine uygun değil: boş sayfa testte 0,966 alıyor.

### 5.2 Eleman tespiti

| Model | Doğrulama mAP50 / 50-95 | Test mAP50 / 50-95 | Test P / R |
|---|---|---|---|
| 1024 piksel | 0,804 / 0,585 | 0,727 / 0,528 | 0,795 / 0,716 |
| **1280 piksel (kullanılan)** | **0,825 / 0,609** | **0,760 / 0,562** | **0,828 / 0,734** |
| + Digitize-HCD | 0,835 / 0,617 | 0,750 / 0,546 | |
| + HCD + sentetik | 0,848 / 0,621 | 0,750 / 0,549 | |

![Tespit örneği](gorseller/tespit.jpg)

En iyi sınıflar mantık kapısı, direnç, kondansatör, BJT (mAP50 ≥ 0,95). En kötüleri op-amp (0,17), other_component (0,25), entegre
devre (0,46) ve DC kaynak (0,51). Hata analizi: testteki 104 op-amp'in 88'i tek çizerden ve bu çizer op-amp'i dikdörtgen içinde çiziyor;
eğitimde dikdörtgen "entegre devre" demek. other_component'in 321 test kutusunun 184'ü yalnız bu çizerde olan "probe" sınıfı. Ek veri
doğrulamayı artırdı ama testi artırmadı; test çizerlerinin sorunları ek veride yok.

Karışıklık matrisi: `outputs/kaggle3_1280/egitim_ciktilari/test_confusion_matrix_normalized.png`.

### 5.3 Değer okuma

| Sistem | Kutular | Tam eşleşme | CER | Değer doğru |
|---|---|---|---|---|
| EasyOCR | gerçek | 0,172 | 0,570 | 0,194 |
| PaddleOCR hazır + kurallar | gerçek | 0,593 | 0,195 | 0,596 |
| PaddleOCR hazır + kurallar | YOLO | 0,565 | 0,237 | 0,581 |
| **İnce ayarlı + bağlamlı CTC** | gerçek | **0,789** | **0,103** | **0,874** |
| **İnce ayarlı + bağlamlı CTC** | YOLO | **0,742** | **0,151** | **0,834** |

Test: 8.796 yazı, 2.117 değer. Kurallar hazır modelin değer doğruluğunu 0,468'den 0,596'ya çıkardı. En büyük kazanç ince ayardan
(uçtan uca 0,581 → 0,820). Bağlamlı CTC'nin katkısı küçük ve karışık (doğru +1,4 puan, yanlış +0,3 puan). Yazı–eleman bağlamada
Macar algoritması açgözlü yöntemin 6 hatasından 4'ünü düzeltti (10 test görüntüsü, gözle).

### 5.4 Bağlantılar ve netlist

Ölçü: aynı düğüme bağlı elektriksel eleman çiftleri (precision, recall, F1). Referans CGHD maske ve poligonlarından.

| Bölüm | Kutular | Toplam F1 | Görüntü ort. | Tam doğru devre | ngspice çözülen |
|---|---|---|---|---|---|
| Doğrulama (55) | gerçek | 0,828 | 0,867 | 15 / 55 | 50 / 55 |
| Doğrulama (55) | YOLO | 0,726 | 0,785 | 9 / 55 | 52 / 55 |
| Test (39) | gerçek | 0,836 | 0,878 | 18 / 39 | 36 / 39 |
| **Test (39)** | **YOLO** | **0,793** | **0,804** | **12 / 39** | **37 / 39** |

Gelişim (YOLO kutusu, toplam F1, doğrulama / test): hazır kod tek başına 0,581 / –; Aşama 3 ikilisi ve defter çizgisi silme
0,613 / 0,705; kesişim köprüsü 0,618 / 0,708; uç ekseni 0,627 / 0,756; kalem rengi 0,668 / 0,756; mürekkep izleme ve çizgili kâğıt
temizliği 0,688 / 0,775; yanlış birleşme kuralları 0,725 / 0,794.

Doğrulamadaki yanlış bağlantıların çoğu tek bir kalabalık çizimden (C276); o çizim hariç doğrulama F1 0,826. Gerçek kutularla
YOLO kutuları arasındaki fark (test 0,836 / 0,793), tespit hatalarının bağlantıya maliyetidir.

**Yön ve roller.** Yön sınıflandırıcısı testte %96,7 doğru (969 eleman). Küçük kümelerde ölçülen kurallar: emetör bacağı
13/19 → 18/19 (test, gözle etiket), DC kaynak + ucu 1/13 → 12/13, pil kutbu %92,6 → %95,0.

### 5.5 Model seçimi

Ek veriyle ve akım kaynağıyla eğitilen modeller, yalnız 55 doğrulama görüntüsünde bağlantı F1'iyle ana modelle karşılaştırıldı.
Farkların %95 güven aralığı sıfırı kapsadı (örneğin k15 için −0,057..+0,128; k15'in üstünlüğü tek görüntüden geliyor). Ana model
değişmedi; akım kaynağı modeli yalnız akım kaynakları için eklendi. CGHD'nin 94 görüntüsünde akım kaynağı modeli hiç kutu eklemedi,
yani bu ekleme CGHD sonuçlarını değiştirmiyor.

### 5.6 Başarısız denemeler

| Deneme | Sonuç |
|---|---|
| Ok yönünden NPN/PNP | Testte 10/19; "hepsi NPN" 15/19. Alınmadı |
| Yazıdan sınıf düzeltme | 480 doğrulama görüntüsünde 7 düzeltme, 200'ü aşkın bozma |
| Eşikleme sonrası açma/kapama | Görülmemiş çizerlerde ince çizgiyi siliyor (0,628 → 0,588) |
| CLAHE | Gölge + adaptif zincirinde zararlı (0,713 → 0,680, eğitim) |
| Tel ucunu geri çekme | F1 0,655 → 0,624 |
| Temizlikten önce mürekkep izleme | Yanlış çift 65 → 215 |
| Dört yönde yön ortalaması | %95,0 → %92,3 |
| Laplace varyansıyla bulanıklık | Net fotoğraflarda 56–3442; ayırmıyor |

## 6. Tartışma

**Ne işe yaradı.** Bağlantıdaki kazancın çoğu, hazır tel koduna verdiğimiz girdiyi temizlemekten (defter çizgisi, kalem rengi,
yazılar) ve onun sonucunu basit geometrik kurallarla düzeltmekten geldi. OCR'da en büyük kazanç ince ayardan geldi; kurallar ve
bağlam daha küçük katkı yaptı.

**Sınırlamalar.**
- *Alan kayması:* Test çizerlerinden biri op-amp'i dikdörtgen içinde çiziyor; model bunu eğitimde görmediği için entegre devre sanıyor.
  Ek veri bu sorunu çözmedi.
- *Kalabalık çizimler:* Birbirine çok yakın elemanlarda hazır bağlama kodu bir tel ucunu iki elemana birden bağlayabiliyor.
- *Değerler:* Değerlerin yaklaşık %17'si yanlış okunuyor ya da çevrilemiyor.
- *Eksik sınıflar:* Ampermetre, voltmetre, trafo, optokuplör ayrı sınıf değil; netliste girmiyor.
- *Transistör tipi:* Çizimden güvenilir ölçülemedi; parça adı okunmazsa NPN varsayılıyor.
- *Fotoğraf koşulları:* Koyu zemine açık renkli çizim, kareli kâğıt ve eğik açıyla çekim (perspektif uygulamada kapalı) sorunlu.
- *Değerlendirme:* Bağlantı testi 39 görüntü; birçok farkın güven aralığı sıfırı kapsıyor. Küçük kümelerde ölçülen kurallar (emetör,
  kutup) gözle etiketlenmiş az örneğe dayanıyor. Kendi telefon fotoğraflarımızla sistematik ölçüm yapılmadı.
- *Test kullanımı:* Test her geliştirme adımından sonra ölçüldü; hiçbir ayar test sonucuna göre seçilmedi, iki istisna dışında:
  gerilim oku eşikleri bir test görüntüsüne bakılarak seçildi ve Aşama 7'deki iki hata test görüntülerini de içeren günlüklerden bulundu.

**Gelecek çalışma.** Uç noktası modeli (Bayer vd. gibi), dikdörtgen op-amp örnekleriyle eğitim, ölçü aletleri için sınıf, telefon
fotoğraflarıyla ölçüm ve perspektif düzeltmenin değerlendirilmesi.

## 7. Sonuç

Elle çizilmiş devre fotoğrafından çalıştırılabilir SPICE netlistine kadar uçtan uca bir sistem kuruldu. Görülmemiş çizerlerde
elemanların büyük kısmı bulunuyor (mAP50 0,760), değerlerin %83'ü doğru okunuyor, eleman çiftlerinin bağlantısı F1 0,793 ile çıkıyor
ve test devrelerinin 37/39'u simülatörde çözülebiliyor. Tamamen doğru devre oranı (12/39) henüz düşük olduğu için sistem, kullanıcının
sonucu gördüğü ve düzeltebildiği bir yardımcı olarak tasarlandı.

## Kaynaklar

1. Thoma, F., Bayer, J., Li, Y., Dengel, A. (2021). *A Public Ground-Truth Dataset for Handwritten Circuit Diagram Images.* ICDAR 2021.
   Veri: CGHD v16, Zenodo, doi:10.5281/zenodo.17469897 (CC BY 4.0).
2. Bayer, J., van Waveren, L., Dengel, A. (2024). *Modular Graph Extraction for Handwritten Circuit Diagram Images.* arXiv:2402.11093.
3. Ahmed, N. vd. (2025). *Digitize-HCD.* Data in Brief 59, 111315.
4. Ultralytics YOLO belgeleri ve kodu: https://docs.ultralytics.com, https://github.com/ultralytics/ultralytics (AGPL-3.0).
5. PaddleOCR belgeleri ve kodu: https://github.com/PaddlePaddle/PaddleOCR (PP-OCRv6).
6. circuit-digitization, MEDAL Research Group: https://github.com/boscochanam/circuit-digitization (MIT; commit 1272046).
7. Otsu, N. (1979). A Threshold Selection Method from Gray-Level Histograms. *IEEE Trans. SMC* 9(1).
8. Graves, A., Fernández, S., Gomez, F., Schmidhuber, J. (2006). Connectionist Temporal Classification. *ICML 2006.*
9. Kuhn, H. W. (1955). The Hungarian Method for the Assignment Problem. *Naval Research Logistics Quarterly* 2.
10. Matas, J., Galambos, C., Kittler, J. (2000). Robust Detection of Lines Using the Progressive Probabilistic Hough Transform. *CVIU* 78(1).
11. Canny, J. (1986). A Computational Approach to Edge Detection. *IEEE TPAMI* 8(6).
12. Zuiderveld, K. (1994). Contrast Limited Adaptive Histogram Equalization. *Graphics Gems IV.*
13. ngspice: https://ngspice.sourceforge.io; Falstad CircuitJS: https://www.falstad.com/circuit/.
