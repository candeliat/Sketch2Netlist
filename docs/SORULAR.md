# Hocanın sorabileceği sorular

Cevaplar kısa tutuldu; ayrıntı ve sayıların kaynağı `docs/SAVUNMA.md` ve `outputs/sonuclar_ozet.md` içinde.

## A. Genel ve tasarım

**1. Proje ne yapıyor, tek cümleyle?**
Kâğıda elle çizilmiş devre şemasının fotoğrafından elemanları, değerlerini ve bağlantılarını çıkarıp SPICE netlisti ve temiz bir
şema üretiyor.

**2. Hangi kısmı siz yazdınız, hangi kısım hazır?**
Üç katman ayrı:
- Klasik görüntü işleme (bizim): gölge düzeltme, eşikleme, morfoloji, defter çizgisi silme, kalem rengi ayıklama, mürekkep izleme,
  uç rolleri, emetör bulma, dikleştirme, şema çizimi.
- Eğittiğimiz modeller: YOLO26s eleman tespiti (22 sınıf), akım kaynağı modeli, YOLO26s-cls yön sınıflandırıcısı. Mimari hazır
  (Ultralytics), eğitim, veri hazırlığı ve bölme bizim.
- Hazır sistem: PaddleOCR (el yazısına ince ayarını biz yaptık) ve tel parçalarını çıkarıp eleman uçlarına bağlayan
  circuit-digitization kodu (MIT lisanslı, `third_party/`, değiştirilmeden). Hazır OCR'ın üstündeki değer kuralları, bağlamlı CTC
  çözme ve yazı–eleman bağlama bizim.

**3. Neden üç katman? Hepsini bir derin modele yaptıramaz mıydınız?**
Bağlantı çıkarmak için etiketli veri az (CGHD'de yalnız 346 maske) ve bağlantı bilgisi sınıflandırma değil, topoloji. Tel takibi
klasik yöntemle açıklanabilir ve hatası görülebiliyor. Eleman tanıma ise el çiziminde kurala dökülemeyecek kadar değişken; orada model şart.

**4. Neden büyük dil modeli ya da görsel dil modeli kullanmadınız?**
Proje kuralı: ders görüntü işleme. Doğruluğu algoritma ve eğittiğimiz modellerle artırdık (ince ayar, CTC çözme, kurallar).
Ayrıca sonuçların nereden geldiğini açıklayabilmemiz gerekiyor.

**5. Sisteminizin zayıf noktaları neler?**
- Op-amp testte zayıf (recall 0,15): test çizeri op-amp'i dikdörtgen çiziyor, model entegre devre sanıyor.
- Birbirine çok yakın elemanlarda teller yanlış birleşiyor (C276 tek başına doğrulamadaki yanlışların çoğu).
- Değerlerin yaklaşık %17'si yanlış okunuyor ya da çevrilemiyor.
- Transistör tipi (NPN/PNP) çizimden ölçülemiyor; parça adı okunmazsa NPN varsayılıyor.
- Ampermetre, voltmetre, trafo, optokuplör için sınıf yok.
- Koyu zemine açık renkli çizimde eşikleme çalışmıyor.
- Kendi telefon fotoğraflarımızla sistematik ölçüm yapılmadı.

## B. Veri ve değerlendirme

**6. Veriyi neden çizere göre böldünüz?**
CGHD'de her devre aynı kişi tarafından iki kez çizilmiş ve her çizimin dört fotoğrafı var. Rastgele bölseydik aynı çizimin
fotoğrafları hem eğitime hem teste düşerdi; model el yazısını ezberler, test sonucu yapay olarak yüksek çıkardı (veri sızıntısı).
Test çizerlerinin (5, 24, 25, 27, 31) hiçbir çizimi eğitimde yok.

**7. Bölmeyi nasıl seçtiniz?**
Çizerler bütün olarak taşındığı için ilk bölmede testte hiç AC kaynak yoktu. Her sınıfın doğrulama ve testte en az 30 kutusu olan
ilk tohumu (29) seçtik. Tohum yalnız sınıf sayılarına bakılarak seçildi, model sonucuna bakılmadı. Oranlar %70,6 / %14,7 / %14,7.

**8. Doğrulama ile test arasındaki fark ne, test kümesini nasıl kullandınız?**
Bütün ayarlar (eşik, dönem, pay, kural eşikleri) eğitim ya da doğrulama kümesinde seçildi. Test yalnız raporlandı. İki istisnayı
raporda yazdık: gerilim oku kuralının eşikleri bir test görüntüsünün (C282) okları görülerek seçildi; Aşama 7'deki iki hata test
görüntülerini de içeren günlüklerden bulundu.

**9. mAP nedir?**
Her sınıf için precision–recall eğrisinin altındaki alan (AP), sınıflar üzerinden ortalanır. mAP50'de tahmin kutusu gerçek kutuyla
IoU ≥ 0,5 ise doğru sayılır; mAP50-95 bu eşiği 0,50'den 0,95'e 0,05 adımla değiştirip ortalar, yani kutunun ne kadar tam
oturduğunu da ölçer. Bizim test sonucumuz mAP50 0,760, mAP50-95 0,562.

**10. IoU nedir?**
İki kutunun kesişim alanının birleşim alanına oranı (0–1). Tespitin doğru sayılmasında, çift kutu ayıklamada ve akım kaynağı
kutusunun ana modelin kutusunun yerini almasında kullanıyoruz.

**11. Bağlantıları nasıl ölçtünüz?**
"Aynı düğüme bağlı eleman çiftleri" üzerinden precision, recall ve F1. Referans, CGHD'nin çizgi maskesi ve eleman poligonlarından
üretildi (circuit-digitization'ın yöntemi; yazarlara göre insan etiketiyle uyumu F1 ≈ 0,97). Tahmin edilen eleman referansla IoU'ya
göre Macar algoritmasıyla bire bir eşleniyor; eşleşmeyen tahminin çiftleri yanlış sayılıyor.

**12. Neden piksel doğruluğunu kullanmadınız?**
Kâğıdın büyük kısmı boş. Bomboş beyaz sayfa testte %96,6 piksel doğruluğu alıyor. Bu yüzden eşiklemede F1 (Dice) ve IoU kullandık.

**13. Sonuçlarınız ne kadar güvenilir?**
Test 39 maskeli görüntü (bağlantı) ve 480 görüntü (tespit). Bağlantı farklarının güven aralıklarını görüntüleri yeniden örnekleyerek
(bootstrap) hesapladık; bazı kazançların %95 aralığı sıfırı kapsıyor (örneğin son üç kural testte −0,010..+0,045). Her eğitim tek
tohumla bir kez yapıldı; az örnekli sınıflardaki farklar rastlantı olabilir.

## C. Klasik görüntü işleme

**14. Adaptif eşikleme sabit eşiklemeden neden daha iyi?**
Sabit eşik bütün görüntüye tek değer uygular; fotoğrafta ışık eşit değilse gölgeli köşe tamamen siyah, aydınlık köşe tamamen beyaz
olur. Adaptif Gauss eşikleme her pikseli kendi komşuluğunun ağırlıklı ortalamasıyla karşılaştırır, yerel ışığa uyum sağlar. Testte
F1: sabit 0,290, adaptif 0,588.

**15. Otsu neden bu kadar kötü çıktı (0,239)?**
Otsu histogramı iki sınıfa en iyi ayıran tek bir eşik bulur. Mürekkep görüntünün çok küçük bir kısmı olduğu ve ışık eşit olmadığı
için histogram iki tepeli değil; eşik kâğıdın gölgeli bölgesine düşüyor.

**16. Gölge düzeltme nasıl çalışıyor?**
Kameradaki parlaklık yaklaşık "yüzey rengi × aydınlatma". Büyük çekirdekli morfolojik kapama ile mürekkebi silip yalnız zemini
(aydınlatmayı) tahmin ediyoruz, sonra görüntüyü buna bölüyoruz. Zemin ~255'e çıkıyor, mürekkep koyu kalıyor. Testte adaptife
+0,074 F1 ekledi (temizlikli).

**17. CLAHE'yi neden kullanmadınız?**
Denedik; gölge + adaptif zincirinde zararlı çıktı (eğitimde en iyi F1 0,680, CLAHE'siz 0,713). Yerel kontrastı artırırken kâğıt
dokusunu da artırıyor.

**18. Morfolojik açma ve kapama ne işe yarıyor, neden kapalı?**
Açma (aşındırma + genişletme) küçük gürültüyü siler, kapama (genişletme + aşındırma) kopuklukları birleştirir. Eğitimde seçilen
açma görülmemiş çizerlerin ince kalem çizgilerini sildi (test 0,628 → 0,588), kapama F1'i artırmadı. Seçilen temizlik yalnız
100 pikselden küçük bağlantılı bileşenleri silmek.

**19. Bağlantılı bileşen analizini nerede kullanıyorsunuz?**
Küçük lekeleri silerken, akım kaynağının okunu daireden ayırırken ve kopuk tel düğümlerini birleştirirken (`follow_ink`): eleman
kutuları silinmiş mürekkepte aynı bileşen üstünde duran teller aynı düğüme bağlanıyor.

**20. İskeletleştirme ne işe yarar, kullandınız mı?**
İskeletleştirme çizgiyi bir piksel kalınlığa indirir; böylece çizginin uçları ve dallanma noktaları sayılabilir, tel bir graf olarak
izlenebilir. Ortam denemesinde çalıştırdık, ama son sistemde kullanılmıyor. Tel çıkarmada kullandığımız hazır ayar
(circuit-digitization, `best_candidate_v4`), eleman kutuları silinmiş mürekkepte bağlantılı bileşenleri bulup her bileşeni ana
eksenine (PCA) göre düz bir tel parçasına çeviriyor. Aynı kodun iskelet modu da var; yazarların ölçümünde seçilen ayar o değil.
Çizgi kalınlığını ölçmek için iskelet yerine uzaklık dönüşümü kullanıyoruz.

**21. Uzaklık dönüşümünü nerede kullandınız?**
Her mürekkep pikselinin en yakın kâğıda uzaklığı çizginin yarı kalınlığını verir. Defter çizgilerini (kalemden ince, uzun, düz)
silerken ve gerilim okunun ok başını (telin bir ucunda kalınlaşma) bulurken bu ölçüyü kullanıyoruz.

**22. Hough dönüşümünü nerede kullandınız?**
Olasılıksal Hough ile uzun düz çizgileri buluyoruz: defter çizgilerini silmek ve çizgili kâğıdı tanımak için (en az 4 ayrı uzun
"kaleme benzemeyen" çizgi varsa kâğıt çizgili sayılıyor).

**23. Perspektif düzeltme nasıl yapılıyor, neden uygulamada kapalı?**
Canny kenarları → konturlar → 4 köşeli en büyük dış kontur → köşeleri sıralama → homografi ile kuşbakışı. CGHD fotoğrafları kâğıda
sıkı çekildiği için 14 doğrulama görüntüsünün yalnız 1'inde kâğıt kenarı bulundu; ölçemediğimiz için uygulamada açmadık.

**24. Fotoğraf eğik ya da yan çekilmişse ne oluyor?**
Yan duruş tespit modelinin güveninden, hangi yöne döndürüleceği OCR'dan bulunuyor (28/28 doğru). Küçük eğim tellerin yataydan
sapmasının boyla ağırlıklı ortancasından ölçülüp 4°'den büyükse düzeltiliyor. Baş aşağı (180°) fotoğraf denetlenmiyor.

## D. Model (YOLO)

**25. Neden YOLO?**
Tek geçişte bütün kutuları buluyor, el çiziminde yaygın kullanılıyor ve CPU'da da birkaç saniyede çalışıyor (canlı demo için önemli).
Eğitimi ve ölçümü hazır araçlarla yapılabiliyor. Biz en yeni küçük sürümü (YOLO26s) seçtik: T4'te eğitilebiliyor, 9,5 milyon parametre.

**26. Neden 1280 piksel?**
Birleşim noktaları ve kesişimler çok küçük (1024'te kısa kenar ortancası 9–12 piksel). 1280'de test mAP50 0,727 → 0,760, kesişim
0,740 → 0,843. Bedeli çıkarım süresi (24 → 35 ms) ve eğitim süresi (2,5 → 3,8 saat).

**27. Ek veriyle neden daha iyi olmadı?**
Digitize-HCD ve sentetik görüntüler doğrulama mAP'ini artırdı (0,825 → 0,848) ama testte düşürdü (0,760 → 0,750); bağlantı F1'inde
fark güven aralığı içinde kaldı. Ek veri farklı çizim alışkanlıklarından geliyor; test çizerlerinin sorunu (dikdörtgen op-amp, probe)
bu veride yok. Bu yüzden ana model değişmedi.

**28. Akım kaynağını neden ayrı modelle buluyorsunuz?**
CGHD'de akım kaynağı etiketi yok. HCD'den iki sınıf ekleyip eğittiğimiz model bağlantı F1'inde ana modelden açıkça iyi değil (fark
tek görüntüden, %95 aralık sıfırı kapsıyor). Ama CGHD'de hiç sahte akım kaynağı bulmadı. Bu yüzden bütün elemanları ana model,
yalnız akım kaynaklarını ikinci model buluyor; aynı yere konmuş ana model kutusu (IoU ≥ 0,5) çıkarılıyor.

**29. Elemanın yönünü nasıl buluyorsunuz?**
Elemanın kırpıntısını dört yönden birine sınıflandıran ayrı bir model (YOLO26s-cls) eğittik; eğitimde her kırpıntı dört kez
döndürülüp çoğaltıldı. Test doğruluğu %96,7. Yön, diyotun anodunu, kaynağın + ucunu, transistörün bazını verir. Pillerde plaka
boyunu, transistörde emetörü ok başından, op-amp'ta "+" işaretinin dikey çizgisini klasik yöntemle ölçüyoruz.

## E. OCR ve değerler

**30. Neden PaddleOCR, neden EasyOCR değil?**
EasyOCR'ın karakter listesinde Ω ve µ yok. Testte gerçek kutularda tam eşleşme PaddleOCR 0,593, EasyOCR 0,172.

**31. İnce ayar ne kazandırdı?**
Eğitim ve doğrulama çizerlerinden 76.424 yazı kırpıntısıyla PaddleOCR'ın tanıma modelini ince ayarladık. Uçtan uca (YOLO kutuları)
değer doğruluğu 0,581 → 0,820. En büyük kazanç bu adımdan.

**32. Bağlamlı CTC çözme nedir?**
OCR her zaman adımında her karakterin olasılığını veriyor. Okunan metin yanındaki elemana uymuyorsa (direncin yanında "farad"),
ışın aramasıyla diğer olası okumaları ve kuralların önerdiği düzeltmeleri CTC ileri algoritmasıyla puanlayıp elemana uyan ve en
olası okumadan en çok 3 log olasılık düşük olanı seçiyoruz. Katkısı küçük: testte doğru değer +1,4–1,8 puan.

**33. Yazıyı hangi elemana bağlıyorsunuz?**
Türü uyan (farad yalnız kondansatöre) ve yeterince yakın çiftler arasından, bağlanan yazı sayısını en çok, toplam uzaklığı en az
yapan atamayı Macar algoritmasıyla seçiyoruz. Açgözlü yöntem alt alta dizili benzer elemanlarda çapraz bağlıyordu (10 test
görüntüsünde 6 yanlış → 2).

**34. Okunamayan değere ne oluyor?**
Uydurulmuyor. Netliste `.param` ile varsayılan bir değer konuyor ve satır "VARSAYILAN" diye işaretleniyor, şemada "?" yazılıyor.
Kullanıcı düzeltme ekranından değeri girebiliyor.

## F. Tel ve netlist

**35. Teller nasıl bulunuyor?**
Hazır kod (circuit-digitization) mürekkep görüntüsünden düz tel parçalarını çıkarıp uçlarını eleman uçlarına bağlıyor. Ona verdiğimiz
girdiyi biz hazırlıyoruz (gölge düzeltme, eşikleme, yazıları silme, defter çizgisi ve kalem rengi temizliği) ve sonucunu kendi
kurallarımızla düzeltiyoruz: kesişimde köprü, kopuk mürekkebi izleme, gerilim oklarını ve elemana değmeyen mürekkebi atma, saran
kutuya uç vermeme. Bu eklemeler test F1'ini 0,705'ten 0,794'e çıkardı.

**36. Netlistte 0 düğümü nasıl seçiliyor?**
Sırasıyla: toprak sembolü ya da "GND" yazısı, ilk kaynağın − ucu, besleme hattı dışındaki en kalabalık düğüm. Toprağa akım yolu
olmayan düğüm varsa uyarı yazılıyor ve simülasyon çözülebilsin diye 1 TΩ'luk kaçak direnç (rshunt) ekleniyor.

**37. Netlisti nasıl doğruladınız?**
Bağlantı F1'i (yukarıda), ngspice ile çalışma noktası analizi (testte 39 devrenin 37'si çözülüyor) ve Falstad'da açıp elle hesapla
karşılaştırma (C302'de akım 5,909 A, elle hesapla aynı).

**38. Sistem yanlış yaparsa kullanıcı ne yapabilir?**
Uygulamadaki düzeltme ekranından eleman türü ve değeri değiştirilebiliyor, iki uç bağlanabiliyor, bir uç ayrılabiliyor, kutup
çevrilebiliyor. Düzeltmeler fotoğrafı yeniden işlemeden uygulanıyor (0,05–0,6 sn).

## G. Uygulama

**39. Uygulamanın mimarisi ne?**
Telefon ya da tarayıcı fotoğrafı aynı ağdaki dizüstünde çalışan FastAPI sunucusuna gönderiyor; bütün işleme Python'da. Arayüz React
Native / Expo (web sürümünde denendi). Ara adımları göstermek için ayrıca Streamlit arayüzü var; ikisi de aynı `src/pipeline.py`'yi
kullanıyor.

**40. Bir fotoğrafın işlenmesi ne kadar sürüyor?**
Dizüstü işlemcisinde 12 MP fotoğrafta netlist 3–6 sn (ilk istek modeller yüklendiği için daha uzun), 48 MP fotoğrafta ~23 sn.
En yavaş adımlar OCR ve çizgili kâğıt temizliği.
