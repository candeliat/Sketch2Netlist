# Sonuçların özeti

Bütün sayılar Kaggle'da ölçüldü (yerelde yalnız puanlama yapıldı). Veri **çizere göre** bölündü: test görüntülerini çizen 5 kişinin
(çizer 5, 24, 25, 27, 31) hiçbir çizimi eğitimde ya da ayar seçiminde yok. Ayarlar eğitim ya da doğrulama kümesinde seçildi;
test her ölçümde yalnız raporlandı. İstisnalar tabloların altında yazıyor.

Son güncelleme: 18.12.2026 (Kaggle 10, 9. sürüm; kod bu sayılarla donduruldu).

## 1. Veri seti (CGHD v16)

| | Görüntü | Çizer | Not |
|---|---|---|---|
| Eğitim | 2.309 (%70,6) | 23 + d0, d-1 | |
| Doğrulama | 480 (%14,7) | 7, 9, 11, 23, 26 | Ayar seçimi |
| Test | 480 (%14,7) | 5, 24, 25, 27, 31 | Yalnız rapor |
| Toplam | 3.269 | 33 | 246.854 kutu, 22 sınıf |

- 59 özgün sınıf 22 sınıfa indirildi (20 nadir sembol `other_component`; IC ve mantık kapıları ayrı sınıf).
- Bölme tohumu (29), her sınıfın doğrulama ve testte en az 30 kutusu olacak biçimde yalnız sınıf sayılarına bakılarak seçildi.
- Kaynak: `outputs/kaggle1_v3/rapor/` (bolme_manifest.csv, bolme_sinif_dagilimi.csv).

## 2. Ön işleme: eşikleme (Aşama 3)

Segmentasyon maskesi olan görüntülerde piksel F1 (Dice). Parametreler 252 eğitim maskesinde seçildi.

| Yöntem (temizlikli) | Eğitim (252) | Doğrulama (55) | Test (39) |
|---|---|---|---|
| Sabit eşik | 0,423 | 0,348 | 0,290 |
| Otsu | 0,319 | 0,235 | 0,239 |
| Adaptif Gauss | 0,690 | 0,590 | 0,588 |
| **Gölge düzeltme + adaptif Gauss** | **0,737** | **0,624** | **0,662** |

- Temizliksiz: test 0,643 (gölge + adaptif) / 0,628 (adaptif); doğrulamada adaptif önde (0,621 / 0,610). Fark küçük.
- Piksel doğruluğu yöntem seçimine uygun değil: boş beyaz sayfa testte 0,966 alıyor.
- Kaynak: `outputs/esikleme_karsilastirma.csv`, `outputs/kaggle4_esikleme/`.

## 3. Eleman tespiti (YOLO26s, Aşama 4)

| Model | Doğrulama mAP50 / 50-95 | Test mAP50 / 50-95 | Test P / R | Çıkarım (T4) |
|---|---|---|---|---|
| 1024 piksel (Kaggle 2) | 0,804 / 0,585 | 0,727 / 0,528 | 0,795 / 0,716 | 24 ms |
| **1280 piksel (Kaggle 3, kullanılan)** | **0,825 / 0,609** | **0,760 / 0,562** | **0,828 / 0,734** | 35 ms |
| + Digitize-HCD (Kaggle 12) | 0,835 / 0,617 | 0,750 / 0,546 | | |
| + HCD + sentetik (Kaggle 13) | 0,848 / 0,621 | 0,750 / 0,549 | | |
| + akım kaynağı sınıfları (Kaggle 15) | 0,838 / 0,619 | 0,754 / 0,550 | 0,835 / 0,733 | 36 ms |

Kullanılan modelin test sonucu, sınıf bazında (mAP50'ye göre):

| Sınıf | Örnek | P | R | mAP50 | | Sınıf | Örnek | P | R | mAP50 |
|---|---|---|---|---|---|---|---|---|---|---|
| logic_gate | 616 | 0,99 | 0,85 | 0,97 | | voltage.ac | 55 | 0,62 | 0,86 | 0,78 |
| resistor | 1608 | 0,95 | 0,96 | 0,97 | | transistor.fet | 56 | 0,94 | 0,53 | 0,76 |
| capacitor.unpolarized | 718 | 0,90 | 0,97 | 0,96 | | capacitor.polarized | 94 | 0,74 | 0,69 | 0,73 |
| transistor.bjt | 496 | 0,93 | 0,96 | 0,96 | | inductor | 245 | 0,74 | 0,68 | 0,67 |
| lamp | 40 | 1,00 | 0,71 | 0,95 | | switch | 176 | 0,82 | 0,53 | 0,65 |
| diode | 528 | 0,88 | 0,93 | 0,95 | | diode.light_emitting | 80 | 0,85 | 0,61 | 0,64 |
| text | 8891 | 0,90 | 0,94 | 0,94 | | voltage.dc | 45 | 0,61 | 0,42 | 0,51 |
| junction | 9263 | 0,94 | 0,91 | 0,93 | | integrated_circuit | 114 | 0,45 | 0,83 | 0,46 |
| voltage.battery | 80 | 0,92 | 0,93 | 0,92 | | other_component | 321 | 0,51 | 0,26 | 0,25 |
| terminal | 1560 | 0,88 | 0,80 | 0,87 | | operational_amplifier | 104 | 0,84 | 0,15 | 0,17 |
| gnd | 574 | 0,91 | 0,88 | 0,86 | | | | | | |
| crossover | 2428 | 0,92 | 0,75 | 0,84 | | | | | | |

- Op-amp: testteki 104 op-amp'in 88'i tek çizerden (24) ve bu çizer op-amp'i dikdörtgen çiziyor; model entegre devre diyor.
- other_component: testteki 321 kutunun 184'ü "probe" sınıfı ve bu sınıf eğitimde hiç yok.
- Akım kaynağı (Kaggle 15, CGHD'de etiket yok; Digitize-HCD'den ayrılan 192 çizimde): current.dc P 0,98 / R 0,98, current.ac P 1,00 / R 0,99.
  Bu kümede bütün sınıflar 0,97–1,00 çıktı; çizimler birbirine çok benziyor, oran iyimser.
- Her ayar tek tohumla bir kez eğitildi; az örnekli sınıflardaki farklar rastlantı olabilir.
- Kaynak: `outputs/kaggle3_1280/egitim_ciktilari/test_sinif_metrikleri.csv`, `outputs/karsilastirma_1024_1280.csv`.

## 4. Yazı okuma (OCR, Aşama 5)

Test: 8.796 yazı, 2.117'si birimli/ön ekli değer.

| Sistem | Kutular | Tam eşleşme | CER | Değer doğru | Değer yanlış | Çevrilemeyen |
|---|---|---|---|---|---|---|
| EasyOCR | gerçek | 0,172 | 0,570 | 0,194 | | |
| PaddleOCR hazır, kuralsız | gerçek | | | 0,468 | | |
| PaddleOCR hazır + kurallar | gerçek | 0,593 | 0,195 | 0,596 | 0,127 | 0,278 |
| PaddleOCR hazır + kurallar | YOLO | 0,565 | 0,237 | 0,581 | 0,119 | 0,300 |
| İnce ayarlı | gerçek | 0,792 | 0,104 | 0,856 | 0,101 | 0,043 |
| **İnce ayarlı + bağlamlı CTC (kullanılan)** | gerçek | 0,789 | 0,103 | **0,874** | 0,105 | 0,021 |
| **İnce ayarlı + bağlamlı CTC (kullanılan)** | YOLO | 0,742 | 0,151 | **0,834** | 0,102 | 0,064 |

- Düzeltme kuralları yalnız eğitim çizerlerinin okumalarında yazıldı. İnce ayarın en iyi dönemi (2.) ve bağlamlı çözmenin payı (3)
  doğrulamada seçildi. Doğrulamada ince ayarlı model 0,930, testte 0,856 (gerçek kutu): görülmemiş el yazısının maliyeti.
- Bağlamlı CTC'nin katkısı küçük ve karışık: testte doğru +1,4–1,8 puan, yanlış +0,3–0,4 puan.
- Yazı–eleman bağlama (10 test görüntüsü, gerçek kutu/metin, gözle): açgözlü 124 bağlantıda 6 yanlış, Macar algoritması 125'te 2 yanlış.
- Kaynak: `outputs/ocr_sonuclari.csv`, `outputs/kaggle7_ocr_aday/asama5c/`, `outputs/kaggle6_ocr_egitim/`.

## 5. Eleman yönü (YOLO26s-cls, Aşama 7)

| | Doğrulama | Test (969 eleman) |
|---|---|---|
| Dört yönden doğru olan | %98,9 | %96,7 |

- Zayıf sınıflar (test): AC kaynak %76,1, FET %81,5.
- Yön modeli, uç rolü ölçülerek bulunan eleman oranını testte (YOLO) %26'dan %90'a çıkardı.
- Kaynak: `outputs/kaggle9_yon/yon/yon_sonuclari.csv` (yerelde).

## 6. Bağlantılar ve netlist (Aşama 6–7)

Ölçü: aynı düğüme bağlı **elektriksel eleman çiftleri**. Referans, CGHD'nin çizgi maskesi ve eleman poligonlarından üretildi
(circuit-digitization yöntemi; yazarların ölçümüne göre insanla uyumu F1 ≈ 0,97). Toplam F1 bütün çiftleri birlikte sayar, büyük
devreler ağır basar; görüntü ortalaması her devreyi eşit sayar (hiç çifti olmayan devrede tahmin de boşsa 1 sayılır).

**Son durum (Kaggle 10, 9. sürüm, uygulamadaki ayarlar):**

| Bölüm | Kutular | Toplam F1 | Görüntü ort. | Tam doğru devre | ngspice çözülen |
|---|---|---|---|---|---|
| Doğrulama (55) | gerçek (üst sınır) | 0,828 | 0,867 | 15 / 55 | 50 / 55 |
| Doğrulama (55) | YOLO | **0,726** | 0,785 | 9 / 55 | 52 / 55 |
| Test (39) | gerçek (üst sınır) | 0,836 | 0,878 | 18 / 39 | 36 / 39 |
| **Test (39)** | **YOLO** | **0,793** | 0,804 | 12 / 39 | 37 / 39 |

- Doğrulamadaki yanlış bağlantıların çoğu tek çizimden (d23_C276; birbirine çok yakın elemanlar). O çizim hariç doğrulama F1 0,826.
- ngspice "çözülen", topraktan kopuk düğüm olduğunda eklenen 1 TΩ kaçak dirençle (rshunt) birlikte sayılır; bu düğümler uyarıyla
  işaretlenir. Eski ölçümler rshunt'sız olduğu için bu sütun onlarla karşılaştırılamaz.

**Adım adım gelişim (test, YOLO kutusu, toplam F1):**

| Adım | Doğrulama | Test | Ne değişti |
|---|---|---|---|
| Hazır tel kodu, gri girdi (Kaggle 8) | 0,581 | | |
| + Aşama 3 ikilisi, defter çizgisi silme | 0,613 | 0,705 | Ayar doğrulamada seçildi |
| + kesişim köprüsü, iç içe kutu (Aşama 7) | 0,618 | 0,708 | |
| + uç ekseni tellerden | 0,627 | 0,756 | |
| + kalem rengiyle ayıklama | 0,668 | 0,756 | |
| + kopuk mürekkebi izleme, çizgili kâğıt temizliği | 0,688 | 0,775 | |
| + üç yanlış birleşme kuralı (son) | **0,725** | **0,794** | Testte %95 aralık −0,010..+0,045 |

- Test birkaç kez ölçüldü (her adımdan sonra), ama hiçbir ayar test sonucuna bakılarak seçilmedi. İki istisna raporda belirtilmeli:
  gerilim oku kuralının eşikleri yerelde başka örnek olmadığı için bir TEST görüntüsünün (C282) üç okuna bakılarak seçildi; Aşama 7'deki
  0 düğümü ve ngspice günlük sınıflandırma hataları test görüntülerini de içeren günlüklerden bulundu.
- Kaynak: `outputs/kaggle10_kural/asama7/netlist_ozet.csv` (son kural sürümü; 9. sürümle aynı sayılar), `outputs/kaggle10_*`.

## 7. Model seçimi (bağlantı F1'iyle, yalnız 55 doğrulama görüntüsü)

| Karşılaştırma | Bağlantı F1 | %95 aralık (fark) | Karar |
|---|---|---|---|
| k3 / k12 (+HCD) / k13 (+HCD+sentetik), Kaggle 14 | 0,687 / 0,719 / 0,690 | k12: −0,066..+0,092 | k3 kaldı |
| k3 / k15 (+akım kaynağı), Kaggle 16 | 0,726 / 0,770 | −0,057..+0,128 | k3 kaldı; k15 yalnız akım kaynağı için |

- k15'in üstünlüğü tek görüntüden (C276); o çizim hariç k3 0,826, k15 0,790. 22 görüntü kötüleşti, 15'i iyileşti.
- k15, 94 CGHD görüntüsünde hiç akım kaynağı kutusu eklemedi; iki model birlikte kullanıldığında CGHD sonucu değişmiyor.

## 8. Küçük kümelerde ölçülen kurallar (kesin sayılmamalı)

| Kural | Küme | Önce → sonra |
|---|---|---|
| Emetör bacağı ok başından | 41 ayar / 19 test transistörü (gözle etiket) | ayar 30 → 36, test 13 → 18 |
| DC kaynak kutbu (CGHD açı kuralı düzeltmesi) | 13 gerçek DC kaynak | doğru + ucu 1 → 12 |
| Pil kutbu (plaka boyu) | 14 doğrulama görüntüsü, kaydırılmış kutu | yön %92,6 → %95,0 |
| Akım kaynağı ok yönü | 5 sembol × 4 yön | 20 / 20 (ayar aynı sembollerde) |
| Fotoğraf dikleştirme (90° / 270°) | 14 görüntü × 2 | 28 / 28 |
| Ölçek düzeltme (yakın çekim benzetimi) | doğrulama kırpıntıları | F1 0,59 → 0,85 (oran 0,15) |
| Besleme oku toprak sayılmasın | 53 gnd kutusu | 10 değişti, 10'u da gerçekte toprak değil |

## 9. Başarısız denemeler (koda girmedi)

| Deneme | Sonuç |
|---|---|
| Okun yönünden NPN/PNP | Testte 10/19; "hepsi NPN" 15/19 |
| "Emetör yukarıdaysa PNP" | 9 kararın 6'sı doğru |
| Yazıdan sınıf düzeltme ("R2" yanındaki kondansatör → direnç) | 480 doğrulama görüntüsünde 7 düzeltme, 200+ bozma |
| İki ucu aynı düğüme düşen elemanda tel ucunu geri çekme | F1 0,655 → 0,624 |
| Temizlikten önce mürekkep izleme | Yanlış çift 65 → 215 |
| Görüntüyü dört yöne çevirip yön ortalaması | %92,3 (tek yön %95,0) |
| Yazı kutusu biçiminden yan duruş | Düz fotoğraflarda da dikey yazı çok |
| Eğim eşiği 2° + maskeyi yeniden hesaplama | 0,848 → 0,808 |
| Akım kaynağı okunu daireyi ikiye bölüp mürekkep sayarak bulmak | 5 sembolün 3'ünde belirsiz |
| Ek veri (HCD, sentetik) ile ana modeli değiştirmek | Testte mAP düştü, bağlantıda ayırt edilemedi |
| "Laplace varyansı > 100" bulanıklık kuralı | Net fotoğraflarda 56–3442 arası; ayırmıyor |
