"""Aşama 7 — Eleman yönü (katman 2: bizim eğittiğimiz sınıflandırıcı) ve uç rolleri (katman 1: bizim kurallarımız).

CGHD yön kuralı (14.12.2026, doğrulama kırpıntılarıyla gözle çözüldü; outputs/asama7_yon/):
- Temel duruşta (rotation = 0) elemanın "birinci" ucu solda, "ikinci" ucu sağdadır: diyotta anot solda (ok sağa bakar),
  bataryada + solda, transistörde baz solda (emetör oku sağ altta).
- İstisna: yuvarlak gerilim kaynaklarında (voltage.dc, voltage.ac) temel duruş dikeydir, + üsttedir (17.12.2026'da çizimlerle görüldü).
- rotation, bu duruşun görüntüde SAAT YÖNÜNÜN TERSİNE kaç derece döndüğüdür: 90'da birinci uç altta, 270'te üstte.
- "mirror" kutuplu elemanlarda yalnız "vertical"; sembolü kendi ekseninde çevirir, iki ucun yerini değiştirmez.
  Transistörde mirror etiketi hiç yok → yön bazın yanını verir, emetör/kollektör ayrımını vermez.
Model 4 sınıflı (0/90/180/270): çizimlerin büyük çoğunluğu eksenlere paralel.
"""
import math

import cv2
import numpy as np

# Yönü önemli olan sınıflar (bizim 22 sınıflık adlarımız). Direnç, kondansatör, bobin gibi kutupsuzlar yönsüz.
ORIENTED_CLASSES = ("diode", "diode.light_emitting", "capacitor.polarized", "voltage.dc", "voltage.battery", "voltage.ac",
                    "transistor.bjt", "transistor.fet", "operational_amplifier")
ANGLES = (0, 90, 180, 270)
# Temel duruşu dikey olan sınıflar ve model açısına eklenen düzeltme: + üstte (model 0°) bizim kuralımızda 270°. Neden: CGHD bu sembolleri
# dikey tanımlıyor; düzeltme yokken DC kaynakların + ucu çoğunlukla ters çıkıyordu.
UPRIGHT_CLASSES, UPRIGHT_OFFSET = ("voltage.dc", "voltage.ac"), 270
# Çapraz çizimler (ör. 45°) iki sınıfın arasında kalır; sınırdan bu kadar dereceden yakın etiketler eğitime alınmaz.
# Neden 15: doğrulamada gözle bakılan eğik diyotlar 30-60° aralığındaydı; sınırın ±15°'si belirsiz sayıldı.
BOUNDARY_MARGIN_DEG = 15
# Kırpıntıya her yandan kutu boyunun bu oranı kadar pay eklenir. Neden: uçlara giden tel başlangıcı yönü belli eder.
CROP_PAD_RATIO = 0.15
# Kırpıntı kenarı (piksel). Neden 160: kutu kısa kenarının medyanı 1280 ölçekte ~40-60 px; 160 ince çizgiyi korur, hızlıdır.
CROP_SIZE = 160


def angle_bin(rotation, margin=BOUNDARY_MARGIN_DEG):
    """CGHD rotation değerini (derece, saat yönünün tersi) 0/90/180/270'e yuvarlar; çapraza yakınsa None."""
    angle = float(rotation) % 360
    nearest = round(angle / 90) * 90 % 360
    distance = min(abs(angle - nearest), 360 - abs(angle - nearest))
    return nearest if distance <= 45 - margin else None


def square_crop(image_bgr, box, pad=CROP_PAD_RATIO, size=CROP_SIZE):
    """Kutuyu paylı kırpar, kısa kenarı kenar pikselleriyle doldurarak kareye tamamlar ve boyutlandırır.

    Neden kare tamamlama: sınıflandırıcı kareye esnetir ya da ortadan kırpar; ikisi de uçları bozar/keser.
    """
    h, w = image_bgr.shape[:2]
    x1, y1, x2, y2 = box
    px, py = (x2 - x1) * pad, (y2 - y1) * pad
    x1, y1 = int(max(0, x1 - px)), int(max(0, y1 - py))
    x2, y2 = int(min(w, x2 + px)), int(min(h, y2 + py))
    crop = image_bgr[y1:max(y2, y1 + 1), x1:max(x2, x1 + 1)]
    ch, cw = crop.shape[:2]
    side = max(ch, cw)
    top, left = (side - ch) // 2, (side - cw) // 2
    crop = cv2.copyMakeBorder(crop, top, side - ch - top, left, side - cw - left, cv2.BORDER_REPLICATE)
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)


def rotate_sample(crop, angle, quarter_turns):
    """Kırpıntıyı saat yönünün tersine 90°×k döndürür, etiketi de aynı kadar kaydırır (eğitim verisini 4 katına çıkarmak için).

    np.rot90 görüntüde saat yönünün tersine döndürür; CGHD açısı da bu yönde ölçülür.
    """
    return np.ascontiguousarray(np.rot90(crop, quarter_turns)), (angle + 90 * quarter_turns) % 360


def first_direction(angle):
    """Birinci ucun (anot, +, baz) elemanın merkezinden bakışla görüntüdeki yön birim vektörü (x sağa, y aşağı).

    Temel duruşta birinci uç solda (-1, 0); görüntüde saat yönünün tersine θ döndürülünce (y aşağı olduğu için) yön
    (-cos θ, sin θ) olur. Denetim: 90° → (0, 1) = altta (batarya + altta, diyot anodu altta; gözle doğrulandı).
    """
    theta = math.radians(angle)
    return -math.cos(theta), math.sin(theta)


def load_model(path):
    """Eğitilmiş yön sınıflandırıcısını yükler (Ultralytics sınıflandırma modeli)."""
    from ultralytics import YOLO
    return YOLO(str(path))


def our_angle(class_name, model_angle):
    """Modelin (CGHD kuralındaki) açısını birinci ucun solda başladığı ortak kurala çevirir."""
    return (model_angle + UPRIGHT_OFFSET) % 360 if class_name in UPRIGHT_CLASSES else model_angle


def predict_angles(model, image_bgr, detections, axes=None):
    """Yönü önemli elemanların açısını tahmin eder. Çıktı: {tespit sırası: (açı, güven)}.

    axes: {tespit sırası: "yatay"/"dikey"}, tellerin geldiği eksen; verilirse yalnız o eksendeki iki açıdan olası olan seçilir.
    Neden: uçların ekseni tellerden kesin biliniyor. Kayık kutularla denemede (14 doğrulama görüntüsü) doğruluk %92,6 → %95,0.
    """
    indices = [i for i, d in enumerate(detections) if d["sinif"] in ORIENTED_CLASSES]
    if not indices:
        return {}
    crops = [square_crop(image_bgr, detections[i]["kutu"]) for i in indices]
    results = model.predict(crops, imgsz=CROP_SIZE, verbose=False)
    out = {}
    for i, result in zip(indices, results):
        scores = {our_angle(detections[i]["sinif"], int(result.names[k])): float(p) for k, p in enumerate(result.probs.data)}
        axis = (axes or {}).get(i)
        allowed = [a for a in ANGLES if axis is None or (a % 180 == 0) == (axis == "yatay")]
        best = max(allowed, key=scores.get)
        out[i] = (best, round(scores[best], 3))
    return out
