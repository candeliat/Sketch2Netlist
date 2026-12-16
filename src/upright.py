"""Fotoğrafı dikleştirme (katman 1): yan duran ya da hafif dönük çekilmiş çizimi düz hâle getirir.

Neden: tespit modeli ve tel çıkarma düz duran çizimlerle eğitildi/ayarlandı; birkaç derecelik dönüklük bile telleri kopartıyor, 90 derece
yan fotoğraf kullanılamıyor. Yan duruş yazı kutularının biçiminden (yazı enine uzun olmalı), küçük eğim tellerin ortanca açısından bulunur.
"""
import math

import cv2
import numpy as np

from src import detection, ocr

# Yan çevrilmiş hâlin puanı düz hâli en az bu kat geçerse fotoğraf yan sayılır. Neden 1,1: 14 doğrulama görüntüsünde düz hâlin puanı
# yan hâlden hep yüksekti; pay, düz çekilmiş fotoğrafı boş yere çevirmemek için.
TURN_MARGIN = 1.1
# İki yan hâlden birinin puanı öbürünü bu kat geçerse yön doğrudan modelden alınır, yoksa OCR'a sorulur. Neden 1,3: 14 doğrulama
# görüntüsünde bu farkın üstündeki beş görüntünün beşinde model doğruydu; OCR bunlardan ikisinde yanılıyordu.
CLEAR_DIRECTION = 1.3
DIRECTION_SAMPLES = 8     # Baş aşağı mı diye okunan en çok yazı. Neden sınır: OCR işlemcide yavaş.
# Bundan küçük eğim (derece) düzeltilmez. 14 doğrulama görüntüsünde bağlantı F1: düzeltmesiz 0,848; eşik 2: 0,857; 4: 0,860; 10: 0,858.
# Eşik 2'de kusursuz çıkan bir devre (C302, 2,7 derece) boş yere döndürülüp bozuluyordu.
MIN_TILT_DEG = 4.0


def rotate(image_bgr, degrees):
    """Görüntüyü saat yönünün tersine döndürür; tuval büyür, boş kalan köşeler kâğıt rengiyle dolar. 90'ın katları kayıpsızdır."""
    turns = {90: cv2.ROTATE_90_COUNTERCLOCKWISE, 270: cv2.ROTATE_90_CLOCKWISE}
    if degrees in turns:
        return cv2.rotate(image_bgr, turns[degrees])
    h, w = image_bgr.shape[:2]
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), degrees, 1.0)
    cos, sin = abs(matrix[0, 0]), abs(matrix[0, 1])
    size = int(math.ceil(h * sin + w * cos)), int(math.ceil(h * cos + w * sin))
    matrix[:, 2] += (size[0] - w) / 2, (size[1] - h) / 2
    paper = [int(v) for v in np.median(image_bgr.reshape(-1, 3), axis=0)]
    return cv2.warpAffine(image_bgr, matrix, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=paper)


def rotate_mask(mask, degrees):
    """Tel maskesini (mürekkep 0, kâğıt 255) görüntüyle aynı biçimde döndürür; boş köşeler kâğıt olur.

    Neden maske yeniden hesaplanmıyor: döndürülmüş fotoğrafta köşe dolgusunun kenarı tel sanılıyordu (F1 0,811'e karşı 0,860).
    """
    return np.where(rotate(cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR), degrees)[:, :, 0] < 128, 0, 255).astype(np.uint8)


def confidence_score(detections):
    """Tespitlerin ne kadar "tanıdık" olduğu: güvenlerin kareleri toplamı. Neden kare: yan görüntüde çok sayıda düşük güvenli kutu çıkıyor."""
    return sum(d["guven"] ** 2 for d in detections)


def is_upside_down(reader, image_bgr, detections):
    """Yazılar ters çevrilince daha iyi okunuyorsa True. Neden OCR: tespit modeli düz ile baş aşağıyı ayıramıyor (semboller simetrik)."""
    boxes = sorted((d["kutu"] for d in detections if d["sinif"] == "text"), key=lambda b: (b[0] - b[2]) * (b[3] - b[1]))[:DIRECTION_SAMPLES]
    if not boxes:
        return False
    crops = [ocr.crop_text(image_bgr, box) for box in boxes]
    scores = []
    for views in (crops, [cv2.rotate(crop, cv2.ROTATE_180) for crop in crops]):
        readings = ocr.read_paddle(reader, views)
        meaningful = sum(bool(ocr.parse_value(text) or ocr.parse_reference(text)) for text, _ in readings)
        scores.append((meaningful, sum(confidence for _, confidence in readings)))
    return scores[1] > scores[0]


def quarter_turn(detector, reader, image_bgr, detections):
    """Yan duran fotoğrafı dik duruma getirecek dönüş: 0, 90 ya da 270 derece (saat yönünün tersi).

    Önce tespit modelinin güveniyle "yan mı" sorusu, yansa OCR ile hangi yöne yattığı bulunur. Baş aşağı (180) düz fotoğraf denetlenmez.
    """
    turned = rotate(image_bgr, 90)
    found = detection.detect_raw(detector, turned)[0]
    other = detection.detect_raw(detector, rotate(image_bgr, 270))[0]
    if max(confidence_score(found), confidence_score(other)) <= TURN_MARGIN * confidence_score(detections):
        return 0
    first, second = confidence_score(found), confidence_score(other)
    if max(first, second) > CLEAR_DIRECTION * min(first, second):
        return 90 if first > second else 270
    if first >= second:
        return 270 if is_upside_down(reader, turned, found) else 90
    return 90 if is_upside_down(reader, rotate(image_bgr, 270), other) else 270


def wire_tilt(wires):
    """Tellerin yataya/dikeye göre boyla ağırlıklı ortanca açısı (derece, -45..45; pozitif: görüntüde saat yönünde eğik). Tel yoksa 0."""
    pairs = sorted(((math.degrees(math.atan2(y2 - y1, x2 - x1)) + 45) % 90 - 45, math.hypot(x2 - x1, y2 - y1)) for (x1, y1), (x2, y2) in wires)
    if not pairs:
        return 0.0
    total = np.cumsum([length for _, length in pairs])
    return pairs[int(np.searchsorted(total, total[-1] / 2))][0]
