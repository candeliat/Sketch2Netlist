"""Fotoğraf denetimi (katman 1): sonucu bozacak çekim kusurlarını bulup kullanıcıyı uyarır. Görüntüyü değiştirmez.

Neden: bulanık, karanlık ya da küçük fotoğrafta teller kopuk, elemanlar eksik çıkıyor; kullanıcı bunu bilmezse hatayı devrede arar.
"""
import cv2
import numpy as np

CHECK_SIDE = 1000         # Ölçüm bu uzun kenara küçültülerek yapılır. Neden: netlik ölçüsü çözünürlüğe bağlı; hepsi aynı ölçekte olsun.
EDGE_PERCENTILE = 99.5    # En keskin piksellere bakılır. Neden: çizgiler görüntünün küçük bir bölümü, ortalama kâğıdı ölçer.
# Laplace / gradyan oranı bunun altındaysa bulanık. Neden oran: yaygın "Laplace varyansı > 100" kuralı kalem koyuluğuna göre değişiyor
# (net doğrulama fotoğraflarında 56-3442). Oran net 14 fotoğrafta 0,16-0,38; yapay bulanıklaştırılmışta 0,04-0,11.
MIN_SHARPNESS = 0.13
MIN_PAPER_LEVEL = 75      # Kâğıdın gri düzeyi (ortanca). Doğrulamada en koyu kâğıt 97; %30 parlaklığa düşürülmüşlerde en çok 62.
MIN_LONG_SIDE = 800       # Uzun kenar (px). Neden: doğrulamada en küçük görüntü 987 px; 717 px'e küçültülen C302'de iki tel koptu.


def sharpness(gray):
    """En keskin kenarlarda ikinci türevin birinci türeve oranı; kenar ne kadar dikse o kadar büyük. Girdi: gri görüntü."""
    gradient = np.hypot(cv2.Sobel(gray, cv2.CV_64F, 1, 0), cv2.Sobel(gray, cv2.CV_64F, 0, 1))
    laplacian = np.abs(cv2.Laplacian(gray, cv2.CV_64F))
    return float(np.percentile(laplacian, EDGE_PERCENTILE) / max(np.percentile(gradient, EDGE_PERCENTILE), 1))


def photo_warnings(image_bgr, detections):
    """Kullanıcıya gösterilecek uyarılar (Türkçe metin listesi). Hiç eleman yoksa yalnız o söylenir."""
    if not any(d["sinif"] not in {"text", "junction", "crossover", "terminal"} for d in detections):
        return ["Fotoğrafta devre elemanı bulunamadı; çizimin tamamı kadrajda ve net mi?"]
    scale = min(1.0, CHECK_SIDE / max(image_bgr.shape[:2]))
    small = cv2.resize(image_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else image_bgr
    gray, warnings = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), []
    if max(image_bgr.shape[:2]) < MIN_LONG_SIDE:
        warnings.append(f"Fotoğraf küçük ({max(image_bgr.shape[:2])} piksel); teller kopuk çıkabilir, daha büyük çekin.")
    elif sharpness(gray) < MIN_SHARPNESS:  # Neden elif: küçük görüntüde netlik ölçüsü güvenilir değil.
        warnings.append("Fotoğraf bulanık görünüyor; teller ve yazılar eksik çıkabilir.")
    if np.median(gray) < MIN_PAPER_LEVEL:
        warnings.append("Fotoğraf karanlık; daha aydınlık yerde çekin.")
    return warnings
