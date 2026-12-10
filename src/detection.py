"""Aşama 4 — Eğittiğimiz YOLO modeliyle devre elemanı tespiti (katman 2: bizim modelimiz).

Bu dosya hem FastAPI sunucusu (mobil uygulama) hem de Streamlit arayüzü tarafından kullanılır;
böylece tespit mantığı tek yerde durur.
"""
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

# Proje kökü: src/ klasörünün bir üstü. Neden: sunucu hangi klasörden başlatılırsa başlatılsın model bulunsun.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
# Kaggle'dan indirilecek en iyi ağırlıklar buraya konur.
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "best.pt"
# Eğitimdeki görüntü boyutu (kaggle_3_egitim_1280: imgsz=1280). Neden: tahminde de aynı ölçek kullanılmalı,
# yoksa küçük elemanlar (junction ~10 px) kaybolur.
PREDICT_IMG_SIZE = 1280
# Güven eşiği. Neden: Ultralytics'in varsayılanı 0.25; model sonuçlarını görmeden değiştirmiyoruz.
CONF_THRESHOLD = 0.25
# Bir görüntüde en fazla kutu sayısı. Neden: veri setinde tek şemada 300'ü aşan kutu (çoğu junction/text) var,
# varsayılan 300 sınırı bunları kesebilir.
MAX_DETECTIONS = 1000


def load_model(model_path=DEFAULT_MODEL_PATH):
    """Eğitilmiş YOLO modelini yükler.

    Girdi: .pt dosyasının yolu. Çıktı: ultralytics YOLO nesnesi.
    Neden: dosya yoksa sahte sonuç üretmek yerine açık hata veriyoruz (dürüstlük kuralı).
    """
    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"Model bulunamadı: {model_path}")
    from ultralytics import YOLO  # Neden içeride: model yoksa ağır kütüphaneyi hiç yüklemeyelim.
    return YOLO(str(model_path))


def read_upload_image(data):
    """Telefondan gelen dosya baytlarını OpenCV (BGR) görüntüsüne çevirir.

    Girdi: bytes. Çıktı: np.ndarray (H, W, 3) BGR.
    Neden PIL + exif_transpose: telefon fotoğrafları çoğu zaman yan kaydedilip EXIF ile döndürülür;
    veri hazırlamada (Aşama 2) gördüğümüz gibi bunu uygulamazsak şema yan durur.
    """
    from io import BytesIO
    image = ImageOps.exif_transpose(Image.open(BytesIO(data))).convert("RGB")
    return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)


def detect(model, image_bgr):
    """Görüntüdeki devre elemanlarını bulur.

    Girdi: YOLO modeli, BGR görüntü. Çıktı: (tespit listesi, kutuları çizilmiş BGR görüntü).
    Her tespit: {"sinif": ad, "guven": 0-1, "kutu": [x1, y1, x2, y2]} (piksel, orijinal görüntüde).
    """
    result = model.predict(image_bgr, imgsz=PREDICT_IMG_SIZE, conf=CONF_THRESHOLD,
                           max_det=MAX_DETECTIONS, verbose=False)[0]
    detections = []
    for xyxy, conf, cls in zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist(),
                               result.boxes.cls.tolist()):
        detections.append({"sinif": result.names[int(cls)], "guven": round(conf, 3),
                           "kutu": [round(v, 1) for v in xyxy]})
    return detections, result.plot()


def count_by_class(detections):
    """Tespitleri sınıfa göre sayar (çoktan aza). Girdi: detect() listesi. Çıktı: {sınıf: adet}."""
    counts = {}
    for det in detections:
        counts[det["sinif"]] = counts.get(det["sinif"], 0) + 1
    return dict(sorted(counts.items(), key=lambda kv: -kv[1]))
