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
# Yüklenen fotoğrafın en büyük uzun kenarı; aşan küçültülür. Neden 4096: 12 MP telefon fotoğrafı (4032) aynen kalır, 48 MP olan
# (8064) bellek ve süreyi 4 katına çıkarırdı; model zaten 1280'de çalışıyor.
MAX_PHOTO_SIDE = 4096
# Eğitimdeki görüntü boyutu (kaggle_3_egitim_1280: imgsz=1280). Neden: tahminde de aynı ölçek kullanılmalı,
# yoksa küçük elemanlar (junction ~10 px) kaybolur.
PREDICT_IMG_SIZE = 1280
# Güven eşiği. Neden: Ultralytics'in varsayılanı 0.25; model sonuçlarını görmeden değiştirmiyoruz.
CONF_THRESHOLD = 0.25
# Bir görüntüde en fazla kutu sayısı. Neden: veri setinde tek şemada 300'ü aşan kutu (çoğu junction/text) var,
# varsayılan 300 sınırı bunları kesebilir.
MAX_DETECTIONS = 1000
# Ölçek düzeltme: eleman boyunun (ortanca) görüntünün uzun kenarına hedef oranı. Neden 0,06: doğrulama fotoğraflarından kırpılan
# yakın çekimlerde F1 hep bu oranın çevresinde en yüksek (oran 0,15'te 0,64 → 0,88); eğitim verisinin ortancası da 0,05.
TARGET_ELEMENT_RATIO = 0.06
# Ölçek en az bu kat değişecekse tespit yinelenir. Neden 1,4: normal fotoğraflar (doğrulamada oran en çok 0,08) etkilenmesin.
MIN_RESCALE_STEP = 1.4
MAX_PAD_SCALE = 5.0      # En çok bu kat alan. Neden: daha fazlasında çizgiler model girdisinde birkaç piksele iniyor.
MAX_RESCALE_PASSES = 2   # Kenarlı yineleme sayısı; her geçiş işlemcide ~1 sn.
# Boy ölçümüne katılmayan sınıflar. Neden: yazı boyu değişken, birleşim noktası ve uç elemanlardan çok küçük.
NOT_SIZED = {"text", "junction", "crossover", "terminal"}

# Akım kaynağı modeli (Kaggle 15). Neden ayrı model: akım kaynağı sınıflarıyla eğitilen model bağlantı F1'inde ana modelden
# açıkça iyi değil (Kaggle 16: fark sıfırı kapsıyor, 22 görüntü kötüleşti / 15 iyileşti), ama ana model akım kaynağını hiç
# tanımıyor. Bu yüzden bütün elemanları ana model bulur, bu modelden yalnız akım kaynağı kutuları alınır.
CURRENT_MODEL_PATH = PROJECT_ROOT / "models" / "akim.pt"
CURRENT_CLASSES = {"current.dc", "current.ac"}
# Akım kaynağı kutusuyla en az bu kadar örtüşen (IoU) ana model kutusu aynı sembol sayılır ve çıkarılır.
# Neden 0,5: ana model akım kaynağını çoğu zaman gerilim kaynağı sanıp aynı yere kutu koyuyor; 0,5 tespitte eşleşme için
# yaygın eşik, yan yana duran ayrı elemanların kutuları bu kadar örtüşmüyor.
SAME_SYMBOL_IOU = 0.5
CURRENT_BOX_COLOR = (0, 140, 255)  # BGR turuncu: kutulu görselde eklenen akım kaynağı kutuları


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

    Girdi: bytes (JPEG, PNG, HEIC...). Çıktı: np.ndarray (H, W, 3) BGR, uzun kenarı en çok MAX_PHOTO_SIDE.
    Neden PIL + exif_transpose: telefon fotoğrafları çoğu zaman yan kaydedilip EXIF ile döndürülür;
    veri hazırlamada (Aşama 2) gördüğümüz gibi bunu uygulamazsak şema yan durur.
    """
    from io import BytesIO

    from pi_heif import register_heif_opener  # Neden içeride: yalnız yüklemede gerekli; Kaggle ölçümünde bu paket yok.
    register_heif_opener()  # Neden: iPhone fotoğrafları varsayılan olarak HEIC; PIL bu eklenti olmadan açamıyor.
    image = ImageOps.exif_transpose(Image.open(BytesIO(data))).convert("RGB")
    image.thumbnail((MAX_PHOTO_SIDE, MAX_PHOTO_SIDE), Image.LANCZOS)  # yalnız küçültür, oranı korur
    return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)


def load_detector(model_path=DEFAULT_MODEL_PATH, current_path=CURRENT_MODEL_PATH):
    """Ana model + (varsa) akım kaynağı modeli. Çıktı: {"ana": YOLO, "akim": YOLO ya da None}.

    Neden sözlük: detect / detect_raw her iki biçimi de (tek YOLO ya da bu sözlük) kabul eder; çağıran kod değişmez.
    Akım kaynağı modeli yoksa yalnız ana model çalışır (akım kaynakları bulunmaz).
    """
    current_path = Path(current_path)
    return {"ana": load_model(model_path), "akim": load_model(current_path) if current_path.exists() else None}


def box_iou(a, b):
    """İki [x1, y1, x2, y2] kutunun kesişim / birleşim oranı (0-1)."""
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h
    return w * h / union if union > 0 else 0.0


def merge_current(detections, extra):
    """Ana tespitlere akım kaynağı kutularını ekler; aynı sembole konmuş ana model kutularını (yazılar hariç) çıkarır."""
    kept = [d for d in detections
            if d["sinif"] == "text" or all(box_iou(d["kutu"], c["kutu"]) < SAME_SYMBOL_IOU for c in extra)]
    return kept + extra


def detect_combined(models, image_bgr):
    """İki modelin tek geçişi: ana model her şeyi, akım kaynağı modeli yalnız current.* kutularını verir."""
    detections, plotted = detect_raw(models["ana"], image_bgr)
    if models.get("akim") is None:
        return detections, plotted
    extra = [d for d in detect_raw(models["akim"], image_bgr)[0] if d["sinif"] in CURRENT_CLASSES]
    for d in extra:  # kutulu görsel ana modelin çizimi; eklenen kutular ayrı renkte üstüne çizilir
        x1, y1, x2, y2 = map(int, d["kutu"])
        cv2.rectangle(plotted, (x1, y1), (x2, y2), CURRENT_BOX_COLOR, max(2, max(image_bgr.shape[:2]) // 500))
    return merge_current(detections, extra), plotted


def detect_raw(model, image_bgr):
    """Modelin tek geçişi, ölçek düzeltmesi olmadan. Girdi ve çıktı detect() ile aynı.

    model tek YOLO ya da load_detector sözlüğü olabilir (sözlükse iki model birleştirilir).
    """
    if isinstance(model, dict):
        return detect_combined(model, image_bgr)
    result = model.predict(image_bgr, imgsz=PREDICT_IMG_SIZE, conf=CONF_THRESHOLD,
                           max_det=MAX_DETECTIONS, verbose=False)[0]
    detections = []
    for xyxy, conf, cls in zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist(),
                               result.boxes.cls.tolist()):
        detections.append({"sinif": result.names[int(cls)], "guven": round(conf, 3),
                           "kutu": [round(v, 1) for v in xyxy]})
    return detections, result.plot()


def element_ratio(detections, long_side):
    """Elemanların ortanca uzun kenarının, verilen görüntü uzun kenarına oranı; eleman yoksa None."""
    sides = [max(d["kutu"][2] - d["kutu"][0], d["kutu"][3] - d["kutu"][1]) for d in detections if d["sinif"] not in NOT_SIZED]
    return float(np.median(sides)) / long_side if sides else None


def detect_padded(model, image_bgr, scale):
    """Görüntünün çevresine kâğıt renginde kenar ekleyip (alan scale katına çıkar) tespit yapar; kutular özgün koordinattadır."""
    h, w = image_bgr.shape[:2]
    top, left = int(h * (scale - 1) / 2), int(w * (scale - 1) / 2)
    paper = [int(v) for v in np.median(image_bgr.reshape(-1, 3), axis=0)]
    padded = cv2.copyMakeBorder(image_bgr, top, top, left, left, cv2.BORDER_CONSTANT, value=paper)
    detections, plotted = detect_raw(model, padded)
    inside = []
    for det in detections:
        x1, y1, x2, y2 = det["kutu"]
        box = [max(x1 - left, 0), max(y1 - top, 0), min(x2 - left, w), min(y2 - top, h)]
        if box[2] > box[0] and box[3] > box[1]:
            inside.append({**det, "kutu": [round(v, 1) for v in box]})
    return inside, plotted[top:top + h, left:left + w].copy()


def detect(model, image_bgr):
    """Görüntüdeki devre elemanlarını bulur; elemanlar fazla büyükse (yakın çekim, kırpılmış çizim) ölçeği düzeltip yineler.

    Girdi: YOLO modeli, BGR görüntü. Çıktı: (tespit listesi, kutuları çizilmiş BGR görüntü).
    Her tespit: {"sinif": ad, "guven": 0-1, "kutu": [x1, y1, x2, y2]} (piksel, orijinal görüntüde).
    Neden birden çok geçiş: ilk geçişte büyük elemanlar eksik ya da yanlış boyda bulunabiliyor; kenarlı sonuçtan yeniden ölçülür.
    """
    detections, plotted = detect_raw(model, image_bgr)
    long_side, scale = max(image_bgr.shape[:2]), 1.0
    for _ in range(MAX_RESCALE_PASSES):
        ratio = element_ratio(detections, long_side)
        wanted = min(ratio / TARGET_ELEMENT_RATIO, MAX_PAD_SCALE) if ratio else 1.0
        if wanted < scale * MIN_RESCALE_STEP:
            break
        scale = wanted
        detections, plotted = detect_padded(model, image_bgr, scale)
    return detections, plotted


def count_by_class(detections):
    """Tespitleri sınıfa göre sayar (çoktan aza). Girdi: detect() listesi. Çıktı: {sınıf: adet}."""
    counts = {}
    for det in detections:
        counts[det["sinif"]] = counts.get(det["sinif"], 0) + 1
    return dict(sorted(counts.items(), key=lambda kv: -kv[1]))
