"""Mobil uygulamanın konuştuğu FastAPI sunucusu (dizüstünde, aynı Wi-Fi ağında çalışır).

Neden sunucu: model ve tüm Python işleme dizüstünde kalır; telefon yalnızca fotoğraf gönderir.
Başlatma (proje kökünden):  python -m uvicorn server.api:app --host 0.0.0.0 --port 8000
Model yolu MODEL_PATH ortam değişkeniyle değiştirilebilir (varsayılan models/best.pt).
"""
import base64
import os
import sys
import time
from pathlib import Path

import cv2
from fastapi import FastAPI, File, HTTPException, UploadFile

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # Neden: src/ paketini bulabilmek için.
from src import detection  # noqa: E402

# Telefona geri gönderilen görselin uzun kenarı. Neden: telefon fotoğrafları ~4000 px; aynen göndermek
# Wi-Fi'da yavaş, ekranda da bu kadar çözünürlük gerekmiyor.
RESULT_MAX_SIDE = 1600
# Geri gönderilen JPEG kalitesi. Neden: 85 kutu yazılarını okunur bırakıp boyutu küçük tutuyor.
RESULT_JPEG_QUALITY = 85
# Kabul edilen en büyük yükleme (bayt). Neden: yanlışlıkla dev dosya gönderilip belleğin dolmasını önlemek.
MAX_UPLOAD_BYTES = 25 * 1024 * 1024

app = FastAPI(title="Devre Şeması Dijitalleştirme API")
MODEL_PATH = Path(os.environ.get("MODEL_PATH", detection.DEFAULT_MODEL_PATH))
_state = {"model": None}


def get_model():
    """Modeli ilk istekte bir kez yükler ve saklar. Model dosyası yoksa 503 döner (sahte sonuç yok)."""
    if _state["model"] is None:
        try:
            _state["model"] = detection.load_model(MODEL_PATH)
        except FileNotFoundError:
            raise HTTPException(503, f"Model henüz yok: {MODEL_PATH.name} Kaggle'dan indirilip models/ altına konmalı.")
    return _state["model"]


def encode_result_image(image_bgr):
    """Kutulu görseli küçültüp base64 JPEG metnine çevirir (JSON içinde göndermek için)."""
    scale = RESULT_MAX_SIDE / max(image_bgr.shape[:2])
    if scale < 1:
        image_bgr = cv2.resize(image_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", image_bgr, [cv2.IMWRITE_JPEG_QUALITY, RESULT_JPEG_QUALITY])
    return base64.b64encode(buf.tobytes()).decode("ascii")


@app.get("/saglik")
def health():
    """Telefon bağlantıyı test etsin diye: sunucu ayakta mı, model dosyası var mı."""
    return {"durum": "calisiyor", "model_var": MODEL_PATH.exists(), "model": MODEL_PATH.name}


@app.post("/tespit")
async def detect_endpoint(file: UploadFile = File(...)):
    """Fotoğrafı alır, elemanları tespit eder; tespitleri, sınıf sayılarını ve kutulu görseli döndürür."""
    model = get_model()
    data = await file.read()
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "Dosya çok büyük.")
    try:
        image = detection.read_upload_image(data)
    except Exception:
        raise HTTPException(400, "Görüntü okunamadı.")
    start = time.perf_counter()
    detections, plotted = detection.detect(model, image)
    return {"tespitler": detections, "sinif_sayilari": detection.count_by_class(detections),
            "toplam": len(detections), "sure_ms": round((time.perf_counter() - start) * 1000),
            "boyut": [image.shape[1], image.shape[0]], "gorsel_jpeg_base64": encode_result_image(plotted)}
