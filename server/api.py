"""Mobil uygulamanın konuştuğu FastAPI sunucusu (dizüstünde, aynı Wi-Fi ağında çalışır).

Neden sunucu: model ve tüm Python işleme dizüstünde kalır; telefon yalnızca fotoğraf gönderir.
Başlatma (proje kökünden):  python -m uvicorn server.api:app --host 0.0.0.0 --port 8000
Model yolu MODEL_PATH ortam değişkeniyle değiştirilebilir (varsayılan models/best.pt).
"""
import base64
import os
import sys
import time
import uuid
from collections import OrderedDict
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # Neden: src/ paketini bulabilmek için.
from src import corrections, detection, falstad, netlist, ocr, orientation, roles, schematic, supply, wires  # noqa: E402

# Telefona geri gönderilen görselin uzun kenarı. Neden: telefon fotoğrafları ~4000 px; aynen göndermek
# Wi-Fi'da yavaş, ekranda da bu kadar çözünürlük gerekmiyor.
RESULT_MAX_SIDE = 1600
# Geri gönderilen JPEG kalitesi. Neden: 85 kutu yazılarını okunur bırakıp boyutu küçük tutuyor.
RESULT_JPEG_QUALITY = 85
# Kabul edilen en büyük yükleme (bayt). Neden: yanlışlıkla dev dosya gönderilip belleğin dolmasını önlemek; 48-50 MP telefon
# JPEG'leri 25 MB'ı aşabildiği için 50.
MAX_UPLOAD_BYTES = 50 * 1024 * 1024

# Değerler görselindeki çizim rengi (BGR) ve görselin uzun kenarına göre çizgi kalınlığı. Neden oran: fotoğraf boyutu değişken.
MATCH_COLOR = (200, 60, 0)
LINE_RATIO = 1 / 500

# Bağlantılar görselinde eleman numaralarının rengi (BGR). Neden kırmızı: düğüm renkleri doygun, kırmızı numara metni
# Değerler sekmesiyle aynı ve kâğıt üstünde seçiliyor.
NUMBER_COLOR = (0, 0, 255)

# Tarayıcıdan (uygulamanın web sürümü) istek kabul edilen adresler: bu bilgisayar ve ev/okul ağları.
# Neden: tarayıcı başka porttaki sunucuya CORS izni olmadan istek göndermez; telefon uygulaması bundan etkilenmez.
WEB_ORIGIN_REGEX = r"http://(localhost|127\.0\.0\.1|192\.168\.\d+\.\d+|10\.\d+\.\d+\.\d+)(:\d+)?"

# Yön modeli (Aşama 7, Kaggle 9 çıktısı). Yoksa roller temel duruşla varsayılır ve yanıtta uyarı döner.
ORIENTATION_PATH = Path(os.environ.get("ORIENTATION_PATH", Path(__file__).resolve().parent.parent / "models" / "yon.pt"))
# Açılış ısınmasında kullanılan boş görüntünün kenarı (px). Neden: YOLO girdi boyutu 1280'in altında, hızlı.
WARM_UP_SIDE = 640
# ngspice denetiminin zaman sınırı (saniye). Neden: çalışma noktası küçük devrede anında biter; takılırsa istek beklemesin.
NGSPICE_TIMEOUT = 20
# Elle düzeltme için bellekte tutulan son analiz sayısı. Neden 3: 12 MP fotoğrafın analizi ~50 MB; tek kullanıcılı demoya yeter.
MAX_ANALYSES = 3
MAX_CORRECTIONS = 500     # Bir istekteki en çok düzeltme; hatalı istemci sunucuyu kilitlemesin diye üst sınır.
# Düzeltme ekranında gösterilmeyen sınıflar. Neden: birleşim ve kesişimler eleman değil; bağlantı eleman uçlarından düzeltilir.
HIDDEN_IN_EDITOR = {"text", "junction", "crossover"}


@asynccontextmanager
async def warm_up(_app):
    """Açılışta bütün modelleri yükler. Neden: ilk istekte yükleme 1-2 dk sürüp uygulamada zaman aşımına yol açıyordu.

    Sıra önemli: YOLO (PyTorch) paddle'dan önce yüklenmeli (bkz. get_ocr). Tespit modeli yoksa sunucu yine açılır, istekler 503 döner.
    """
    start = time.perf_counter()
    print("Modeller yükleniyor (1-2 dakika sürebilir)...", flush=True)
    try:
        # Boş görüntüyle bir tahmin: PyTorch'un ilk çalıştırma gecikmesi de açılışta kalsın.
        detection.detect(get_model(), np.full((WARM_UP_SIDE, WARM_UP_SIDE, 3), 255, np.uint8))
        get_orientation()
        get_ocr()
        print(f"Modeller hazır ({time.perf_counter() - start:.0f} sn).", flush=True)
    except HTTPException as error:
        print(f"UYARI: {error.detail}", flush=True)
    yield


app = FastAPI(title="Devre Şeması Dijitalleştirme API", lifespan=warm_up)
app.add_middleware(CORSMiddleware, allow_origin_regex=WEB_ORIGIN_REGEX, allow_methods=["GET", "POST"], allow_headers=["*"])
MODEL_PATH = Path(os.environ.get("MODEL_PATH", detection.DEFAULT_MODEL_PATH))
_state = {"model": None, "ocr": None, "yon": None}
_analyses = OrderedDict()  # kimlik → analiz; en eskisi atılır


def get_model():
    """Modeli ilk istekte bir kez yükler ve saklar. Model dosyası yoksa 503 döner (sahte sonuç yok)."""
    if _state["model"] is None:
        try:
            _state["model"] = detection.load_model(MODEL_PATH)
        except FileNotFoundError:
            raise HTTPException(503, f"Model henüz yok: {MODEL_PATH.name} Kaggle'dan indirilip models/ altına konmalı.")
    return _state["model"]


def get_ocr():
    """OCR modelini ilk istekte bir kez yükler. YOLO'dan SONRA çağrılmalı: Windows'ta paddle, PyTorch'tan önce yüklenirse DLL hatası verir."""
    if _state["ocr"] is None:
        _state["ocr"] = ocr.load_paddle()
    return _state["ocr"]


def get_orientation():
    """Yön modelini ilk istekte yükler; dosya yoksa None (roller varsayılana düşer, uyarıyla)."""
    if _state["yon"] is None and ORIENTATION_PATH.exists():
        _state["yon"] = orientation.load_model(ORIENTATION_PATH)
    return _state["yon"]


def check_spice(spice_text):
    """ngspice kuruluysa çalışma noktası analizini koşar. Çıktı: {"durum": "basarili"/hata/"kurulu_degil", "gunluk"}."""
    import shutil
    import subprocess
    import tempfile
    if shutil.which("ngspice") is None:
        return {"durum": "kurulu_degil", "gunluk": ""}
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "devre.cir"
        path.write_text(spice_text, encoding="utf-8")
        try:
            done = subprocess.run(["ngspice", "-b", str(path)], capture_output=True, text=True, timeout=NGSPICE_TIMEOUT)
        except subprocess.TimeoutExpired:
            return {"durum": "zaman_asimi", "gunluk": ""}
    log = done.stdout + done.stderr
    result = netlist.classify_log(log, done.returncode)
    return {"durum": "basarili" if result == "basarili" else "hatali", "hata_turu": result, "gunluk": log[-3000:]}


async def read_image(file):
    """Yüklenen dosyayı BGR görüntüye çevirir; çok büyükse 413, okunamıyorsa 400 döner."""
    data = await file.read()
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, f"Dosya çok büyük (en çok {MAX_UPLOAD_BYTES // 1024 ** 2} MB).")
    try:
        return detection.read_upload_image(data)
    except Exception:
        raise HTTPException(400, "Görüntü okunamadı.")


def draw_values(image_bgr, rows):
    """Elemanları numaralarıyla, bağlanan yazılara giden çizgilerle çizer. Neden numara: OpenCV yazı tipinde Ω ve µ yok."""
    canvas, side = image_bgr.copy(), max(image_bgr.shape[:2])
    thick = max(2, round(side * LINE_RATIO))
    for row in rows:
        x1, y1, x2, y2 = map(int, row["kutu"])
        cv2.rectangle(canvas, (x1, y1), (x2, y2), MATCH_COLOR, thick)
        for text in row["yazilar"]:
            a1, b1, a2, b2 = map(int, text["kutu"])
            cv2.rectangle(canvas, (a1, b1), (a2, b2), MATCH_COLOR, max(1, thick // 2))
            cv2.line(canvas, ((x1 + x2) // 2, (y1 + y2) // 2), ((a1 + a2) // 2, (b1 + b2) // 2), MATCH_COLOR, max(1, thick // 2))
        cv2.putText(canvas, str(row["no"]), (x1, y1 - thick), cv2.FONT_HERSHEY_SIMPLEX, thick / 2.5, (0, 0, 255), thick)
    return canvas


def draw_numbers(image_bgr, elements):
    """Elemanların numarasını kutularının sol üstüne yazar (listedeki numaralarla görseli eşleştirmek için)."""
    side = max(image_bgr.shape[:2])
    thick = max(2, round(side * LINE_RATIO))
    for element in elements:
        x1, y1 = int(element["kutu"][0]), int(element["kutu"][1])
        cv2.putText(image_bgr, str(element["no"]), (x1, max(0, y1 - thick)), cv2.FONT_HERSHEY_SIMPLEX, thick / 2.5,
                    NUMBER_COLOR, thick)
    return image_bgr


def encode_png(image_rgb):
    """Temiz şemayı base64 PNG metnine çevirir. Neden PNG: çizgi çizimde JPEG kenarları bulandırıyor."""
    _, buf = cv2.imencode(".png", cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR))
    return base64.b64encode(buf.tobytes()).decode("ascii")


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
    image = await read_image(file)
    start = time.perf_counter()
    detections, plotted = detection.detect(model, image)
    return {"tespitler": detections, "sinif_sayilari": detection.count_by_class(detections),
            "toplam": len(detections), "sure_ms": round((time.perf_counter() - start) * 1000),
            "boyut": [image.shape[1], image.shape[0]], "gorsel_jpeg_base64": encode_result_image(plotted)}


@app.post("/degerler")
async def values_endpoint(file: UploadFile = File(...)):
    """Yazıları okuyup elemanlara bağlar; ad ve değerleri, bağlanmayan yazıları ve çizilmiş görseli döndürür.

    Neden /tespit'ten ayrı: OCR işlemcide yavaş; tespit sonucu onu beklemesin.
    """
    model = get_model()
    image = await read_image(file)
    start = time.perf_counter()
    detections, _ = detection.detect(model, image)
    texts = ocr.read_texts(get_ocr(), image, detections)
    rows, unmatched = ocr.assign_values(texts, detections)
    n_components = sum(d["sinif"] not in ocr.NOT_COMPONENTS for d in detections)
    return {"elemanlar": rows, "baglanmayan": unmatched, "yazi_sayisi": len(texts), "bos_eleman": n_components - len(rows),
            "sure_ms": round((time.perf_counter() - start) * 1000), "boyut": [image.shape[1], image.shape[0]],
            "gorsel_jpeg_base64": encode_result_image(draw_values(image, rows))}


@app.post("/baglantilar")
async def connections_endpoint(file: UploadFile = File(...)):
    """Elemanları bulur, tel bağlantılarını (düğümleri) çıkarır; düğüm listesini ve renkli düğüm görselini döndürür.

    Neden /tespit'ten ayrı: defter çizgisi silme büyük fotoğrafta ~12 sn sürüyor; tespit sonucu onu beklemesin.
    Ayar Aşama 6'da doğrulamada seçilen: kesişimsiz, defter çizgileri silinmiş ikili girdi (wires.py varsayılanları).
    """
    model = get_model()
    image = await read_image(file)
    start = time.perf_counter()
    detections, _ = detection.detect(model, image)
    result = wires.extract_nets(image, detections)
    summary = wires.net_summary(detections, result)
    canvas = draw_numbers(wires.draw_nets(image, detections, result), summary["elemanlar"])
    return {**summary, "sure_ms": round((time.perf_counter() - start) * 1000), "boyut": [image.shape[1], image.shape[0]],
            "gorsel_jpeg_base64": encode_result_image(canvas)}


def draw_names(image_bgr, detections, elements):
    """Netlistteki eleman adlarını (R1, Q2...) kutuların sol üstüne yazar."""
    side = max(image_bgr.shape[:2])
    thick = max(2, round(side * LINE_RATIO))
    for element in elements:
        x1, y1 = (int(v) for v in detections[element["no"]]["kutu"][:2])
        cv2.putText(image_bgr, element["ad"], (x1, max(0, y1 - thick)), cv2.FONT_HERSHEY_SIMPLEX, thick / 2.5, NUMBER_COLOR, thick)
    return image_bgr


@app.post("/netlist")
async def netlist_endpoint(file: UploadFile = File(...)):
    """Uçtan uca: tespit → yön → tel düğümleri → uç rolleri → OCR → SPICE (+ malzeme listesi, ngspice denetimi varsa).

    Neden ayrı uç: OCR ve defter çizgisi silme işlemcide birkaç saniye sürüyor; diğer sekmeler bunu beklemesin.
    """
    model = get_model()
    image = await read_image(file)
    start = time.perf_counter()
    detections, _ = detection.detect(model, image)
    prepared = wires.wire_input(image)
    analysis = {"goruntu": image, "tespitler": detections, "maske": prepared, "yazilar": ocr.read_texts(get_ocr(), image, detections),
                "teller": {}}
    key = uuid.uuid4().hex
    _analyses[key] = analysis
    while len(_analyses) > MAX_ANALYSES:
        _analyses.popitem(last=False)
    return netlist_response(key, analysis, [], start)


class Corrections(BaseModel):
    """/duzelt isteği: analiz kimliği ve özgün sonuca sırayla uygulanacak bütün düzeltmeler (src/corrections.py biçiminde)."""
    kimlik: str
    duzeltmeler: list[dict] = Field(max_length=MAX_CORRECTIONS)


@app.post("/duzelt")
def correct_endpoint(body: Corrections):
    """Elle düzeltmeleri uygulayıp netlisti ve şemayı yeniler. Fotoğraf yeniden gönderilmez, tespit ve OCR tekrarlanmaz."""
    analysis = _analyses.get(body.kimlik)
    if analysis is None:
        raise HTTPException(404, "Bu fotoğrafın analizi sunucuda kalmamış; netlisti yeniden çıkarın.")
    try:
        return netlist_response(body.kimlik, analysis, body.duzeltmeler, time.perf_counter())
    except ValueError as error:
        raise HTTPException(400, str(error))


def traced(analysis, detections):
    """Tel düğümleri ve yön açıları; yalnız tür düzeltmesi değişince yeniden hesaplanır (bağlantı düzeltmesi anında yanıt versin)."""
    classes, cached = tuple(d["sinif"] for d in detections), analysis["teller"]
    if cached.get("siniflar") != classes:
        yon = get_orientation()
        nets = wires.extract_nets(analysis["goruntu"], detections, prepared=analysis["maske"])
        angles = roles.element_angles(yon, analysis["goruntu"], detections, nets, analysis["maske"] < 128)
        analysis["teller"] = cached = {"siniflar": classes, "dugumler": nets, "acilar": angles}
    return cached["dugumler"], cached["acilar"]


def edit_info(key, image, detections, nets, elements, role_map):
    """Düzeltme ekranının verisi: seçilebilir elemanlar (kutu, ad, değer), uçlar (konum, düğüm rengi) ve tür listesi."""
    named = {e["no"]: e for e in elements}
    shown = [i for i, d in enumerate(detections) if d["sinif"] not in HIDDEN_IN_EDITOR and i not in nets["atilan"]]
    return {"kimlik": key, "boyut": [image.shape[1], image.shape[0]], "siniflar": corrections.CLASSES,
            "elemanlar": [{"no": i, "sinif": detections[i]["sinif"], "kutu": [float(v) for v in detections[i]["kutu"]],
                           "ad": named.get(i, {}).get("ad"), "deger": named.get(i, {}).get("deger"),
                           "deger_kaynagi": named.get(i, {}).get("deger_kaynagi"),
                           "cevrilebilir": bool(set(role_map.get(i, {})) & set(corrections.FLIPPED))} for i in shown],
            "uclar": [{"eleman": e["eleman"], **dict(zip("xy", corrections.edge_point(e["x"], e["y"], detections[e["eleman"]]["kutu"]))),
                       "dugum": e["dugum"],
                       "renk": None if e["dugum"] is None else "#%02x%02x%02x" % tuple(wires.net_color(e["dugum"])[::-1])}
                      for e in nets["uclar"] if e["eleman"] in set(shown)]}


def netlist_response(key, analysis, edits, start):
    """Analiz + düzeltmeler → /netlist ve /duzelt'in ortak yanıtı. Analizdeki özgün sonuç değişmez."""
    image, texts = analysis["goruntu"], analysis["yazilar"]
    detections = corrections.apply_classes(analysis["tespitler"], edits)
    values = corrections.edited_values(detections, edits)
    nets, angles = traced(analysis, detections)
    nets = corrections.apply_links(nets, edits)
    role_map = corrections.apply_flips(detections, roles.assign_roles(detections, nets, angles, analysis["maske"] < 128), edits)
    result = netlist.build(detections, nets, role_map, texts, values=values)
    objects, links = schematic.layout(detections, nets, role_map, (image.shape[1], image.shape[0]))
    drawing = schematic.render(objects, links, result["elemanlar"], schematic.supply_labels(detections, nets, texts))
    circuit = falstad.build(objects, links, result["elemanlar"], supply.terminal_supplies(detections, nets, texts)) if objects else None
    warnings = result["uyarilar"] + ([] if get_orientation() is not None else ["Yön modeli yok: kutuplu elemanların uçları varsayıldı."])
    canvas = draw_names(wires.draw_nets(image, detections, nets), detections, result["elemanlar"])
    return {"spice": result["spice"], "malzeme": netlist.bill_of_materials(result),
            "elemanlar": [{k: e.get(k) for k in ("ad", "sinif", "deger", "deger_kaynagi", "uclar", "uyarilar")} for e in result["elemanlar"]],
            "atlananlar": result["atlananlar"], "uyarilar": warnings, "ngspice": check_spice(result["spice"]),
            "duzenle": edit_info(key, image, detections, nets, result["elemanlar"], role_map),
            "falstad": circuit, "falstad_adresi": falstad.link(circuit) if circuit else None,
            "orijinal_jpeg_base64": encode_result_image(image),  # Neden: tarayıcı HEIC gösteremiyor
            "sema_png_base64": encode_png(drawing) if drawing is not None else None,
            "sema_boyut": [drawing.shape[1], drawing.shape[0]] if drawing is not None else None,
            "sure_ms": round((time.perf_counter() - start) * 1000), "gorsel_jpeg_base64": encode_result_image(canvas)}
