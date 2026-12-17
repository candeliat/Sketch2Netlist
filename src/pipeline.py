"""Ana akış: fotoğraf → tespit → tel maskesi → OCR → düğümler → uç rolleri → netlist, temiz şema ve Falstad çıktısı.

Neden ayrı dosya: aynı akışı hem FastAPI sunucusu (server/api.py) hem Streamlit arayüzü (app.py) kullanıyor. İki adıma bölündü:
analyze ağırdır ve fotoğraf başına bir kez çalışır; build_circuit hızlıdır, her elle düzeltmede yeniden çalışır.
"""
import cv2

from src import corrections, detection, falstad, netlist, ocr, photo_check, roles, schematic, supply, upright, wires

# Değerler görselindeki çizim rengi (BGR) ve görselin uzun kenarına göre çizgi kalınlığı. Neden oran: fotoğraf boyutu değişken.
MATCH_COLOR = (200, 60, 0)
LINE_RATIO = 1 / 500
# Eleman adlarının rengi (BGR). Neden kırmızı: düğüm renkleri kırmızı bandın dışında, adlarla karışmıyor; kâğıt üstünde seçiliyor.
NAME_COLOR = (0, 0, 255)


def detect_upright(detector, reader, image_bgr):
    """Tespit yapar; fotoğraf yan duruyorsa çevirip yineler. Çıktı: (görüntü, tespitler, kutulu görüntü, notlar)."""
    detections, plotted = detection.detect(detector, image_bgr)
    turn = upright.quarter_turn(detector, reader, image_bgr, detections)
    if not turn:
        return image_bgr, detections, plotted, []
    image_bgr = upright.rotate(image_bgr, turn)
    return image_bgr, *detection.detect(detector, image_bgr), ["Fotoğraf yan duruyordu, çevrilerek işlendi."]


def straighten(detector, reader, image_bgr):
    """Tespit yapar; fotoğraf yan ya da eğikse düzeltip yeniden tespit eder.

    Çıktı: {"goruntu" (düzeltilmiş), "kutulu", "tespitler", "notlar" (ne yapıldığı), "maske"}. Küçük eğim ancak teller bulununca ölçülebilir.
    """
    image_bgr, detections, plotted, notes = detect_upright(detector, reader, image_bgr)
    mask = wires.wire_input(image_bgr, detections=detections)
    tilt = upright.wire_tilt(wires.extract_nets(image_bgr, detections, prepared=mask)["teller"])
    if abs(tilt) >= upright.MIN_TILT_DEG:
        image_bgr = upright.rotate(image_bgr, tilt)
        detections, plotted = detection.detect(detector, image_bgr)
        mask = upright.rotate_mask(mask, tilt)
        notes.append(f"Fotoğraf {abs(tilt):.0f} derece eğikti, düzeltilerek işlendi.")
    return {"goruntu": image_bgr, "kutulu": plotted, "tespitler": detections, "notlar": notes, "maske": mask}


def analyze(detector, reader, image_bgr):
    """Fotoğraf başına bir kez yapılan ağır işler: tespit, tel maskesi, yazı okuma.

    Girdi: YOLO modeli, OCR modeli, BGR görüntü. Çıktı: {"goruntu", "kutulu" (kutuları çizilmiş görüntü), "tespitler",
    "maske" (mürekkep 0, kâğıt 255), "yazilar", "notlar" (çekim uyarıları), "teller" (trace'in önbelleği)}. Görüntü yan ya da eğikse
    düzeltilmiş hâlidir; bütün kutular ona göredir.
    """
    result = straighten(detector, reader, image_bgr)
    texts = ocr.read_texts(reader, result["goruntu"], result["tespitler"])
    notes = photo_check.photo_warnings(image_bgr, result["tespitler"]) + result["notlar"]  # Netlik özgün fotoğrafta ölçülür.
    detections = supply.arrows_to_terminals(result["tespitler"], result["maske"] < 128)
    return {**result, "tespitler": supply.batteries_from_text(detections, texts), "yazilar": texts, "notlar": notes, "teller": {}}


def trace(analysis, detections, orientation_model):
    """Tel düğümleri ve yön açıları; yalnız tür düzeltmesi değişince yeniden hesaplanır (bağlantı düzeltmesi anında yanıt versin)."""
    classes, cached = tuple(d["sinif"] for d in detections), analysis["teller"]
    if cached.get("siniflar") != classes:
        nets = wires.extract_nets(analysis["goruntu"], detections, prepared=analysis["maske"])
        angles = roles.element_angles(orientation_model, analysis["goruntu"], detections, nets, analysis["maske"] < 128)
        analysis["teller"] = cached = {"siniflar": classes, "dugumler": nets, "acilar": angles}
    return cached["dugumler"], cached["acilar"]


def build_circuit(analysis, orientation_model, edits=()):
    """Analiz + elle düzeltmeler → devre. Analizdeki özgün sonuç değişmez; geçersiz düzeltmede ValueError.

    Çıktı: {"tespitler", "dugumler", "roller", "netlist" (netlist.build çıktısı), "uyarilar", "sema" (RGB ya da None),
    "falstad" (metin ya da None), "baglanti_gorseli" (BGR)}.
    """
    corrections.check_kinds(edits)
    image, texts = analysis["goruntu"], analysis["yazilar"]
    size = (image.shape[1], image.shape[0])
    detections = corrections.apply_classes(analysis["tespitler"], edits)
    values = corrections.edited_values(detections, edits)
    nets, angles = trace(analysis, detections, orientation_model)
    nets = corrections.apply_links(nets, edits)
    role_map = corrections.apply_flips(detections, roles.assign_roles(detections, nets, angles, analysis["maske"] < 128), edits)
    result = netlist.build(detections, nets, role_map, texts, values=values)
    objects, links = schematic.layout(detections, nets, role_map, size)
    drawing = schematic.render(objects, links, result["elemanlar"], schematic.supply_labels(detections, nets, texts))
    circuit = falstad.build(objects, links, result["elemanlar"], supply.terminal_supplies(detections, nets, texts)) if objects else None
    missing = [] if orientation_model is not None else ["Yön modeli yok: kutuplu elemanların uçları varsayıldı."]
    return {"tespitler": detections, "dugumler": nets, "roller": role_map, "netlist": result, "uyarilar": analysis["notlar"] + result["uyarilar"] + missing,
            "sema": drawing, "falstad": circuit,
            "baglanti_gorseli": draw_names(wires.draw_nets(image, detections, nets), detections, result["elemanlar"])}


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
        cv2.putText(canvas, str(row["no"]), (x1, y1 - thick), cv2.FONT_HERSHEY_SIMPLEX, thick / 2.5, NAME_COLOR, thick)
    return canvas


def draw_names(image_bgr, detections, elements):
    """Netlistteki eleman adlarını (R1, Q2...) kutuların sol üstüne yazar."""
    side = max(image_bgr.shape[:2])
    thick = max(2, round(side * LINE_RATIO))
    for element in elements:
        x1, y1 = (int(v) for v in detections[element["no"]]["kutu"][:2])
        cv2.putText(image_bgr, element["ad"], (x1, max(0, y1 - thick)), cv2.FONT_HERSHEY_SIMPLEX, thick / 2.5, NAME_COLOR, thick)
    return image_bgr
