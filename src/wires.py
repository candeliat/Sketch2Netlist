"""Aşama 6 — Kablo bağlantılarını çıkarma (düğümler / net'ler).

Katmanlar:
- Hazır / uyarlanmış yöntem: tel parçalarını çıkarma (best_candidate_v4) ve tel uçlarını eleman uçlarına bağlama
  (scale_completion), circuit-digitization deposundan (MIT, third_party/circuit_digitization, değiştirilmeden).
- Bizim yazdığımız: sınıf eşlemesi, girdi seçimi (gri ya da Aşama 3 ikili görüntüsü), kesişimlerin ele alınışı, düğüm çıktısı,
  ara görsellerin kaydı ve değerlendirme (wires_eval.py).
Neden hazır yöntem: aynı veri setinde (CGHD) insan doğrulamalı 31 görüntüde bağlantı F1 0,88 ölçülmüş; sıfırdan yazmak yerine
üzerine ekleme yapıyoruz (kullanıcı kararı, 11.12.2026).
"""
import os
import sys
from pathlib import Path

import cv2
import numpy as np

from src import preprocessing

THIRD_PARTY = Path(__file__).resolve().parents[1] / "third_party" / "circuit_digitization"
if str(THIRD_PARTY) not in sys.path:
    sys.path.insert(0, str(THIRD_PARTY))

# Bizim sınıf adımız → circuit-digitization sınıf numarası (core/component_classes.py). Mantık kapısı ve "diğer" için
# ayrı numara yok: "and" ve "unknown" en yakın karşılıklar (uç sayısı kısıtları bu sınıflarda gevşek).
CLASS_IDS = {"capacitor.polarized": 3, "capacitor.unpolarized": 4, "crossover": 5, "diode": 8, "diode.light_emitting": 9,
             "gnd": 13, "inductor": 14, "integrated_circuit": 16, "junction": 19, "lamp": 20, "logic_gate": 0,
             "operational_amplifier": 28, "resistor": 37, "switch": 42, "terminal": 43, "text": 44,
             "transistor.bjt": 47, "transistor.fet": 48, "voltage.ac": 53, "voltage.battery": 54, "voltage.dc": 55,
             "other_component": 51}
JOIN_STRATEGY = "scale_completion"  # Yayımlanan en iyi bağlama (insan doğrulamalı 31 görüntüde F1 0,88).
# Kesişimler (crossover) bağlamaya eleman olarak verilsin mi? Neden ayar: hazır kod kesişimi junction gibi bir uç
# noktası sayabiliyor; bu, kesişen iki teli yanlışlıkla birleştirebilir. Doğrulamada kapalı biraz daha iyi (F1 0,711 / 0,703).
USE_CROSSOVER = os.environ.get("WIRES_CROSSOVER", "0") == "1"
# Tel çıkarıcıya verilen görüntü: "gri" (hazır kodun Sauvola eşiklemesi), "ikili" (Aşama 3) ya da "ikili_temiz" (defter
# çizgileri silinmiş ikili). Doğrulama F1 (gerçek kutu, kesişimsiz): gri 0,687, ikili 0,696, ikili_temiz 0,711 → seçildi.
WIRE_INPUT = os.environ.get("WIRES_INPUT", "ikili_temiz")
# Düğüm renklerinin OpenCV ton aralığı. Neden 15-165: kırmızı (0 ve 179 çevresi) bağlanmayan uçlara ayrıldı.
NET_HUE_MIN, NET_HUE_MAX = 15, 165
NET_COLORS = 24      # Görselde düğüm renklerinin sayısı (tekrar eder; komşu düğümler çoğunlukla farklı renkte).
# Yazılar bağlamaya eleman olarak verilmez; mürekkepleri silinir. Neden: yazı elektriksel değil, ama eleman sayılırsa tel
# uçlarını kendine çekip gerçek bağlantıyı koparabiliyor (C276 denemesinde görüldü).
NON_CONDUCTIVE = {"text"}
TEXT_ERASE_PAD = 0.1  # Yazı kutusu silinirken her yana kutu boyunun bu oranı kadar pay (mürekkep kutudan taşabiliyor).
# Aynı elemana farklı sınıfla iki kutu konmuşsa (YOLO'nun NMS'i sınıf başına) düşük güvenli olan atılır. Neden 0,5: yaygın NMS
# eşiği; doğrulamada 0,3/0,5/0,7 aynı sonucu verdi (74 fazla kutudan 17-19'u gitti, doğru eşleşme kaybı 0).
OVERLAP_IOU = 0.5
# Uygulamadaki bağlantı listesinde gösterilmeyen sınıflar. Neden: birleşim noktası ve kesişim eleman değil, telin parçası;
# düğümler bunların üzerinden zaten birleşiyor (değerlendirme de yalnız elektriksel elemanların çiftlerini sayıyor).
NOT_LISTED = {"junction", "crossover"}
DRAW_THICKNESS = 3   # Görseldeki çizgi kalınlığı (piksel, 1000 px'lik görüntü için; boyutla ölçeklenir).


def box_iou(a, b):
    """İki (x1, y1, x2, y2) kutusunun kesişim / birleşim oranı."""
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h
    return w * h / union if union > 0 else 0.0


def overlapping_duplicates(detections, threshold=OVERLAP_IOU):
    """Sınıftan bağımsız çakışma ayıklaması: başka bir elemanla IoU'su eşiği aşan düşük güvenli kutuların sıraları (küme).

    Neden: aynı elemanda iki kutu ikisi de uç alır ve sahte bağlantılar üretir. Yazı ve kesişim kutuları hesaba katılmaz.
    Güveni olmayan (elle etiketli) kutular 1 sayılır.
    """
    candidates = [i for i, d in enumerate(detections) if d["sinif"] not in NON_CONDUCTIVE | {"crossover"}]
    candidates.sort(key=lambda i: -detections[i].get("guven", 1.0))
    kept, dropped = [], set()
    for i in candidates:
        if any(box_iou(detections[i]["kutu"], detections[j]["kutu"]) > threshold for j in kept):
            dropped.add(i)
        else:
            kept.append(i)
    return dropped


def to_components(detections, use_crossover=USE_CROSSOVER):
    """Tespitleri hazır kodun eleman biçimine çevirir: [(sınıf no, 4 köşe, (x1, y1, x2, y2))].

    Girdi: [{"sinif", "kutu"}]. Çıktı: (bileşen listesi, her bileşenin tespit listesindeki sırası).
    Eksen hizalı kutu 4 köşeli çokgen olarak verilir (hazır kod döndürülmüş kutu da kabul ediyor; bizim YOLO'muz eksen hizalı).
    """
    components, origin = [], []
    dropped = overlapping_duplicates(detections)
    for index, det in enumerate(detections):
        if index in dropped or det["sinif"] in NON_CONDUCTIVE or (det["sinif"] == "crossover" and not use_crossover):
            continue
        x1, y1, x2, y2 = (int(round(v)) for v in det["kutu"])
        # Köşe sırası hazır kodun beklediği gibi: sağ üst, sol üst, sol alt, sağ alt (netlist.derive_pins_from_obb).
        # Önceden sol üstten başlıyordu; çok uçlu elemanların uçları yatayda aynalanıyordu (op-amp girişi sağda).
        components.append((CLASS_IDS.get(det["sinif"], CLASS_IDS["other_component"]),
                           [(x2, y1), (x1, y1), (x1, y2), (x2, y2)], (x1, y1, x2, y2)))
        origin.append(index)
    return components, origin


def wire_input(image_bgr, source=WIRE_INPUT):
    """Tel çıkarıcıya verilecek gri görüntü. "ikili": Aşama 3 ikilisi (mürekkep 0, kâğıt 255), "ikili_temiz": defter çizgileri
    silinmiş ikili, "gri": düz gri görüntü.

    Neden ikili de var: Aşama 3'te gölge düzeltmeli eşikleme bizim katkımız; çizgili defter kâğıdında hazır eşiklemeden
    iyi olup olmadığı doğrulamada ölçülür.
    """
    gray = preprocessing.to_gray(image_bgr)
    if source == "gri":
        return gray
    ink = preprocessing.binarize(gray)
    if source == "ikili_temiz":  # defter çizgileri silinmiş ikili (çizgili kâğıt için)
        ink = preprocessing.remove_rulings(ink)
    return np.where(ink > 0, 0, 255).astype(np.uint8)


def erase_texts(gray, detections, pad=TEXT_ERASE_PAD):
    """Yazı kutularını kutu çevresinin ortanca gri değeriyle boyar (kâğıt rengi). Çıktı: yeni gri görüntü."""
    out = gray.copy()
    h, w = gray.shape
    for det in detections:
        if det["sinif"] not in NON_CONDUCTIVE:
            continue
        x1, y1, x2, y2 = det["kutu"]
        dx, dy = (x2 - x1) * pad, (y2 - y1) * pad
        a, b = max(0, int(x1 - dx)), max(0, int(y1 - dy))
        c, d = min(w, int(x2 + dx) + 1), min(h, int(y2 + dy) + 1)
        if c > a and d > b:
            out[b:d, a:c] = int(np.median(gray[max(0, b - 5):d + 5, max(0, a - 5):c + 5]))
    return out


def extract_nets(image_bgr, detections, use_crossover=USE_CROSSOVER, source=WIRE_INPUT, prepared=None):
    """Görüntü ve tespitlerden düğümleri çıkarır.

    Çıktı: {"teller": [((x1, y1), (x2, y2))], "tel_dugum": [düğüm ya da None], "uclar": [{"eleman", "uc", "x", "y", "dugum"}], "dugumler": {no: [eleman]}}.
    "eleman" tespit listesindeki sıradır. Bir ucu hiçbir tele değmeyen eleman da listede kalır (dugum = None).
    prepared: önceden hesaplanmış wire_input çıktısı (aynı görüntüde birçok ayar denenirken eşikleme tekrarlanmasın diye).
    """
    from wire_detection.benchmark.join_eval_134 import detect_wires
    from wire_detection.core.join_strategies import make_pins, make_pins_junction_aware, run_strategy
    components, origin = to_components(detections, use_crossover)
    gray = erase_texts(prepared if prepared is not None else wire_input(image_bgr, source), detections)
    wires = detect_wires(gray, components)
    pins, netlist = run_strategy(JOIN_STRATEGY, wires, components, std_pins=make_pins(wires, components),
                                 junc_pins=make_pins_junction_aware(wires, components))
    ends, nodes = [], {}
    for pin in pins:
        node = netlist.pin_to_node.get((pin.component_idx, pin.pin_name))
        element = origin[pin.component_idx]
        ends.append({"eleman": element, "uc": pin.pin_name, "x": int(pin.x), "y": int(pin.y), "dugum": node})
        if node is not None:
            nodes.setdefault(node, set()).add(element)
    wire_node = {w: node.node_id for node in netlist.nodes for w in node.wires}
    return {"teller": wires, "tel_dugum": [wire_node.get(i) for i in range(len(wires))], "uclar": ends,
            "dugumler": {k: sorted(v) for k, v in nodes.items()}}


def net_color(index):
    """Düğüm numarasından ayırt edilebilir bir BGR rengi (HSV çemberinde altın oran adımı).

    Ton kırmızı bandın dışında tutulur (OpenCV tonu 0-179; kırmızı 0 ve 179 çevresi). Neden: bağlanmayan uç kırmızı çiziliyor;
    ilk sürümde 0 numaralı düğüm de kırmızı çıkıyor, ikisi karışıyordu.
    """
    hue = NET_HUE_MIN + int((index * 0.618034 % 1.0) * (NET_HUE_MAX - NET_HUE_MIN))
    hsv = np.uint8([[[hue, 230, 220]]])
    return tuple(int(c) for c in cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0])


def draw_nets(image_bgr, detections, result):
    """Telleri ve uçları ait oldukları düğümün rengiyle çizer; elemanları gri kutuyla gösterir. Bağlanmayan uç kırmızı.

    Çıktı: yeni görüntü. Neden: düğüm hataları (iki düğümün birleşmesi, kopan tel) renkten gözle hemen görülür.
    """
    canvas = image_bgr.copy()
    thickness = max(1, round(DRAW_THICKNESS * max(canvas.shape[:2]) / 1000))
    for det in detections:
        x1, y1, x2, y2 = (int(v) for v in det["kutu"])
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (128, 128, 128), thickness)
    for (p1, p2), node in zip(result["teller"], result["tel_dugum"]):
        color = net_color(node) if node is not None else (60, 60, 60)  # Hiçbir uca bağlanmayan tel koyu gri.
        cv2.line(canvas, tuple(map(int, p1)), tuple(map(int, p2)), color, thickness)
    for end in result["uclar"]:
        color = net_color(end["dugum"]) if end["dugum"] is not None else (0, 0, 255)
        cv2.circle(canvas, (end["x"], end["y"]), thickness * 2, color, -1)
    return canvas


def net_summary(detections, result):
    """Uygulama için düğüm özeti: listelenen elemanlara 1'den numara verir, her düğümde hangi numaralı elemanlar olduğunu söyler.

    Girdi: tespitler ve extract_nets çıktısı. Çıktı: {"elemanlar": [{"no", "sinif", "kutu", "sira"}],
    "dugumler": [{"no", "elemanlar", "renk"}], "baglanmayan_uc": sayı}. "sira" tespit listesindeki sıradır (görsele numara yazmak için).
    Yalnız en az iki listelenen elemanı birleştiren düğümler verilir: tek elemanlı düğüm bir bağlantı değildir.
    Renk (#rrggbb) görseldeki düğüm rengiyle aynıdır; liste ile görsel böylece eşleştirilir.
    """
    listed = sorted({end["eleman"] for end in result["uclar"]} - {i for i, d in enumerate(detections) if d["sinif"] in NOT_LISTED})
    number = {index: n + 1 for n, index in enumerate(listed)}
    elements = [{"no": number[i], "sinif": detections[i]["sinif"], "kutu": detections[i]["kutu"], "sira": i} for i in listed]
    nets = []
    for node, members in sorted(result["dugumler"].items()):
        shown = sorted(number[m] for m in members if m in number)
        if len(shown) >= 2:
            b, g, r = net_color(node)
            nets.append({"no": len(nets) + 1, "elemanlar": shown, "renk": f"#{r:02x}{g:02x}{b:02x}"})
    loose = sum(end["dugum"] is None for end in result["uclar"])
    return {"elemanlar": elements, "dugumler": nets, "baglanmayan_uc": loose}


def component_pairs(nodes, keep):
    """Aynı düğümü paylaşan eleman çiftleri (değerlendirme ölçütü). Girdi: {düğüm: [eleman]}, sayılacak elemanlar."""
    pairs = set()
    for members in nodes.values():
        members = sorted(set(members) & keep)
        pairs.update((a, b) for i, a in enumerate(members) for b in members[i + 1:])
    return pairs
