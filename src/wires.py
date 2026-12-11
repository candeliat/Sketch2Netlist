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
# noktası sayabiliyor; bu, kesişen iki teli yanlışlıkla birleştirebilir. Doğrulamada iki seçenek ölçülür.
USE_CROSSOVER = os.environ.get("WIRES_CROSSOVER", "1") == "1"
# Tel çıkarıcıya verilen görüntü: "gri" (hazır kodun kendi Sauvola eşiklemesi) ya da "ikili" (Aşama 3 çıktımız).
WIRE_INPUT = os.environ.get("WIRES_INPUT", "gri")
NET_COLORS = 24       # Görselde düğüm renklerinin sayısı (tekrar eder; komşu düğümler çoğunlukla farklı renkte).
DRAW_THICKNESS = 3    # Görseldeki çizgi kalınlığı (piksel, 1000 px'lik görüntü için; boyutla ölçeklenir).


def to_components(detections, use_crossover=USE_CROSSOVER):
    """Tespitleri hazır kodun eleman biçimine çevirir: [(sınıf no, 4 köşe, (x1, y1, x2, y2))].

    Girdi: [{"sinif", "kutu"}]. Çıktı: (bileşen listesi, her bileşenin tespit listesindeki sırası).
    Eksen hizalı kutu 4 köşeli çokgen olarak verilir (hazır kod döndürülmüş kutu da kabul ediyor; bizim YOLO'muz eksen hizalı).
    """
    components, origin = [], []
    for index, det in enumerate(detections):
        if det["sinif"] == "crossover" and not use_crossover:
            continue
        x1, y1, x2, y2 = (int(round(v)) for v in det["kutu"])
        components.append((CLASS_IDS.get(det["sinif"], CLASS_IDS["other_component"]),
                           [(x1, y1), (x2, y1), (x2, y2), (x1, y2)], (x1, y1, x2, y2)))
        origin.append(index)
    return components, origin


def wire_input(image_bgr, source=WIRE_INPUT):
    """Tel çıkarıcıya verilecek gri görüntü. "ikili": Aşama 3 ikilisi (mürekkep 0, kâğıt 255), "gri": düz gri görüntü.

    Neden ikili de var: Aşama 3'te gölge düzeltmeli eşikleme bizim katkımız; çizgili defter kâğıdında hazır eşiklemeden
    iyi olup olmadığı doğrulamada ölçülür.
    """
    gray = preprocessing.to_gray(image_bgr)
    if source != "ikili":
        return gray
    return np.where(preprocessing.binarize(gray) > 0, 0, 255).astype(np.uint8)


def extract_nets(image_bgr, detections, use_crossover=USE_CROSSOVER, source=WIRE_INPUT):
    """Görüntü ve tespitlerden düğümleri çıkarır.

    Çıktı: {"teller": [((x1, y1), (x2, y2))], "tel_dugum": [düğüm ya da None], "uclar": [{"eleman", "uc", "x", "y", "dugum"}], "dugumler": {no: [eleman]}}.
    "eleman" tespit listesindeki sıradır. Bir ucu hiçbir tele değmeyen eleman da listede kalır (dugum = None).
    """
    from wire_detection.benchmark.join_eval_134 import detect_wires
    from wire_detection.core.join_strategies import make_pins, make_pins_junction_aware, run_strategy
    components, origin = to_components(detections, use_crossover)
    gray = wire_input(image_bgr, source)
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
    """Düğüm numarasından ayırt edilebilir bir BGR rengi (HSV çemberinde altın oran adımı)."""
    hue = int((index * 0.618034 % 1.0) * 179)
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
        cv2.circle(canvas, (end["x"], end["y"]), thickness * 3, color, -1)
    return canvas


def component_pairs(nodes, keep):
    """Aynı düğümü paylaşan eleman çiftleri (değerlendirme ölçütü). Girdi: {düğüm: [eleman]}, sayılacak elemanlar."""
    pairs = set()
    for members in nodes.values():
        members = sorted(set(members) & keep)
        pairs.update((a, b) for i, a in enumerate(members) for b in members[i + 1:])
    return pairs
