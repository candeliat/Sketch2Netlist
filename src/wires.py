"""Aşama 6 — Kablo bağlantılarını çıkarma (düğümler / net'ler).

Katmanlar:
- Hazır / uyarlanmış yöntem: tel parçalarını çıkarma (best_candidate_v4) ve tel uçlarını eleman uçlarına bağlama
  (scale_completion), circuit-digitization deposundan (MIT, third_party/circuit_digitization, değiştirilmeden).
- Bizim yazdığımız: sınıf eşlemesi, girdi seçimi (gri ya da Aşama 3 ikili görüntüsü), kesişimlerin ele alınışı, düğüm çıktısı,
  ara görsellerin kaydı ve değerlendirme (wires_eval.py).
Neden hazır yöntem: aynı veri setinde (CGHD) insan doğrulamalı 31 görüntüde bağlantı F1 0,88 ölçülmüş; sıfırdan yazmak yerine
üzerine ekleme yapıyoruz (kullanıcı kararı, 11.12.2026).
"""
import math
import os
import sys
from collections import Counter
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
             "current.dc": 55, "current.ac": 53,  # hazır kodda akım kaynağı yok; uçları gerilim kaynağıyla aynı yerde
             "other_component": 51}
JOIN_STRATEGY = "scale_completion"  # Yayımlanan en iyi bağlama (insan doğrulamalı 31 görüntüde F1 0,88).
# Kesişimler (crossover) bağlamaya eleman olarak verilsin mi? Neden ayar: hazır kod kesişimi junction gibi bir uç
# noktası sayabiliyor; bu, kesişen iki teli yanlışlıkla birleştirebilir. Doğrulamada kapalı biraz daha iyi (F1 0,711 / 0,703).
USE_CROSSOVER = os.environ.get("WIRES_CROSSOVER", "0") == "1"
# Kesişen telleri birleştirme (bizim kuralımız): teller kesişim kutusunda bölünerek çıkarılır, karşılıklı uçlar tek tel yapılır.
# Neden: kesişimsiz çıkarmada üstten geçen telin altındaki tel hiç bulunmuyordu (d7_C77'de 3 kopuk tel).
BRIDGE_CROSSINGS = True
BRIDGE_REACH = 0.75      # Tel ucunun kesişim kutusuna en büyük uzaklığı (kutunun uzun kenarının katı); hazır kod telleri kutunun biraz dışında bitiriyor.
BRIDGE_MAX_BEND = 40     # Karşılıklı sayılan iki telin en büyük kırılması (derece). Neden 40: kesişen teller ~90° ayrık; 45'in altı eşleri karıştırmaz.
# İç içe kutu ayıklaması: küçük kutu bu oranda büyük kutunun içindeyse aynı yer iki kez tespit edilmiş sayılır. Neden IoU yetmez:
# iki transistörü birden saran kutunun her biriyle IoU'su 0,5'in altında (d7_C77'de fazladan Q4).
DROP_NESTED = True
NESTED_RATIO = 0.8
# Aynı yerde hem kesişim hem birleşim noktası kutusu varsa birleşim atılır. Neden: YOLO'nun NMS'i sınıf başına; birleşim kalınca köprüyle
# geçen iki tel birleşiyordu (C276'da 43 eleman tek düğümde).
PREFER_CROSSOVER = True
# Başka elemanları saran kutuya uç verilmez (trafo, röle, optokuplör). Neden: kutunun uçları içteki elemanların uçlarına yapışıp onları
# kısa devre ediyordu (C126, C108).
DROP_CONTAINERS = True
CONTAINERS = {"other_component"}
# Hiçbir elemana değmeyen mürekkep tel sayılmaz. Neden: gerilim okları iki ucun arasında, onlara değmeden durur (C126'da Ue, Ua).
DROP_ISLANDS = True
ISLAND_PAD_PX = 3        # Mürekkebin kutuya değdi sayılması için pay; tespit kutusu çizimden 1-2 piksel dar kalabiliyor.
# Uçlara değen gerilim oku da tel sayılmaz: bir ucu açık uçta, iki ucunda da başka tel var ve bir ucunda ok başı. Neden "başka tel" şartı:
# girişe gelen oklu gerçek telde o ucun tek teli odur. Ok başı, gövdeden ARROW_HEAD kat kalındır; gövdenin hiçbir yeri ARROW_SHAFT katı geçmez.
# Ölçülen: 3 gerçek okta başlar 7-9 kat, 57 gerçek telden koşulları sağlayan yok.
DROP_VOLTAGE_ARROWS = True
ARROW_HEAD, ARROW_SHAFT = 3.0, 1.6
ARROW_ZONE = 2.0         # Ok başının arandığı bölge: uç kutusundan bu kadar kutu boyu. Ok başı, uç dairesiyle yakın boyda çiziliyor.
ARROW_SAMPLES = 120      # Tel boyunca kalınlık ölçülen nokta sayısı.
POINT_REACH = 1.0        # Tel ucu, uç ya da birleşim kutusuna en çok bu kadar (kutu boyunun katı) uzaksa ona bağlı sayılır.
# İki uçlu elemanda uç eksenini tellerin geldiği yandan belirle (bizim kuralımız). Neden: hazır kod dirençte kutunun en-boy
# oranına bakıyor (kareye yakın kutuda iki tel aynı uca bağlanıp kısa devre oluyordu), kaynak ve pilde hep dikey varsayıyor.
FIT_PIN_AXIS = True
PIN_REACH = 0.25         # Tel ucunun kutuya en büyük uzaklığı (kutunun uzun kenarının katı); bundan uzaktaki uç başka elemanındır.
PINS_ON_SHORT_EDGES = {"resistor", "inductor", "diode", "diode.light_emitting", "lamp", "switch"}  # hazır kodun uç kuralı
PINS_ON_LONG_EDGES = {"capacitor.polarized", "capacitor.unpolarized"}
PINS_VERTICAL = {"voltage.dc", "voltage.ac", "voltage.battery", "current.dc", "current.ac"}
AXIS_MARGIN = 1.05       # Çokgenin eni/boyu bu kadar farklı yapılır; hazır kod yalnız hangisinin uzun olduğuna bakıyor.
# Tel çıkarıcıya verilen görüntü: "gri" (hazır kodun Sauvola eşiklemesi), "ikili" (Aşama 3) ya da "ikili_temiz" (defter
# çizgileri silinmiş ikili). Doğrulama F1 (gerçek kutu, kesişimsiz): gri 0,687, ikili 0,696, ikili_temiz 0,711 → seçildi.
# "renkli_temiz" (Aşama 7b): en koyu kanal + kalem rengine göre ayıklama + defter çizgisi silme. 14 yerel doğrulama görüntüsünde
# F1 gerçek kutu 0,774 → 0,828, YOLO 0,698 → 0,795.
# "cizgi_temiz": kalem elemanlardan öğrenilir, çizgili kâğıtta defter çizgileri silinir (preprocessing.clean_paper).
WIRE_INPUT = os.environ.get("WIRES_INPUT", "cizgi_temiz")
# Kalemi öğrenirken kullanılmayan sınıflar. Neden: yazı başka renkte olabilir; noktalar küçük; entegrenin içi çoğunlukla boş.
NOT_PEN = {"text", "junction", "terminal", "crossover", "integrated_circuit", "other_component"}
# Mürekkebi izleyerek kopuk düğüm birleştirme (follow_ink). Neden: hazır kod telleri düz parçalara bölüp uçlarını birleştiriyor;
# parçaların arasında mürekkep kesintisiz sürse de eğri yerlerde bağlantı kopabiliyor.
FOLLOW_INK = True
FOLLOW_SAMPLES = 9       # Her tel üzerinde bakılan nokta sayısı.
FOLLOW_MIN_HITS = 3      # Telin bir mürekkep öbeğine ait sayılması için o öbeğe düşmesi gereken nokta sayısı.
FOLLOW_RADIUS_PX = 3     # Noktanın çevresinde mürekkep aranan yarıçap (hazır kodun çizgileri mürekkepten 1-2 piksel kayabiliyor).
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


def inside_ratio(inner, outer):
    """inner kutusunun alanının ne kadarı outer kutusunun içinde (0-1)."""
    w = max(0.0, min(inner[2], outer[2]) - max(inner[0], outer[0]))
    h = max(0.0, min(inner[3], outer[3]) - max(inner[1], outer[1]))
    return w * h / max((inner[2] - inner[0]) * (inner[3] - inner[1]), 1e-9)


def nested_duplicates(detections, dropped):
    """Aynı sınıftan iç içe kutularda atılacakların sıraları (küme). Yalnız modelin kutularına uygulanır ("guven" alanı olan).

    İçinde iki ya da daha çok aynı sınıf kutu olan büyük kutu atılır (birkaç elemanı birden sarmış); tek kutu varsa düşük güvenli atılır.
    """
    alive = [i for i, d in enumerate(detections) if i not in dropped and "guven" in d and d["sinif"] not in NON_CONDUCTIVE | {"crossover"}]
    out = set()
    for big in alive:
        box = detections[big]["kutu"]
        area = (box[2] - box[0]) * (box[3] - box[1])
        inner = [i for i in alive if i != big and detections[i]["sinif"] == detections[big]["sinif"]
                 and inside_ratio(detections[i]["kutu"], box) >= NESTED_RATIO
                 and (detections[i]["kutu"][2] - detections[i]["kutu"][0]) * (detections[i]["kutu"][3] - detections[i]["kutu"][1]) < area]
        if len(inner) >= 2:
            out.add(big)
        elif inner:
            out.add(min((big, inner[0]), key=lambda i: detections[i]["guven"]))
    return out


def junctions_on_crossings(detections):
    """Kesişim kutusuyla çakışan birleşim noktalarının sıraları (küme). Yalnız modelin kutularına uygulanır ("guven" alanı olan)."""
    crossings = [d["kutu"] for d in detections if d["sinif"] == "crossover"]
    return {i for i, d in enumerate(detections) if d["sinif"] == "junction" and "guven" in d
            and any(box_iou(d["kutu"], box) > OVERLAP_IOU for box in crossings)}


def containers(detections, dropped):
    """İçinde başka bir eleman olan "diğer eleman" kutularının sıraları (küme). Noktalar ve yazılar eleman sayılmaz."""
    parts = [i for i, d in enumerate(detections) if i not in dropped and d["sinif"] not in NOT_PEN]
    return {i for i, d in enumerate(detections) if d["sinif"] in CONTAINERS and i not in dropped
            and any(inside_ratio(detections[j]["kutu"], d["kutu"]) >= NESTED_RATIO for j in parts)}


def duplicates(detections, nested=DROP_NESTED):
    """Tel ve netlist aşamasında yok sayılan kutular: çakışanlar, iç içe olanlar (nested), köprüdeki birleşimler, saran kutular. Çıktı: sıra kümesi."""
    dropped = overlapping_duplicates(detections)
    if nested:
        dropped |= nested_duplicates(detections, dropped)
    if PREFER_CROSSOVER:
        dropped |= junctions_on_crossings(detections)
    return dropped | containers(detections, dropped) if DROP_CONTAINERS else dropped


def drop_islands(wires, ink, detections):
    """Mürekkebi hiçbir elemana ya da noktaya değmeyen telleri atar (gerilim oku, kâğıt çizgisi). Çıktı: kalan teller."""
    labels = cv2.connectedComponents(ink.astype(np.uint8), connectivity=8)[1]
    touched, pad = {0}, ISLAND_PAD_PX
    for det in detections:
        if det["sinif"] not in NON_CONDUCTIVE:
            x1, y1, x2, y2 = (int(round(v)) for v in det["kutu"])
            touched.update(np.unique(labels[max(0, y1 - pad):y2 + pad + 1, max(0, x1 - pad):x2 + pad + 1]).tolist())
    blobs = [wire_blobs(labels, wire) for wire in wires]  # mürekkebi bulunamayan tel (boş sözlük) korunur
    return [wire for wire, found in zip(wires, blobs) if not found or set(found) & touched]


def wire_thickness(ink, start, end, half):
    """Doğru boyunca mürekkep kalınlığı (piksel, ARROW_SAMPLES nokta). half: doğrunun iki yanında bakılan uzaklık; tel hafif eğri olabilir."""
    start, end = np.array(start, float), np.array(end, float)
    along = (end - start) / max(np.hypot(*(end - start)), 1)
    offsets, out = np.arange(-half, half + 1), np.zeros(ARROW_SAMPLES)
    for k, t in enumerate(np.linspace(0, 1, ARROW_SAMPLES)):
        points = np.round(start + (end - start) * t + offsets[:, None] * np.array([-along[1], along[0]])).astype(int)
        inside = (points >= 0).all(axis=1) & (points[:, 0] < ink.shape[1]) & (points[:, 1] < ink.shape[0])
        line = np.zeros(len(offsets) + 2, bool)
        line[1:-1][inside] = ink[points[inside, 1], points[inside, 0]]
        if line.any():
            edges = np.flatnonzero(np.diff(line.astype(np.int8)))  # doğruya en yakın kesintisiz mürekkep parçası
            runs = edges.reshape(-1, 2)
            out[k] = np.ptp(runs[np.argmin(np.abs(runs.mean(axis=1) - half - 0.5))])
    return out


def has_arrow_head(ink, wire, boxes):
    """Telin yalnız bir ucunda ok başı var mı? boxes: iki uçtaki nokta kutuları (kutuların içi ölçülmez)."""
    length = np.hypot(wire[0][0] - wire[1][0], wire[0][1] - wire[1][1])
    sides = [max(b[2] - b[0], b[3] - b[1]) for b in boxes]
    width = wire_thickness(ink, *wire, int(max(sides)))
    place = np.array(wire[0]) + np.linspace(0, 1, ARROW_SAMPLES)[:, None] * (np.array(wire[1], float) - np.array(wire[0]))
    gaps = [np.array([point_gap(p, b) for p in place]) for b in boxes]
    outside = (gaps[0] > 0) & (gaps[1] > 0) & (width > 0)
    zones = [outside & (g <= ARROW_ZONE * s) for g, s in zip(gaps, sides)]
    shaft = outside & ~zones[0] & ~zones[1]
    if length == 0 or not shaft.any():
        return False
    thin = max(np.median(width[shaft]), 1)
    heads = [z.any() and width[z].max() >= ARROW_HEAD * thin for z in zones]
    return sum(heads) == 1 and width[shaft].max() <= ARROW_SHAFT * thin


def point_gap(point, box):
    """Noktanın kutuya uzaklığı (içindeyse 0)."""
    return float(np.hypot(max(box[0] - point[0], 0, point[0] - box[2]), max(box[1] - point[1], 0, point[1] - box[3])))


def drop_voltage_arrows(wires, ink, detections):
    """İki noktaya değen gerilim oklarını (U1, Ue) tellerden çıkarır. Çıktı: kalan teller. Neden: ok tel sayılınca kaynağın iki ucu kısa devre oluyordu."""
    points = [(d["kutu"], d["sinif"]) for d in detections if d["sinif"] in ("terminal", "junction")]

    def point_at(end):
        """Tel ucunun bağlı olduğu noktanın sırası; yoksa None."""
        near = min(range(len(points)), key=lambda i: point_gap(end, points[i][0]), default=None)
        if near is None:
            return None
        box = points[near][0]
        return near if point_gap(end, box) <= POINT_REACH * max(box[2] - box[0], box[3] - box[1]) else None
    ends = [tuple(point_at(end) for end in wire) for wire in wires]
    degree = Counter(p for pair in ends for p in set(pair) if p is not None)
    keep = []
    for wire, (a, b) in zip(wires, ends):
        linked = a is not None and b is not None and a != b and "terminal" in (points[a][1], points[b][1]) and min(degree[a], degree[b]) > 1
        if not (linked and has_arrow_head(ink, wire, (points[a][0], points[b][0]))):
            keep.append(wire)
    return keep


def bridge_pairs(wires, box):
    """Kesişim kutusunda karşılıklı duran tel çiftleri: [(tel i, i'nin uzak ucu, tel j, j'nin uzak ucu)], en düz olan önce."""
    reach = BRIDGE_REACH * max(box[2] - box[0], box[3] - box[1])
    ends = []
    for index, wire in enumerate(wires):
        gaps = [math.hypot(max(box[0] - x, 0, x - box[2]), max(box[1] - y, 0, y - box[3])) for x, y in wire]
        near = 0 if gaps[0] <= gaps[1] else 1
        if gaps[near] <= reach < gaps[1 - near]:  # bir ucu kesişimde, öbür ucu uzakta
            (nx, ny), (fx, fy) = wire[near], wire[1 - near]
            ends.append((index, (fx, fy), math.atan2(fy - ny, fx - nx)))
    pairs = []
    for k, (i, far_i, a) in enumerate(ends):
        for j, far_j, b in ends[k + 1:]:
            bend = abs(180 - abs(math.degrees(math.remainder(a - b, 2 * math.pi))))
            if bend <= BRIDGE_MAX_BEND:
                pairs.append((bend, i, far_i, j, far_j))
    return [p[1:] for p in sorted(pairs)]


def bridge_crossings(wires, boxes):
    """Her kesişimde karşılıklı telleri tek düz tele çevirir. Girdi: teller, kesişim kutuları. Çıktı: yeni tel listesi."""
    wires = list(wires)
    for box in boxes:
        used, merged = set(), []
        for i, far_i, j, far_j in bridge_pairs(wires, box):
            if i not in used and j not in used:
                used |= {i, j}
                merged.append((far_i, far_j))
        wires = [w for k, w in enumerate(wires) if k not in used] + merged
    return wires


def to_components(detections, use_crossover=USE_CROSSOVER, dropped=None):
    """Tespitleri hazır kodun eleman biçimine çevirir: [(sınıf no, 4 köşe, (x1, y1, x2, y2))].

    Girdi: [{"sinif", "kutu"}]. Çıktı: (bileşen listesi, her bileşenin tespit listesindeki sırası).
    Eksen hizalı kutu 4 köşeli çokgen olarak verilir (hazır kod döndürülmüş kutu da kabul ediyor; bizim YOLO'muz eksen hizalı).
    """
    components, origin = [], []
    dropped = duplicates(detections) if dropped is None else dropped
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


def wire_input(image_bgr, source=WIRE_INPUT, detections=None):
    """Tel çıkarıcıya verilecek gri görüntü. "ikili": Aşama 3 ikilisi (mürekkep 0, kâğıt 255), "ikili_temiz": defter çizgileri
    silinmiş ikili, "cizgi_temiz": clean_paper (tespitler gerekir; verilmezse "renkli_temiz" gibi), "renkli_temiz": aynısı, ama en koyu kanaldan ve kalem rengiyle ayıklanmış, "gri": düz gri görüntü.

    Neden ikili de var: Aşama 3'te gölge düzeltmeli eşikleme bizim katkımız; çizgili defter kâğıdında hazır eşiklemeden
    iyi olup olmadığı doğrulamada ölçülür.
    """
    if source == "cizgi_temiz" and detections:
        dark = preprocessing.darkest_channel(image_bgr)
        ink = preprocessing.clean_paper(preprocessing.binarize(dark), image_bgr, preprocessing.correct_shadow(dark),
                                        [d["kutu"] for d in detections if d["sinif"] not in NOT_PEN], [d["kutu"] for d in detections])
        return np.where(ink > 0, 0, 255).astype(np.uint8)
    colored = source in ("renkli_temiz", "cizgi_temiz")
    gray = preprocessing.darkest_channel(image_bgr) if colored else preprocessing.to_gray(image_bgr)
    if source == "gri":
        return gray
    ink = preprocessing.binarize(gray)
    if colored:
        ink = preprocessing.keep_pen_color(ink, image_bgr)
    if source != "ikili":  # defter çizgileri silinmiş ikili (çizgili kâğıt için)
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


def pin_axis(box, wires):
    """Tellerin kutuya geldiği eksen: "dikey" (üst/alt), "yatay" (sol/sağ) ya da None (belirsiz)."""
    x1, y1, x2, y2 = box
    reach, sides = PIN_REACH * max(x2 - x1, y2 - y1), set()
    for x, y in (p for wire in wires for p in wire):
        if math.hypot(max(x1 - x, 0, x - x2), max(y1 - y, 0, y - y2)) <= reach:
            gaps = {"sol": x - x1, "sag": x2 - x, "ust": y - y1, "alt": y2 - y}
            sides.add(min(gaps, key=gaps.get))  # kutunun dışına en çok taştığı (ya da en yakın) kenar
    vertical, horizontal = len(sides & {"ust", "alt"}), len(sides & {"sol", "sag"})
    return None if vertical == horizontal else "dikey" if vertical > horizontal else "yatay"


def element_axes(detections, nets):
    """İki uçlu elemanların tellerden bilinen ekseni: {tespit sırası: "yatay"/"dikey"}; belirsizler yazılmaz."""
    two_pin = PINS_ON_SHORT_EDGES | PINS_ON_LONG_EDGES | PINS_VERTICAL
    axes = {i: pin_axis(d["kutu"], nets["teller"]) for i, d in enumerate(detections) if d["sinif"] in two_pin}
    return {i: axis for i, axis in axes.items() if axis}


def fit_pin_axis(component, cls, wires):
    """Bileşenin çokgenini, hazır kod uçları tellerin geldiği eksene koyacak biçimde değiştirir (uçların yeri kutu kenarında kalır)."""
    number, polygon, box = component
    axis = pin_axis(box, wires) if cls in PINS_ON_SHORT_EDGES | PINS_ON_LONG_EDGES | PINS_VERTICAL else None
    if axis is None:
        return component
    if cls in PINS_VERTICAL:  # çokgen 90° döndürülünce "üst/alt" uçları sol/sağa gelir
        return component if axis == "dikey" else (number, polygon[1:] + polygon[:1], box)
    x1, y1, x2, y2 = box
    width, height = x2 - x1, y2 - y1
    # Uçlar kısa kenarda: eksene dik boyut kısa olmalı; uzun kenarda (kondansatör): uzun olmalı.
    factor = 1 / AXIS_MARGIN if cls in PINS_ON_SHORT_EDGES else AXIS_MARGIN
    pick = min if cls in PINS_ON_SHORT_EDGES else max
    if axis == "dikey":
        width = pick(width, height * factor)
    else:
        height = pick(height, width * factor)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    a, b, c, d = cx - width / 2, cy - height / 2, cx + width / 2, cy + height / 2
    return number, [(c, b), (a, b), (a, d), (c, d)], box


def extract_nets(image_bgr, detections, use_crossover=USE_CROSSOVER, source=WIRE_INPUT, prepared=None, bridge=BRIDGE_CROSSINGS,
                 nested=DROP_NESTED, fit_pins=FIT_PIN_AXIS, follow=FOLLOW_INK):
    """Görüntü ve tespitlerden düğümleri çıkarır.

    Çıktı: {"teller": [((x1, y1), (x2, y2))], "tel_dugum": [düğüm ya da None], "uclar": [{"eleman", "uc", "x", "y", "dugum"}], "dugumler": {no: [eleman]}, "atilan": [fazla kutuların sıraları], "saran": [bunlardan başka elemanları saranlar]}.
    "eleman" tespit listesindeki sıradır. Bir ucu hiçbir tele değmeyen eleman da listede kalır (dugum = None).
    prepared: önceden hesaplanmış wire_input çıktısı (aynı görüntüde birçok ayar denenirken eşikleme tekrarlanmasın diye).
    bridge: kesişen telleri birleştir (bridge_crossings); nested: iç içe kutuları ayıkla; fit_pins: uç eksenini
    tellerden belirle (fit_pin_axis); follow: aynı mürekkep üzerindeki düğümleri birleştir (follow_ink). Ölçümde ayrı ayrı kapatılabilsin diye ayar.
    """
    from wire_detection.benchmark.join_eval_134 import detect_wires
    from wire_detection.core.join_strategies import make_pins, make_pins_junction_aware, run_strategy
    dropped = duplicates(detections, nested)
    components, origin = to_components(detections, use_crossover, dropped)
    gray = erase_texts(prepared if prepared is not None else wire_input(image_bgr, source, detections), detections)
    wires = detect_wires(gray, to_components(detections, True, dropped)[0] if bridge else components)
    if DROP_ISLANDS and source != "gri":
        wires = drop_islands(wires, gray < 128, detections)
    if DROP_VOLTAGE_ARROWS and source != "gri":
        wires = drop_voltage_arrows(wires, gray < 128, detections)
    if bridge and not use_crossover:
        wires = bridge_crossings(wires, [d["kutu"] for d in detections if d["sinif"] == "crossover"])
    if fit_pins:
        components = [fit_pin_axis(c, detections[i]["sinif"], wires) for c, i in zip(components, origin)]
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
    result = {"teller": wires, "tel_dugum": [wire_node.get(i) for i in range(len(wires))], "uclar": ends,
              "dugumler": {k: sorted(v) for k, v in nodes.items()}, "atilan": sorted(dropped),
              "saran": sorted(dropped & containers(detections, set()))}
    return follow_ink(gray < 128, detections, result) if follow and source != "gri" else result


def ink_blobs(ink, detections, dropped):
    """Eleman kutuları silinmiş mürekkebin bağlantılı bileşen etiketleri (0 = zemin). Birleşim noktası ve açık uç silinmez: telin parçası."""
    mask = ink.astype(np.uint8)
    for i, det in enumerate(detections):
        if det["sinif"] in ("junction", "terminal") or i in dropped:
            continue
        x1, y1, x2, y2 = (max(0, int(round(v))) for v in det["kutu"])
        mask[y1:y2 + 1, x1:x2 + 1] = 0
    return cv2.connectedComponents(mask, connectivity=8)[1]


def wire_blobs(labels, wire):
    """Telin üzerinde durduğu mürekkep öbekleri: {öbek: nokta sayısı} (en az FOLLOW_MIN_HITS nokta)."""
    (x1, y1), (x2, y2) = wire
    hits = {}
    for t in np.linspace(0.1, 0.9, FOLLOW_SAMPLES):  # uçlar hariç: orada komşu telin mürekkebi de var
        x, y, r = int(x1 + (x2 - x1) * t), int(y1 + (y2 - y1) * t), FOLLOW_RADIUS_PX
        window = labels[max(0, y - r):y + r + 1, max(0, x - r):x + r + 1]
        window = window[window > 0]
        if window.size:
            blob = int(np.bincount(window).argmax())
            hits[blob] = hits.get(blob, 0) + 1
    return {blob: n for blob, n in hits.items() if n >= FOLLOW_MIN_HITS}


def follow_ink(ink, detections, result):
    """Telleri aynı kesintisiz mürekkep üzerinde duran düğümleri birleştirir (katman 1, bağlantılı bileşen). Çıktı: güncel result.

    İki uçlu bir elemanın iki ucunu aynı düğüme getirecek (kısa devre) birleştirme yapılmaz: o mürekkep büyük olasılıkla silinmemiş
    bir defter çizgisi ya da işaretlenmemiş bir kesişimdir.
    """
    labels, votes = ink_blobs(ink, detections, set(result["atilan"])), {}
    for wire, node in zip(result["teller"], result["tel_dugum"]):
        if node is not None:
            for blob, hits in wire_blobs(labels, wire).items():
                votes.setdefault(blob, []).append((-hits * math.dist(*wire), node))
    root = {node: node for node in [*result["dugumler"], *(n for n in result["tel_dugum"] if n is not None)]}
    two_pin, ends = PINS_ON_SHORT_EDGES | PINS_ON_LONG_EDGES | PINS_VERTICAL, {}
    for end in result["uclar"]:
        if end["dugum"] is not None and detections[end["eleman"]]["sinif"] in two_pin:
            ends.setdefault(end["eleman"], set()).add(end["dugum"])
    for members in votes.values():
        members = [node for _, node in sorted(members)]  # en uzun telin düğümü öbeğin temsilcisi
        for node in members[1:]:
            a, b = root[members[0]], root[node]
            if a != b and not any({root[n] for n in pair} == {a, b} for pair in ends.values()):
                root = {k: a if v == b else v for k, v in root.items()}
    nodes = {}
    for node, group in result["dugumler"].items():
        nodes.setdefault(root[node], set()).update(group)
    return {**result, "tel_dugum": [None if n is None else root[n] for n in result["tel_dugum"]],
            "uclar": [{**e, "dugum": None if e["dugum"] is None else root[e["dugum"]]} for e in result["uclar"]],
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
