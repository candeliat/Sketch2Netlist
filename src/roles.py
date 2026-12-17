"""Aşama 7 — Uç rolleri (katman 1: bizim kurallarımız ve klasik görüntü işleme).

Hazır tel kodunun uç adları (pin0, pin1...) sabit konumlardır, rol taşımaz. Burada her düğümün elemana gerçekte nereden
değdiğine (o düğümün tellerinden kutuya en yakın uç) bakılır ve yön modelinin açısıyla rol verilir.
Her rol, nasıl bulunduğunu da taşır ("yon", "ok", "isaret", "varsayilan"): raporda ölçülenle varsayılan ayrılsın diye.
MLEE-LTSPICE'tan yalnız fikir alındı (baz çubuğu, emetör oku, +/− işareti); kod yazılmadı, alınmadı.
"""
import math

import cv2
import numpy as np

from src import orientation, wires

TWO_TERMINAL_ROLES = {"diode": ("anot", "katot"), "diode.light_emitting": ("anot", "katot"),
                      "capacitor.polarized": ("arti", "eksi"), "voltage.dc": ("arti", "eksi"),
                      "voltage.battery": ("arti", "eksi"), "voltage.ac": ("arti", "eksi")}
CURRENT_SOURCES = {"current.dc", "current.ac"}  # Uçları: "giren" (okun kuyruğu), "cikan" (okun ucu).
# Akım kaynağının oku, dairenin içinde ona değmeyen mürekkep parçasıdır: kutu kenarına bu orandan (kutu boyunun) yakın parça daire sayılır.
SOURCE_RIM = 0.08
SOURCE_ARROW_MIN = 0.2   # Okun en küçük boyu (kutu boyunun oranı); altı leke sayılır.
SOURCE_CENTER = 0.1      # Ok kutusu dairenin merkezine en çok bu kadar uzak olabilir. Neden: kopuk çizilmiş dairenin yayı da ayrı bir parça oluyor.
# Ok başı ölçümü: merkez-uç doğrusunun DIŞ yarısında (orta noktadan uca) bu genişlikte (kutu kısa kenarının oranı) şerit.
# Neden dış yarı: iç yarıda baz çubuğu iki uca da aynı mürekkebi ekliyor ve farkı siliyor (d23_C271 TIP32C: tam şeritte
# oran 1,13, dış yarıda 2,0; ok olan uç doğru bulundu).
ARROW_BAND_RATIO = 0.25
# Emetör, ok puanı diğer uçtan en az bu kat büyükse "ok" yöntemiyle seçilir; değilse temel duruş varsayılır.
# Neden 1,2: dolu ok başı şeritteki mürekkebi belirgin artırır; %20'den küçük farklar çizim gürültüsü sayıldı.
ARROW_MIN_RATIO = 1.2
# "+" işareti araması: giriş ucunun hizasında, elemanın içine doğru bu aralıkta (kutu genişliğinin oranı) pencere.
SIGN_WINDOW = (0.08, 0.40)
# Dikey çizgi sayılması için en az uzunluk (pencere yüksekliğinin oranı). Neden: "+"nın dikey kolu, "−"de yok.
SIGN_MIN_VERTICAL = 0.25
# Pil plakası: uçlara dik en uzun kesintisiz mürekkep, kutu boyunun en az bu oranı. Neden 0,25: tel ve leke bundan kısa kalır.
PLATE_MIN_RATIO = 0.25
# Uçtaki iki plakadan uzunu + ucudur; oran bundan küçükse karar verilmez, yön modeline bırakılır. Neden 1,15: elle çizimde eşit
# çizilmek istenen çizgilerde görülen fark kadar. Yerel denemede (8 pil, kaydırılmış kutularla 48 ölçüm) hepsi doğru.
PLATE_MIN_DIFFERENCE = 1.15


def center(box):
    """Kutunun merkezi."""
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


def point_box_distance(point, box):
    """Noktanın kutuya uzaklığı (içindeyse 0)."""
    dx = max(box[0] - point[0], 0, point[0] - box[2])
    dy = max(box[1] - point[1], 0, point[1] - box[3])
    return math.hypot(dx, dy)


def attachment_points(nets, element, box):
    """Elemanın bağlı olduğu her düğüm için temas noktası: {düğüm: (x, y)}.

    Temas noktası, o düğümün tellerinin kutuya en yakın ucu; tel yoksa ya da uç elle düzeltildiyse hazır kodun uç konumu.
    """
    points = {}
    for end in nets["uclar"]:
        if end["eleman"] != element or end["dugum"] is None:
            continue
        node = end["dugum"]
        ends = [] if end.get("elle") else [p for wire, wnode in zip(nets["teller"], nets["tel_dugum"]) if wnode == node for p in wire]
        best = min(ends, key=lambda p: point_box_distance(p, box), default=(end["x"], end["y"]))
        points.setdefault(node, (float(best[0]), float(best[1])))
    return points


def facing(points, box, direction):
    """Düğümleri, temas noktasının merkezden verilen yöne ne kadar baktığına göre sıralar (en çok bakan önce)."""
    cx, cy = center(box)

    def score(item):
        """Ucun istenen yöne yakınlığı: merkezden uca birim vektörle yönün iç çarpımı."""
        x, y = item[1]
        norm = math.hypot(x - cx, y - cy) or 1.0
        return ((x - cx) * direction[0] + (y - cy) * direction[1]) / norm
    return [node for node, _ in sorted(points.items(), key=score, reverse=True)]


def two_terminal_roles(cls, points, box, angle):
    """Kutuplu iki uçlu eleman: {rol: (düğüm, yöntem)}. Birinci uç (anot/+) yön modelinin gösterdiği yandaki düğüm."""
    first, second = TWO_TERMINAL_ROLES[cls]
    method = "yon" if angle is not None else "varsayilan"
    order = facing(points, box, orientation.first_direction(angle if angle is not None else 0))
    roles = {}
    if order:
        roles[first] = (order[0], method)
    if len(order) > 1:
        roles[second] = (order[-1], method)
    return roles


def arrow_vector(ink, box, upright):
    """Akım kaynağının içindeki okun yönü (birim vektör, y aşağı); bulunamaz ya da belirsizse None. upright: uçlar dikey eksende mi?

    Ok, daireye değmeyen en uzun mürekkep parçasıdır; uç eksenindeki iki üçte birlerden yana çok açılanı ok başıdır.
    Neden kendi boyuna göre: ok çoğu çizimde dairenin ortasında değil; daireyi ikiye bölüp mürekkep saymak yanılıyordu.
    """
    x1, y1, x2, y2 = (max(0, int(v)) for v in box)
    window = ink[y1:y2, x1:x2].astype(np.uint8)
    if window.size == 0:
        return None
    (h, w), (_, marks, stats, _) = window.shape, cv2.connectedComponentsWithStats(window, connectivity=8)
    best, size = None, SOURCE_ARROW_MIN * max(h, w)
    for k, (x, y, bw, bh, _) in enumerate(stats[1:], 1):
        inside = min(x / w, y / h, (w - x - bw) / w, (h - y - bh) / h) >= SOURCE_RIM
        central = max(abs(x + bw / 2 - w / 2) - bw / 2, abs(y + bh / 2 - h / 2) - bh / 2) <= SOURCE_CENTER * max(h, w)
        if inside and central and max(bw, bh) > size:
            best, size = k, max(bw, bh)
    if best is None:
        return None
    ys, xs = np.nonzero(marks == best)
    along, across = (ys, xs) if upright else (xs, ys)
    third = np.ptp(along) / 3
    first, second = np.ptp(across[along <= along.min() + third]) + 1, np.ptp(across[along >= along.max() - third]) + 1
    if max(first, second) < ARROW_MIN_RATIO * min(first, second):
        return None
    sign = -1 if first > second else 1
    return (0, sign) if upright else (sign, 0)


def current_source_roles(points, box, ink):
    """Akım kaynağı: {"giren": okun kuyruğu yanındaki düğüm, "cikan": okun ucundaki}. Ok bulunamazsa varsayılan: yukarı bakar."""
    (xa, ya), (xb, yb) = [*points.values(), center(box), center(box)][:2]  # Neden uçlardan: kanatları geniş okun eni boyunu geçebiliyor.
    vector = arrow_vector(ink, box, abs(ya - yb) >= abs(xa - xb)) if ink is not None else None
    order, method = facing(points, box, vector or (0, -1)), "ok" if vector else "varsayilan"
    if len(order) < 2:
        return {"cikan": (order[0], method)} if order else {}
    return {"giren": (order[-1], method), "cikan": (order[0], method)}


def longest_run(column):
    """Sütundaki en uzun kesintisiz mürekkep (piksel)."""
    edges = np.flatnonzero(np.diff(np.concatenate(([0], column.astype(np.int8), [0]))))
    return int((edges[1::2] - edges[::2]).max()) if edges.size else 0


def battery_angle(ink, box, axis):
    """Pilin açısı: uçtaki iki plakadan uzunu + ucudur (standart sembol kuralı). Plakalar bulunamaz ya da boyları yakınsa None.

    Neden: yön modeli kutu birkaç piksel kayınca kararsız kalabiliyor (C302'de 0,56 güvenle ters seçti); plaka boyu doğrudan ölçülür.
    """
    x1, y1, x2, y2 = (max(0, int(v)) for v in box)
    window = ink[y1:y2, x1:x2] if axis == "yatay" else ink[y1:y2, x1:x2].T
    if window.size == 0:
        return None
    lengths = [longest_run(window[:, k]) for k in range(window.shape[1])]
    plates, previous = [], 0
    for length in lengths:
        tall = length > PLATE_MIN_RATIO * window.shape[0]
        if tall and not previous:
            plates.append(length)
        elif tall:
            plates[-1] = max(plates[-1], length)
        previous = tall
    if len(plates) < 2 or max(plates[0], plates[-1]) < PLATE_MIN_DIFFERENCE * min(plates[0], plates[-1]):
        return None
    first = plates[0] > plates[-1]  # + solda (yatay) ya da üstte (dikey)
    return (0 if first else 180) if axis == "yatay" else (270 if first else 90)


def element_angles(model, image_bgr, detections, nets, ink):
    """Elemanların açıları: {sıra: (açı, güven)}. Yön modeli (eksen tellerden bilinirse o eksende) + pillerde plaka ölçümü."""
    axes = wires.element_axes(detections, nets)
    angles = orientation.predict_angles(model, image_bgr, detections, axes) if model is not None else {}
    for i, axis in axes.items():
        measured = battery_angle(ink, detections[i]["kutu"], axis) if detections[i]["sinif"] == "voltage.battery" else None
        if measured is not None:
            angles[i] = (measured, 1.0)
    return angles


def band_ink(ink, start, end, width):
    """İki nokta arasındaki doğrunun çevresinde, verilen genişlikteki şeritteki mürekkep piksel sayısı."""
    band = np.zeros(ink.shape, np.uint8)
    cv2.line(band, tuple(int(v) for v in start), tuple(int(v) for v in end), 1, max(1, int(width)))
    return int(((band > 0) & ink).sum())


def rotate_vector(vector, angle):
    """Görüntü koordinatlarında (y aşağı) vektörü saat yönünün tersine döndürür."""
    theta = math.radians(angle)
    x, y = vector
    return x * math.cos(theta) + y * math.sin(theta), -x * math.sin(theta) + y * math.cos(theta)


def transistor_roles(points, box, angle, ink):
    """Transistör: baz yön modelinden; emetör ok başından (daha çok mürekkep), belirsizse temel duruş (emetör sağ alt)."""
    angle_used = angle if angle is not None else 0
    order = facing(points, box, orientation.first_direction(angle_used))
    method = "yon" if angle is not None else "varsayilan"
    if len(order) < 3:
        return {"baz": (order[0], method)} if order else {}
    base, rest = order[0], order[1:3]
    c = center(box)
    width = ARROW_BAND_RATIO * min(box[2] - box[0], box[3] - box[1])
    outer = {n: ((c[0] + points[n][0]) / 2, (c[1] + points[n][1]) / 2) for n in rest}
    scores = {n: band_ink(ink, outer[n], points[n], width) for n in rest} if ink is not None else {}
    low, high = sorted(rest, key=lambda n: scores.get(n, 0))
    if scores and scores[high] >= ARROW_MIN_RATIO * max(scores[low], 1):
        emitter, e_method = high, "ok"
    else:
        emitter = facing({n: points[n] for n in rest}, box, rotate_vector((1, 1), angle_used))[0]
        e_method = "varsayilan"
    collector = rest[0] if rest[1] == emitter else rest[1]
    return {"baz": (base, method), "emetor": (emitter, e_method), "kollektor": (collector, e_method)}


def has_vertical_stroke(ink, box, point, inward):
    """Giriş ucunun hizasında, elemanın içine doğru pencerede dikey çizgi ("+" işaretinin dikey kolu) var mı?"""
    w, h = box[2] - box[0], box[3] - box[1]
    near, far = SIGN_WINDOW
    cx = point[0] + inward[0] * w * (near + far) / 2
    cy = point[1] + inward[1] * h * (near + far) / 2
    half = max(2, int(min(w, h) * (far - near) / 2))
    x1, y1 = int(max(0, cx - half)), int(max(0, cy - half))
    window = ink[y1:int(cy + half), x1:int(cx + half)].astype(np.uint8)
    if window.size == 0:
        return False
    length = max(2, int(window.shape[0] * SIGN_MIN_VERTICAL))
    return bool(cv2.morphologyEx(window, cv2.MORPH_OPEN, np.ones((length, 1), np.uint8)).any())


def opamp_roles(points, box, angle, ink):
    """Op-amp: çıkış birinci uca karşı yanda; girişler birinci uç yanındaki iki düğüm; "+" dikey çizgiden, yoksa varsayılan.

    Varsayılan (temel duruşta): üstteki giriş "−", alttaki "+". Besleme uçları (üst/alt) girişlerden ayrılmaz; bilinen sınır.
    """
    angle_used = angle if angle is not None else 0
    method = "yon" if angle is not None else "varsayilan"
    inward = orientation.first_direction(angle_used)
    order = facing(points, box, inward)
    if len(order) < 3:
        return {}
    output, inputs = order[-1], order[:2]
    roles = {"cikis": (output, method)}
    inward_vec = (-inward[0], -inward[1])
    signs = {n: has_vertical_stroke(ink, box, points[n], inward_vec) for n in inputs} if ink is not None else {}
    if sum(signs.values()) == 1:
        plus = next(n for n in inputs if signs[n])
        roles["arti"], roles["eksi"] = (plus, "isaret"), (inputs[0] if inputs[1] == plus else inputs[1], "isaret")
    else:
        top = facing({n: points[n] for n in inputs}, box, rotate_vector((0, -1), angle_used))[0]
        roles["eksi"], roles["arti"] = (top, "varsayilan"), (inputs[0] if inputs[1] == top else inputs[1], "varsayilan")
    return roles


def assign_roles(detections, nets, angles, ink=None):
    """Bütün elemanlar için uç rolleri: {tespit sırası: {rol: (düğüm, yöntem)}}.

    Girdi: tespitler, wires.extract_nets çıktısı, {sıra: (açı, güven)} (orientation.predict_angles), ikili mürekkep maskesi
    (bool; ok ve işaret ölçümü için, yoksa bu ölçümler varsayılana düşer). Kutupsuz elemanlarda roller "u1", "u2"...
    """
    out = {}
    for index, det in enumerate(detections):
        points = attachment_points(nets, index, det["kutu"])
        angle = angles.get(index, (None, 0))[0]
        cls = det["sinif"]
        if cls in TWO_TERMINAL_ROLES:
            out[index] = two_terminal_roles(cls, points, det["kutu"], angle)
        elif cls in CURRENT_SOURCES:
            out[index] = current_source_roles(points, det["kutu"], ink if cls == "current.dc" else None)  # AC'de "~" ok sanılıyor
        elif cls in ("transistor.bjt", "transistor.fet"):
            out[index] = transistor_roles(points, det["kutu"], angle, ink)
        elif cls == "operational_amplifier":
            out[index] = opamp_roles(points, det["kutu"], angle, ink)
        else:
            out[index] = {f"u{k}": (node, "kutupsuz") for k, node in enumerate(sorted(points), 1)}
    return out
