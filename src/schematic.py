"""Temiz şema: çıkarılan devreyi, elemanlar fotoğraftaki yerlerinde kalacak biçimde standart sembollerle yeniden çizer.

Neden: SPICE metni konum taşımaz; başka programlar devreyi kendi düzeniyle çizince orijinalle karşılaştırmak zorlaşıyor.
Adımlar: (1) nesneler (eleman, birleşim, tel köşesi) ve uç konumları, (2) eğri çizilmiş teller yatay/dikey olacak biçimde
konumların en küçük karelerle düzeltilmesi, (3) çizim. Çizim netlistle aynı düğümleri gösterir: telin geometrisi eksikse
aynı düğümün kopuk parçaları arasına bağlantı eklenir.
"""
import math
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src import netlist, roles, supply, symbols, wires

UNIT_PX = 110            # Sembol boyunun çıktıdaki karşılığı (piksel). Neden: yazılar ve uçlar telefon ekranında da okunuyor.
MAX_SIDE_PX = 2400       # Çıktının en büyük kenarı; büyük şemalarda sembol boyu buna göre küçülür.
OVERSAMPLE = 2           # Kenar yumuşatma: bu kat büyük çizilip küçültülür (PIL çizgileri yumuşatmıyor).
LINE_PX, DOT_PX = 3, 6   # Çizgi kalınlığı ve birleşim noktası yarıçapı.
MARGIN = 0.9             # Çizimin çevresindeki boşluk (sembol boyu).
FONT_SIZE = 0.17         # Yazı boyu (sembol boyunun oranı).
# Tel ucu bu uzaklıktaki (sembol boyunun oranı) aynı düğümdeki nesneye bağlanır; daha uzaktaysa serbest köşedir.
SNAP_REACH = 0.5
CORNER_MERGE = 0.3       # Bu kadar yakın serbest köşeler tek köşe sayılır.
# Tel yataydan/dikeyden en çok bu kadar sapıyorsa düzeltilir (derece). Neden 30: eğik çekilmiş C77 çiziminde sapma ~17°.
STRAIGHT_DEG = 30
KEEP_WEIGHT = 3.0        # Telin kendi yönündeki boyunu koruma ağırlığı; hizalama elemanı telin öbür yanına atmasın diye.
MIN_WIRE = 0.15          # Düzeltmeden sonra tel en az bu kadar uzun kalsın (sembol boyu).
ALIGN_WEIGHT = 30.0      # Hizalama denklemlerinin, "yerinde kal" denklemlerine göre ağırlığı.
MIN_UNIT_RATIO = 0.02    # Eleman hiç yoksa sembol boyu için görüntü kenarının oranı.
INK, WIRE, VALUE, MUTED = (20, 20, 20), (31, 90, 190), (120, 60, 0), (130, 130, 130)
POINT_CLASSES = {"junction", "terminal", "crossover"}  # sembolü olmayan, tek noktalı nesneler


def unit_size(detections, keep, image_size):
    """Sembol boyu (özgün piksel): çizilecek elemanların ortanca uzun kenarı."""
    sides = [max(d["kutu"][2] - d["kutu"][0], d["kutu"][3] - d["kutu"][1]) for i, d in enumerate(detections)
             if i in keep and d["sinif"] not in POINT_CLASSES]
    return float(np.median(sides)) if sides else MIN_UNIT_RATIO * max(image_size)


def axis_direction(vector):
    """Vektörün en yakın ana yönü: (±1, 0) ya da (0, ±1)."""
    x, y = vector
    return (float(np.sign(x)) or 1.0, 0.0) if abs(x) >= abs(y) else (0.0, float(np.sign(y)))


def pin_matrix(to_first, side):
    """Temel duruşu (birinci uç solda) çizimdeki duruşa çeviren 2x2 matris.

    to_first: birinci ucun merkeze göre ana yönü. side: temel duruşta altta olan ucun merkeze göre yönü (ayna için) ya da None.
    """
    ax, ay = -to_first[0], -to_first[1]
    bx, by = -ay, ax
    if side is not None and side[0] * bx + side[1] * by < 0:
        bx, by = -bx, -by
    return np.array([[ax, bx], [ay, by]])


def element_pins(index, det, nets, role_map):
    """Elemanın sembol matrisi ve uçları: (matris, [(düğüm, birim konum)]). Sembolü olmayan sınıfta matris None."""
    cls, box = det["sinif"], det["kutu"]
    touch = roles.attachment_points(nets, index, box)
    cx, cy = roles.center(box)
    vec = {n: np.array([x - cx, y - cy]) for n, (x, y) in touch.items()}
    if cls not in symbols.SYMBOLS:
        return None, [(n, None) for n in touch]
    pins = symbols.SYMBOLS[cls][1]
    nodes = {role: node for role, (node, _) in role_map.items()}
    if isinstance(pins, dict):
        first = "cikis" if cls == "operational_amplifier" else "baz"
        low, high = ("arti", "eksi") if first == "cikis" else ("emetor", "kollektor")
        lead = vec.get(nodes.get(first), np.array([1.0 if first == "cikis" else -1.0, 0.0]))
        lead = -lead if first == "cikis" else lead  # op-amp'ta girişler birinci yandadır
        side = vec[nodes[low]] - vec[nodes[high]] if nodes.get(low) in vec and nodes.get(high) in vec else None
        matrix = pin_matrix(axis_direction(lead), side)
        return matrix, [(nodes[r], matrix @ np.array(p)) for r, p in pins.items() if r in nodes]  # sıra: build_objects "roller"
    order = list(nodes.values())
    if len(order) >= 2 and order[0] in vec and order[1] in vec:
        lead = vec[order[0]] - vec[order[1]]
    elif order and order[0] in vec:
        lead = vec[order[0]]
    else:
        lead = np.array([box[0] - box[2], 0.0]) if box[2] - box[0] >= box[3] - box[1] else np.array([0.0, box[1] - box[3]])
    axis = wires.pin_axis(box, nets["teller"])
    if axis and len(order) >= 2:  # uçlar tellerin geldiği eksende
        lead = np.array([lead[0] or -1.0, 0.0]) if axis == "yatay" else np.array([0.0, lead[1] or -1.0])
    matrix = pin_matrix(axis_direction(lead), None)
    return matrix, [(node, matrix @ np.array(p)) for node, p in zip(order, pins)]


def drawn_wires(nets):
    """Çizimde gerçekten bulunan teller: [(tel, düğüm)]. Elle eklenen bağlantılar hariç.

    Neden hariç: uçtan uca çapraz çizgi oluyorlardı; connect_parts aynı düğümün parçalarını zaten en yakın yerden bağlıyor.
    """
    pairs = list(zip(nets["teller"], nets["tel_dugum"]))
    return pairs[:len(pairs) - nets.get("elle_tel", 0)]


def tilt_matrix(nets):
    """Çizimin genel eğimini geri alan 2x2 dönme matrisi. Eğim: tellerin yataya/dikeye göre açısının boyla ağırlıklı ortancası."""
    angles, lengths = [], []
    for ((x1, y1), (x2, y2)), _ in drawn_wires(nets):
        angles.append((math.degrees(math.atan2(y2 - y1, x2 - x1)) + 45) % 90 - 45)
        lengths.append(math.hypot(x2 - x1, y2 - y1))
    if not angles:
        return np.eye(2)
    order = np.argsort(angles)
    total = np.cumsum(np.array(lengths)[order])
    tilt = math.radians(angles[order[int(np.searchsorted(total, total[-1] / 2))]])
    return np.array([[math.cos(tilt), math.sin(tilt)], [-math.sin(tilt), math.cos(tilt)]])


def build_objects(detections, nets, role_map, unit, level):
    """Çizilecek nesneler (level: tilt_matrix): {sıra: {"sinif", "xy", "matris", "uclar": [(düğüm, birim konum)], "kutu"}}; konumlar sembol boyu biriminde."""
    skip, objects = set(nets.get("atilan", ())) | netlist.unwired_elements(detections, nets), {}
    members = {m for group in nets["dugumler"].values() for m in group}
    for i, det in enumerate(detections):
        if i in skip or i not in members or det["sinif"] == "text":
            continue
        x1, y1, x2, y2 = (v / unit for v in det["kutu"])
        center = np.array([(x1 + x2) / 2, (y1 + y2) / 2])
        obj = {"sinif": det["sinif"], "xy": level @ center, "matris": None, "yari": np.array([x2 - x1, y2 - y1]) / 2}
        if det["sinif"] in POINT_CLASSES | {"gnd"}:
            obj["uclar"] = [(n, np.zeros(2)) for n, group in nets["dugumler"].items() if i in group]
        else:
            obj["matris"], pins = element_pins(i, det, nets, role_map.get(i, {}))
            if isinstance(symbols.SYMBOLS.get(det["sinif"], (0, 0))[1], dict):
                obj["roller"] = [r for r in symbols.SYMBOLS[det["sinif"]][1] if r in role_map.get(i, {})]
            touch = roles.attachment_points(nets, i, det["kutu"])
            obj["uclar"] = [(n, p if p is not None else np.clip(np.array(touch[n]) / unit - center, -obj["yari"], obj["yari"])) for n, p in pins]
        objects[i] = obj
    return objects


def attach_end(point, node, objects, corners):
    """Tel ucunu nesne ucuna ya da serbest köşeye bağlar. Çıktı: (nesne anahtarı, uç sırası)."""
    best, best_distance = None, SNAP_REACH
    for key, obj in objects.items():
        for k, (pin_node, offset) in enumerate(obj["uclar"]):
            if pin_node != node:
                continue
            gap = np.maximum(np.abs(point - obj["xy"]) - obj["yari"], 0)
            # Aynı nesnede aynı düğümde iki uç varsa yakın olan seçilsin diye uca uzaklık küçük ağırlıkla eklenir.
            distance = float(np.hypot(*gap)) + 0.05 * float(np.hypot(*(point - obj["xy"] - offset)))
            if distance < best_distance:
                best, best_distance = (key, k), distance
    if best:
        return best
    for key, obj in corners.items():
        if obj["uclar"][0][0] == node and np.hypot(*(point - obj["xy"])) <= CORNER_MERGE:
            return key, 0
    key = f"kose{len(corners)}"
    corners[key] = {"sinif": "kose", "xy": point, "matris": None, "yari": np.zeros(2), "uclar": [(node, np.zeros(2))]}
    return key, 0


def build_links(nets, objects, unit, level):
    """Teller → [(nesne, uç, nesne, uç, eksen)]; eksen "yatay", "dikey" ya da None (çapraz). Köşeler objects'e eklenir."""
    links, corners = [], {}
    for wire, node in drawn_wires(nets):
        if node is None:
            continue
        p, q = (level @ np.array(end, float) / unit for end in wire)
        a, b = attach_end(p, node, objects, corners), attach_end(q, node, objects, corners)
        if a[0] == b[0]:
            continue
        angle = math.degrees(math.atan2(abs(q[1] - p[1]), abs(q[0] - p[0])))
        links.append((*a, *b, "yatay" if angle <= STRAIGHT_DEG else "dikey" if angle >= 90 - STRAIGHT_DEG else None))
    objects.update(corners)
    return links


def connect_parts(objects, links):
    """Aynı düğümün çizimde kopuk kalan parçalarını en yakın uçlarından bağlar: çizim netlistle aynı bağlantıları göstersin."""
    group = {(key, k): (key, k) for key, obj in objects.items() for k in range(len(obj["uclar"]))}

    def root(pin):
        """Ucun öbek temsilcisi (birleşim-bul)."""
        while group[pin] != pin:
            pin = group[pin]
        return pin
    for a, i, b, j, _ in links:
        group[root((a, i))] = root((b, j))
    place = {pin: objects[pin[0]]["xy"] + objects[pin[0]]["uclar"][pin[1]][1] for pin in group}
    node_of = {pin: objects[pin[0]]["uclar"][pin[1]][0] for pin in group}
    pairs = sorted(((float(np.hypot(*(place[p] - place[q]))), str(p), str(q), p, q) for p in group for q in group
                    if str(p) < str(q) and node_of[p] == node_of[q]), key=lambda item: item[:3])
    extra = []
    for *_, p, q in pairs:
        if root(p) != root(q):
            group[root(p)] = root(q)
            extra.append((*p, *q, None))
    return extra


def straighten(objects, links):
    """Yatay/dikey tellerin iki ucunu hizalar (en küçük kareler); nesneler yerinden olabildiğince az oynar. objects güncellenir."""
    keys = list(objects)
    index = {key: n for n, key in enumerate(keys)}
    start = {key: obj["xy"].copy() for key, obj in objects.items()}
    for axis, name in ((0, "dikey"), (1, "yatay")):
        rows, target = [np.eye(len(keys))], [np.array([objects[k]["xy"][axis] for k in keys])]
        for a, i, b, j, kind in links:
            if kind is None:
                continue
            offset = objects[b]["uclar"][j][1][axis] - objects[a]["uclar"][i][1][axis]
            length, weight = 0.0, ALIGN_WEIGHT
            if kind != name:  # telin kendi yönü: yön korunur, boy en az MIN_WIRE
                side = np.sign(start[a][axis] - start[b][axis]) or 1.0
                length, weight = side * max(side * (start[a][axis] - start[b][axis] - offset), MIN_WIRE), KEEP_WEIGHT
            row = np.zeros(len(keys))
            row[index[a]], row[index[b]] = weight, -weight
            rows.append(row[None])
            target.append(np.array([weight * (offset + length)]))
        solved = np.linalg.lstsq(np.vstack(rows), np.concatenate(target), rcond=None)[0]
        for key, value in zip(keys, solved):
            xy = objects[key]["xy"].copy()
            xy[axis] = value
            objects[key]["xy"] = xy


def wire_path(p, q, kind):
    """Telin çizim yolu: hizalıysa düz, küçük kayma kaldıysa tek basamaklı, çaprazsa düz çizgi."""
    if kind == "yatay":
        middle = (p[0] + q[0]) / 2
        return [p, (middle, p[1]), (middle, q[1]), q]
    if kind == "dikey":
        middle = (p[1] + q[1]) / 2
        return [p, (p[0], middle), (q[0], middle), q]
    return [p, q]


class Canvas:
    """Sembol birimiyle çizilen görüntü. Neden sınıf: ölçek, kaydırma ve yazı tipi her çizim çağrısında taşınmasın."""

    def __init__(self, low, high):
        """low, high: çizim alanının köşeleri (sembol birimi)."""
        size = high - low
        self.scale = min(UNIT_PX, MAX_SIDE_PX / max(size)) * OVERSAMPLE
        self.low = low
        self.image = Image.new("RGB", tuple(int(v) for v in np.ceil(size * self.scale)), "white")
        self.draw = ImageDraw.Draw(self.image)
        import matplotlib  # Neden: Ω ve µ içeren DejaVu yazı tipi bu pakette geliyor, ayrıca kurulum gerekmiyor.
        path = os.path.join(matplotlib.get_data_path(), "fonts", "ttf", "DejaVuSans.ttf")
        self.font = ImageFont.truetype(path, max(8, int(FONT_SIZE * self.scale)))

    def px(self, point):
        """Sembol biriminden piksele."""
        return tuple(float(v) for v in (np.asarray(point) - self.low) * self.scale)

    def polyline(self, points, color):
        """Yuvarlak birleşimli kırık çizgi."""
        self.draw.line([self.px(p) for p in points], fill=color, width=LINE_PX * OVERSAMPLE, joint="curve")

    def disc(self, center, radius_px, fill, outline=None):
        """Piksel yarıçaplı daire."""
        x, y = self.px(center)
        r = radius_px * OVERSAMPLE
        self.draw.ellipse([x - r, y - r, x + r, y + r], fill=fill, outline=outline, width=LINE_PX * OVERSAMPLE)

    def shapes(self, items, center, matrix):
        """Sembol şekillerini verilen yer ve duruşta çizer."""
        for kind, data, *rest in items:
            if kind == "daire":
                self.disc(center + matrix @ np.array(data), rest[0] * self.scale / OVERSAMPLE, None, INK)
                continue
            points = [center + matrix @ np.array(p) for p in data]
            if kind == "dolgu":
                self.draw.polygon([self.px(p) for p in points], fill=INK)
            else:
                self.polyline(points, INK)

    def text(self, point, value, color, anchor):
        """Yazı; anchor PIL biçiminde ("lm": sol orta, "mb": alt orta)."""
        self.draw.text(self.px(point), value, fill=color, font=self.font, anchor=anchor)

    def result(self):
        """Yumuşatılmış (küçültülmüş) görüntü, RGB dizi."""
        w, h = self.image.size
        return np.asarray(self.image.resize((max(1, w // OVERSAMPLE), max(1, h // OVERSAMPLE)), Image.LANCZOS))


def element_caption(element):
    """Elemanın şemadaki yazısı: (ad, değer). Okunamayan değer "?" ile gösterilir, uydurulmuş sayı yazılmaz."""
    if element.get("deger_kaynagi") == "varsayilan":
        return element["ad"], "?"
    return element["ad"], element.get("deger") or ""


def draw_element(canvas, obj, element, cls):
    """Elemanı ve yazısını çizer; sembolü olmayan sınıf (entegre vb.) adı içinde yazan dikdörtgendir."""
    xy = obj["xy"]
    if obj["matris"] is None:
        (x, y), (w, h) = xy, obj["yari"]
        canvas.polyline([(x - w, y - h), (x + w, y - h), (x + w, y + h), (x - w, y + h), (x - w, y - h)], INK)
        canvas.text(xy, element["ad"] if element else {"integrated_circuit": "IC", "logic_gate": "&"}.get(cls, "?"), INK, "mm")
        return
    shapes = symbols.PNP_SHAPES if element and "QPNP" in element.get("satir", "") else symbols.SYMBOLS[cls][0]
    canvas.shapes(shapes, xy, obj["matris"])
    name, value = element_caption(element) if element else ("", "")
    horizontal = abs(obj["matris"][0, 0]) > 0.5 and cls in symbols.SYMBOLS and not isinstance(symbols.SYMBOLS[cls][1], dict)
    if horizontal:
        canvas.text(xy + (0, -0.26), f"{name} {value}".strip(), INK, "mb")
    else:
        canvas.text(xy + (0.28, -0.1), name, INK, "lm")
        canvas.text(xy + (0.28, 0.1), value, VALUE, "lm")


def draw_points(canvas, objects, links, labels):
    """Birleşim noktaları (üç ya da daha çok tel), açık uçlar ve besleme yazıları."""
    degree = {}
    for a, i, b, j, _ in links:
        for key in (a, b):
            degree[key] = degree.get(key, 0) + 1
    for key, obj in objects.items():
        if obj["sinif"] in ("junction", "kose", "crossover") and degree.get(key, 0) >= 3:
            canvas.disc(obj["xy"], DOT_PX, WIRE)
        elif obj["sinif"] == "terminal":
            canvas.disc(obj["xy"], DOT_PX, "white", WIRE)
            if key in labels:
                canvas.text(obj["xy"] + (0, -0.12), labels[key], MUTED, "mb")


def supply_labels(detections, nets, texts):
    """Açık uçların yanına yazılacak besleme yazıları: {açık uç sırası: "+12V"}."""
    return {i: info["yazi"] for i, info in supply.terminal_supplies(detections, nets, texts).items()}


def layout(detections, nets, role_map, image_size):
    """Nesnelerin düzeltilmiş konumları ve aralarındaki teller: (nesneler, bağlantılar). Çizim ve falstad çıktısı aynı yerleşimi kullanır."""
    members = {m for group in nets["dugumler"].values() for m in group} - set(nets.get("atilan", ()))
    unit = unit_size(detections, members, image_size)
    level = tilt_matrix(nets)
    objects = build_objects(detections, nets, role_map, unit, level)
    if not objects:
        return {}, []
    links = build_links(nets, objects, unit, level)
    links += connect_parts(objects, links)
    straighten(objects, links)
    return objects, links


def render(objects, links, elements, labels):
    """Temiz şemayı çizer. Çıktı: RGB dizi ya da çizilecek eleman yoksa None.

    Girdi: layout çıktısı, netlist.build'in "elemanlar"ı, supply_labels çıktısı.
    """
    if not objects:
        return None
    corners = np.array([obj["xy"] + s * np.maximum(obj["yari"], 0.5) for obj in objects.values() for s in (-1, 1)])
    canvas = Canvas(corners.min(axis=0) - MARGIN, corners.max(axis=0) + MARGIN)
    for a, i, b, j, kind in links:
        p, q = (objects[k]["xy"] + objects[k]["uclar"][n][1] for k, n in ((a, i), (b, j)))
        canvas.polyline(wire_path(p, q, kind), WIRE)
    by_index = {e["no"]: e for e in elements}
    for key, obj in objects.items():
        if obj["sinif"] == "gnd":
            canvas.shapes(symbols.ground(), obj["xy"], np.eye(2))
        elif obj["sinif"] not in POINT_CLASSES | {"kose"}:
            draw_element(canvas, obj, by_index.get(key), obj["sinif"])
    draw_points(canvas, objects, links, labels)
    return canvas.result()
