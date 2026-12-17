"""Falstad (CircuitJS) çıktısı: netlistin, elemanların temiz şemadaki yerlerini de taşıyan hâli.

Neden: SPICE netlisti konum taşımaz; onu açan program devreyi kendi düzeniyle çizer ve aynı devre başka görünür. Bu biçimde her
eleman koordinatıyla yazılır, açılan çizim fotoğraftaki yerleşimi korur. Biçim metindir: her satır bir eleman, "kod x1 y1 x2 y2 ...".
Programda iki şey ancak uç noktaları aynı koordinattaysa bağlıdır; üstünden geçen tel bağlanmaz. Bu yüzden her telin iki ucu
eleman uçlarıyla aynı ızgara noktasına yazılır ve sonuç yazılmadan önce bağlantılar netlistle karşılaştırılır (connections_match).
"""
from urllib.parse import quote

import numpy as np

GRID = 16                # Programın ızgarası (piksel); uçlar bu adımın katında olmalı.
UNIT = 8 * GRID          # Sembol boyunun karşılığı. Neden 8 adım: op-amp ve transistörün sabit uç aralığı (32) sembole sığıyor.
SIDE = GRID              # Transistör ve op-amp'ın yan uçlarının eksenden uzaklığı (programda sabit).
HEADER = "$ 1 0.000005 10 50 5 43"  # Adım süresi, hız, akım hızı, gerilim aralığı: programın varsayılanları.
LINK = "https://www.falstad.com/circuit/circuitjs.html?cct="
SUPPLY_LENGTH = 2 * GRID  # Toprak ve besleme oklarının boyu.


def snap(point):
    """Sembol birimindeki noktayı ızgaraya oturtur: (x, y) tamsayı piksel."""
    return tuple(int(round(v * UNIT / GRID)) * GRID for v in point)


def side_pins(first, second, flip):
    """Transistör ya da op-amp'ın yan uçları: (a, b). Programın kuralı: yatayda a üstte, dikeyde a sağda; flip yerlerini değiştirir."""
    horizontal = first[1] == second[1]
    a, b = ((0, -SIDE), (0, SIDE)) if horizontal else ((SIDE, 0), (-SIDE, 0))
    return (b, a) if flip else (a, b)


def shifted(point, offset):
    """Noktayı kaydırır."""
    return point[0] + offset[0], point[1] + offset[1]


def two_pin_line(cls, a, b, number):
    """İki uçlu elemanın satırı. a: birinci uç (anot, +), b: ikinci uç. Programda gerilim kaynağının + ucu ikinci noktadır.

    AC akım kaynağı programda yok: None döner, yerine yazı konur (DC gibi yazmak devreyi sessizce değiştirirdi).
    """
    ab, ba = f"{a[0]} {a[1]} {b[0]} {b[1]}", f"{b[0]} {b[1]} {a[0]} {a[1]}"
    return {"resistor": f"r {ab} 0 {number}", "inductor": f"l {ab} 0 {number} 0", "capacitor.unpolarized": f"c {ab} 0 {number} 0",
            "capacitor.polarized": f"209 {ab} 0 {number} 0 0 1", "diode": f"d {ab} 2 default",
            "diode.light_emitting": f"162 {ab} 2 default-led 1 0 0 0.01", "switch": f"s {ab} 0 1 false",
            "lamp": f"181 {ab} 0 300 100 120 0.4 0.4", "current.dc": f"i {ab} 0 {number}", "voltage.dc": f"v {ba} 0 0 40 {number} 0 0 0.5",
            "voltage.battery": f"v {ba} 0 0 40 {number} 0 0 0.5", "voltage.ac": f"v {ba} 0 1 1000 {number} 0 0 0.5"}.get(cls)


def three_pin_element(cls, center, pins, pnp):
    """Transistör/op-amp satırı ve uçlarının konumları. pins: [(düğüm, birim konum)], sırası roller (symbols.SYMBOLS)."""
    opamp = cls == "operational_amplifier"
    place = {role: np.array(offset) for role, (_, offset) in pins.items()}
    lone, upper, lower = ("cikis", "eksi", "arti") if opamp else ("baz", "kollektor", "emetor")
    if set(place) != {lone, upper, lower}:
        return None, {}
    axis = place[lone] / np.hypot(*place[lone]) if not opamp else -place[lone] / np.hypot(*place[lone])
    axis = np.round(axis)  # tek ucun merkeze göre ana yönü (op-amp'ta girişlerin yanı)
    first, second = snap(center + 0.5 * axis), snap(center - 0.5 * axis)
    sides = first if opamp else second  # yan uçlar op-amp'ta birinci, transistörde ikinci noktanın yanındadır
    wanted = place[upper] - place[lower]
    natural = np.subtract(*side_pins(first, second, pnp and not opamp))
    flip = float(natural @ wanted) < 0
    a, b = side_pins(first, second, flip != (pnp and not opamp))
    points = {lone: second if opamp else first, upper: shifted(sides, a), lower: shifted(sides, b)}
    line = f"{first[0]} {first[1]} {second[0]} {second[1]}"
    if opamp:
        return f"a {line} {9 if flip else 8} 15 -15 1000000 0 0 100000", points
    if cls == "transistor.fet":
        return f"f {line} {40 if flip else 32} 2 0.1", points
    return f"t {line} {int(flip)} {-1 if pnp else 1} 0 0 100", points


def element_lines(obj, element, supply):
    """Nesnenin satırları ve uç konumları: ([satır], {uç sırası: nokta}). Karşılığı olmayan eleman yalnız yazı olur, uçları açık kalır."""
    cls, center = obj["sinif"], obj["xy"]
    points = {k: snap(center + offset) for k, (_, offset) in enumerate(obj["uclar"])}
    if cls == "gnd" or (supply and supply["tur"] == "toprak"):
        x, y = points.get(0, snap(center))
        return [f"g {x} {y} {x} {y + SUPPLY_LENGTH} 0 0"], points
    if supply:
        x, y = points.get(0, snap(center))
        return [f"R {x} {y} {x} {y - SUPPLY_LENGTH} 0 0 40 {supply['gerilim'] if supply['gerilim'] is not None else 5} 0 0 0.5"], points
    if cls in ("junction", "terminal", "crossover", "kose"):
        return [], points
    roles = obj.get("roller")
    if roles:
        line, placed = three_pin_element(cls, center, dict(zip(roles, obj["uclar"])), "QPNP" in (element or {}).get("satir", ""))
        return ([line], {k: placed[role] for k, role in enumerate(roles)}) if line else (label(cls, center), points)
    number = (element or {}).get("sayi", 1)
    line = two_pin_line(cls, points[0], points[1], number) if len(points) == 2 and points[0] != points[1] else None
    return ([line], points) if line else (label(cls, center), points)


def label(text, center):
    """Yazı satırı (simülasyona girmez)."""
    x, y = snap(center)
    return [f"x {x} {y} {x + GRID} {y} 4 12 {text.replace(' ', '_')}"]


def route(a, b, taken):
    """İki nokta arasındaki tel parçaları. Önce dik köşeli iki yol denenir; köşe başka bir uca denk gelirse düz (çapraz) tel çizilir."""
    if a == b:
        return []
    if a[0] == b[0] or a[1] == b[1]:
        return [(a, b)]
    for corner in ((b[0], a[1]), (a[0], b[1])):
        if corner not in taken:
            return [(a, corner), (corner, b)]
    return [(a, b)]


def connections_match(wires, pins):
    """Yazılan teller ve uçlar, netlistin düğümlerini aynen veriyor mu? wires: [(nokta, nokta)], pins: [(nokta, düğüm)]."""
    group = {}

    def root(p):
        """Noktanın öbek temsilcisi (birleşim-bul)."""
        group.setdefault(p, p)
        while group[p] != p:
            p = group[p]
        return p
    for a, b in wires:
        group[root(a)] = root(b)
    pairs = {(root(p), node) for p, node in pins}
    return len(pairs) == len({p for p, _ in pairs}) == len({node for _, node in pairs})


def build(objects, links, elements, supplies):
    """Falstad metni ya da None (ızgarada iki düğüm aynı noktaya düşüp bağlantı bozulursa; yanlış devre vermektense verilmez).

    Girdi: schematic.layout çıktısı, netlist.build'in "elemanlar"ı, {açık uç sırası: besleme bilgisi}.
    """
    by_index, lines, place, driven = {e["no"]: e for e in elements}, [], {}, set()
    for key, obj in objects.items():
        supply, node = supplies.get(key), obj["uclar"][0][0] if obj["uclar"] else None
        if supply and supply["tur"] == "kaynak":  # aynı düğüme ikinci besleme yazılmaz: paralel ideal kaynak çözülemez
            supply = None if node in driven else supply
            driven.add(node)
        new, points = element_lines(obj, by_index.get(key), supply)
        lines += new
        place.update({(key, k): p for k, p in points.items()})
    pins = [(p, objects[key]["uclar"][k][0]) for (key, k), p in place.items()]
    taken, segments = {p for p, _ in pins}, []
    for a, i, b, j, _ in links:
        new = route(place[a, i], place[b, j], taken)
        segments += new
        taken |= {p for wire in new for p in wire}
    if not connections_match(segments, pins):
        return None
    lines += [f"w {a[0]} {a[1]} {b[0]} {b[1]} 0" for a, b in dict.fromkeys(segments)]
    return "\n".join([HEADER, *lines, ""])


def link(text):
    """Devreyi doğrudan açan adres."""
    return LINK + quote(text)
