"""Temiz şemanın eleman sembolleri (bizim çizimimiz; hazır sembol dosyası kullanılmıyor).

Birim: sembolün uçtan uca boyu 1, merkez (0, 0), y aşağı. İki uçlularda birinci uç (anot, +) solda; transistörde baz,
op-amp'ta girişler solda. Bu temel duruş yön modelinin 0° tanımıyla aynıdır. Şekil listesi: ("cizgi", noktalar),
("dolgu", noktalar), ("daire", (x, y), yarıçap).
"""
import math


def line(*points):
    """Kırık çizgi şekli."""
    return ("cizgi", list(points))


def arrow(tail, head, size=0.11):
    """Ucu dolu ok başı (yalnız baş; gövde ayrıca çizilir)."""
    a = math.atan2(head[1] - tail[1], head[0] - tail[0])
    wings = [(head[0] - size * math.cos(a + s), head[1] - size * math.sin(a + s)) for s in (0.45, -0.45)]
    return ("dolgu", [head, *wings])


def leads(inner):
    """İki uçlu elemanın sol ve sağ bağlantı çizgileri; gövde ±inner arasında."""
    return [line((-0.5, 0), (-inner, 0)), line((inner, 0), (0.5, 0))]


def plus(x, y, size=0.05):
    """"+" işareti."""
    return [line((x - size, y), (x + size, y)), line((x, y - size), (x, y + size))]


def resistor():
    """Zikzak direnç."""
    teeth = [(-0.27 + 0.09 * k, 0.11 * (-1) ** k) for k in range(1, 6)]
    return leads(0.27) + [line((-0.27, 0), *teeth, (0.27, 0))]


def inductor():
    """Dört yarım çemberli bobin."""
    arcs = [line(*[(-0.21 + 0.14 * k - 0.07 * math.cos(math.pi * t / 8), -0.08 * math.sin(math.pi * t / 8)) for t in range(9)])
            for k in range(4)]
    return leads(0.28) + arcs


def capacitor(polarized):
    """İki plakalı kondansatör; kutupluda + işareti birinci uçta."""
    return leads(0.05) + [line((-0.05, -0.18), (-0.05, 0.18)), line((0.05, -0.18), (0.05, 0.18))] + (plus(-0.17, -0.13) if polarized else [])


def diode(emitting):
    """Diyot (üçgen anottan katoda bakar); LED'de iki ok eklenir."""
    shapes = leads(0.13) + [line((-0.13, -0.14), (0.13, 0), (-0.13, 0.14), (-0.13, -0.14)), line((0.13, -0.14), (0.13, 0.14))]
    for x in (0.0, 0.12) if emitting else ():
        shapes += [line((x, -0.17), (x + 0.1, -0.29)), arrow((x, -0.17), (x + 0.1, -0.29), 0.07)]
    return shapes


def battery():
    """İki hücreli pil; uzun plaka + uçta (solda)."""
    plates = [line((x, -h), (x, h)) for x, h in ((-0.12, 0.2), (-0.04, 0.1), (0.04, 0.2), (0.12, 0.1))]
    return leads(0.12) + plates + plus(-0.22, -0.13)


def source(alternating):
    """Daire içinde +/− (DC) ya da sinüs (AC) kaynak."""
    shapes = leads(0.24) + [("daire", (0, 0), 0.24)]
    if alternating:
        return shapes + [line(*[(-0.14 + 0.28 * t / 16, -0.08 * math.sin(2 * math.pi * t / 16)) for t in range(17)])]
    return shapes + plus(-0.13, 0) + [line((0.13, -0.05), (0.13, 0.05))]


def current_source(alternating):
    """Daire içinde ok (birinci uçtan ikinciye akan akım); AC'de yanında sinüs."""
    shapes = leads(0.24) + [("daire", (0, 0), 0.24), line((-0.16, 0), (0.1, 0)), arrow((-0.16, 0), (0.17, 0))]
    wave = [line(*[(-0.1 + 0.2 * t / 16, -0.13 - 0.04 * math.sin(2 * math.pi * t / 16)) for t in range(17)])]
    return shapes + (wave if alternating else [])


def switch():
    """Açık anahtar."""
    return leads(0.18) + [line((-0.18, 0), (0.15, -0.17))]


def lamp():
    """Çarpılı daire lamba."""
    d = 0.2 * math.sqrt(0.5)
    return leads(0.2) + [("daire", (0, 0), 0.2), line((-d, -d), (d, d)), line((-d, d), (d, -d))]


def bjt(pnp):
    """BJT: baz solda, kollektör üstte, emetör altta; ok NPN'de dışa, PNP'de içe bakar."""
    inner, outer = (-0.1, 0.1), (0.2, 0.28)
    head = arrow(outer, (0.0, 0.16)) if pnp else arrow(inner, outer)
    return [line((-0.5, 0), (-0.1, 0)), line((-0.1, -0.2), (-0.1, 0.2)), line((-0.1, -0.1), (0.2, -0.28), (0.2, -0.5)),
            line(inner, outer, (0.2, 0.5)), head]


def fet():
    """N kanallı MOSFET: kapı solda, savak üstte, kaynak altta."""
    return [line((-0.5, 0), (-0.14, 0)), line((-0.14, -0.18), (-0.14, 0.18)), line((-0.06, -0.22), (-0.06, 0.22)),
            line((-0.06, -0.16), (0.2, -0.16), (0.2, -0.5)), line((-0.06, 0.16), (0.2, 0.16), (0.2, 0.5)), arrow((0.2, 0.16), (-0.05, 0.16), 0.1)]


def opamp():
    """Op-amp üçgeni: "−" sol üst, "+" sol alt, çıkış sağda."""
    return [line((-0.35, -0.4), (0.38, 0), (-0.35, 0.4), (-0.35, -0.4)), line((-0.5, -0.2), (-0.35, -0.2)),
            line((-0.5, 0.2), (-0.35, 0.2)), line((0.38, 0), (0.5, 0)), line((-0.29, -0.2), (-0.19, -0.2))] + plus(-0.24, 0.2)


def ground():
    """Toprak; tek ucu üstte (0, 0)."""
    return [line((0, 0), (0, 0.12))] + [line((-w, y), (w, y)) for w, y in ((0.2, 0.12), (0.13, 0.19), (0.06, 0.26))]


TWO_PINS = ((-0.5, 0), (0.5, 0))
TRANSISTOR_PINS = {"baz": (-0.5, 0), "kollektor": (0.2, -0.5), "emetor": (0.2, 0.5)}
# Sınıf → (şekiller, uçlar). İki uçlularda uçlar sıralı ikili, çok uçlularda {rol: konum}.
SYMBOLS = {"resistor": (resistor(), TWO_PINS), "inductor": (inductor(), TWO_PINS), "capacitor.unpolarized": (capacitor(False), TWO_PINS),
           "capacitor.polarized": (capacitor(True), TWO_PINS), "diode": (diode(False), TWO_PINS),
           "diode.light_emitting": (diode(True), TWO_PINS), "voltage.battery": (battery(), TWO_PINS),
           "voltage.dc": (source(False), TWO_PINS), "voltage.ac": (source(True), TWO_PINS), "switch": (switch(), TWO_PINS),
           "current.dc": (current_source(False), TWO_PINS), "current.ac": (current_source(True), TWO_PINS),
           "lamp": (lamp(), TWO_PINS), "transistor.bjt": (bjt(False), TRANSISTOR_PINS), "transistor.fet": (fet(), TRANSISTOR_PINS),
           "operational_amplifier": (opamp(), {"eksi": (-0.5, -0.2), "arti": (-0.5, 0.2), "cikis": (0.5, 0)})}
PNP_SHAPES = bjt(True)
