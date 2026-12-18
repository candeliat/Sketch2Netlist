"""Kural testleri: model gerektirmeyen bölümler (değer okuma, besleme, düzeltme, netlist, fotoğraf denetimi).

Çalıştırma (proje kökünden): python -m unittest discover tests
Neden unittest: Python ile geliyor, ek paket istemiyor. Model isteyen ölçümler Kaggle not defterlerinde.
"""
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import corrections, detection, emitter, netlist, ocr, orientation, photo_check, roles, supply, upright, wires  # noqa: E402


def part(cls, x, y, w=60, h=30):
    """Verilen köşede bir tespit."""
    return {"sinif": cls, "guven": 0.9, "kutu": [x, y, x + w, y + h]}


def label(text, x, y):
    """Verilen köşede okunmuş bir yazı."""
    return {"metin": text, "guven": 0.9, "kutu": [x, y, x + 30, y + 15]}


class Values(unittest.TestCase):
    """Değer ayrıştırma (src/ocr.py)."""

    def test_units(self):
        """Birimli yazımlar doğru sayıya çevrilir."""
        for text, number in {"4.7k": 4700, "4k7": 4700, "100nF": 1e-7, ".01µF": 1e-8, "+12V": 12, "2,2k": 2200}.items():
            self.assertAlmostEqual(ocr.parse_value(text)["value"], number, delta=number * 1e-9, msg=text)

    def test_bare_numbers(self):
        """Birimsiz sayı yalnız uygun elemanda ve standart değer biçimindeyse kabul edilir."""
        self.assertEqual(ocr.read_value("470", "resistor")["value"], 470)
        self.assertAlmostEqual(ocr.read_value("0,1", "capacitor.unpolarized")["value"], 1e-7)
        for text, cls in (("6808", "resistor"), ("7", "resistor"), ("0", "resistor"), ("470", "diode"), ("8", "capacitor.unpolarized")):
            self.assertIsNone(ocr.read_value(text, cls), f"{text} {cls}")

    def test_pin_numbers_stay_free(self):
        """Entegrenin yanındaki sayı, uzaktaki dirence değer olarak bağlanmaz."""
        parts = [part("integrated_circuit", 100, 100, 80, 80), part("resistor", 200, 100)]
        self.assertEqual(ocr.match_texts([label("22", 150, 182)], parts), [])


class Batteries(unittest.TestCase):
    """Yazıdan pil ayırt etme (src/supply.py)."""

    def test_signed_voltage(self):
        """"+3.7V" pile çevirir; "25V" ya da C adı olan kondansatöre dokunmaz."""
        parts = [part("capacitor.unpolarized", 100, 100)]
        kind = lambda *texts: supply.batteries_from_text(parts, [label(t, 100, 135) for t in texts])[0]["sinif"]
        self.assertEqual(kind("+3.7V"), "voltage.battery")
        self.assertEqual(kind("25V"), "capacitor.unpolarized")
        self.assertEqual(kind("+5V", "C1"), "capacitor.unpolarized")


class SupplyArrows(unittest.TestCase):
    """Yukarı bakan besleme oku toprak sayılmaz (src/supply.py)."""

    def test_arrow_direction(self):
        """Teli alttan giren "gnd" açık uç olur; teli üstten giren ve telsiz olan toprak kalır."""
        for top, bottom, expected in ((False, True, "terminal"), (True, False, "gnd"), (False, False, "gnd"), (True, True, "gnd")):
            ink = np.zeros((200, 200), bool)
            ink[40:100, 129:132], ink[130:190, 129:132] = top, bottom
            self.assertEqual(supply.arrows_to_terminals([part("gnd", 100, 100)], ink)[0]["sinif"], expected)


class VoltageArrow(unittest.TestCase):
    """Uçlara değen gerilim oku tel sayılmaz (src/wires.py)."""

    def test_arrow_between_terminals(self):
        """Ok başlı tel çıkar; başsız tel ve ucun tek teli olan oklu tel kalır."""
        points = [part("terminal", 90, 40, 20, 20), part("terminal", 90, 260, 20, 20)]
        arrow, rails = ((100, 60), (100, 260)), [((110, 50), (300, 50)), ((110, 270), (300, 270))]
        for head, wires_in, kept in ((True, [arrow, *rails], 2), (False, [arrow, *rails], 3), (True, [arrow, rails[0]], 2)):
            ink = np.zeros((320, 320), np.uint8)
            for start, end in wires_in:
                cv2.line(ink, start, end, 1, 2)
            if head:
                cv2.fillPoly(ink, [np.array([(91, 235), (109, 235), (100, 258)])], 1)
            self.assertEqual(len(wires.drop_voltage_arrows(wires_in, ink > 0, points)), kept)


class EmitterSide(unittest.TestCase):
    """Emetör, ok başının olduğu bacaktır (src/emitter.py)."""

    def test_arrow_leg(self):
        """Ok üst bacaktaysa üst, alttaysa alt; sembol 90° döndürülünce de aynı; ok yoksa karar yok."""
        for side in (-1, 1, None):
            ink = np.zeros((121, 121), np.uint8)
            for start, end in (((0, 60), (40, 60)), ((40, 20), (40, 100)), ((40, 50), (110, 15)), ((40, 70), (110, 105))):
                cv2.line(ink, start, end, 1, 3)
            if side:
                cv2.fillPoly(ink, [np.array([(95, 60 + side * 37), (76, 60 + side * 37), (84, 60 + side * 21)])], 1)
            for angle in (0, 90):
                turned = np.ascontiguousarray(np.rot90(ink, angle // 90)) > 0
                self.assertEqual(emitter.emitter_side(turned, (0, 0, 120, 120), angle), side)


class SourceAngle(unittest.TestCase):
    """Yuvarlak kaynakların açı kuralı (src/orientation.py)."""

    def test_plus_side(self):
        """Model 0° verince DC kaynağın + ucu üstte, pilin + ucu soldadır."""
        for cls, expected in (("voltage.dc", (0, -1)), ("voltage.battery", (-1, 0))):
            side = orientation.first_direction(orientation.our_angle(cls, 0))
            self.assertEqual(tuple(round(v) for v in side), expected)


class CurrentSource(unittest.TestCase):
    """Akım kaynağı: ok yönü, SPICE satırı ve düzeltme listesi."""

    def test_arrow_and_spice(self):
        """Ok hangi uca bakıyorsa akım o uçtan çıkar; SPICE'ta o düğüm ikinci sıradadır."""
        det, points = part("current.dc", 100, 100, 60, 60), {1: (130.0, 100.0), 2: (130.0, 160.0)}
        for head, expected in ((115, (2, 1)), (145, (1, 2))):
            ink = np.zeros((260, 260), np.uint8)
            cv2.line(ink, (130, 115), (130, 145), 1, 2)
            for x in (120, 140):
                cv2.line(ink, (130, head), (x, 125 if head == 115 else 135), 1, 2)
            found = roles.current_source_roles(points, det["kutu"], ink > 0)
            self.assertEqual((found["giren"], found["cikan"]), tuple((n, "ok") for n in expected))
        row = netlist.build_element(0, det, found, {"deger": ocr.parse_value("2mA")}, {1: "N1", 2: "0"}, set(), [], [])
        self.assertEqual(row["satir"], "I1 N1 0 2m")
        self.assertIn("current.dc", corrections.CLASSES)


class Corrections(unittest.TestCase):
    """Elle düzeltme denetimi (src/corrections.py)."""

    def test_invalid(self):
        """Bilinmeyen tür ve 0 Ω reddedilir, 0 V kabul edilir."""
        with self.assertRaises(ValueError):
            corrections.check_kinds([{"tur": "yok"}])
        self.assertIsNone(corrections.typed_value("0", "resistor"))
        self.assertEqual(corrections.typed_value("0", "voltage.dc")["value"], 0)
        self.assertEqual(corrections.typed_value("470", "resistor")["value"], 470)


class Floating(unittest.TestCase):
    """Topraktan kopuk düğüm uyarısı (src/netlist.py)."""

    def test_floating(self):
        """Kondansatörün arkasında kalan düğüm bulunur, dirençle bağlı olan bulunmaz."""
        row = lambda name, cls, a, b: {"ad": name, "sinif": cls, "uclar": {"u1": a, "u2": b}, "satir": f"{name} {a} {b} 1"}
        elements = [row("R1", "resistor", "N1", "0"), row("C1", "capacitor.unpolarized", "N1", "N2"), row("R2", "resistor", "N2", "N3")]
        self.assertEqual(netlist.floating_nodes(elements, []), ["N2", "N3"])
        self.assertEqual(netlist.floating_nodes(elements, ["V1 N3 0 5"]), [])


class OpenCircuit(unittest.TestCase):
    """Simülasyona girmeyen eleman uyarısı (src/netlist.py)."""

    def test_switch(self):
        """İki düğüm arasındaki anahtar için uyarı çıkar; tek düğüme değen için çıkmaz."""
        skipped, names = [{"no": 3, "sinif": "switch"}], {1: "N1", 2: "N2"}
        self.assertIn("N1 ile N2", netlist.open_circuit_warnings(skipped, {1: [0, 3], 2: [3, 4]}, names)[0])
        self.assertEqual(netlist.open_circuit_warnings(skipped, {1: [0, 3]}, names), [])


class Photo(unittest.TestCase):
    """Fotoğraf denetimi ve dikleştirme (src/photo_check.py, src/upright.py)."""

    def setUp(self):
        """Beyaz kâğıtta tek siyah dikdörtgen çizim."""
        self.image = np.full((1000, 1200, 3), 200, np.uint8)
        cv2.rectangle(self.image, (200, 200), (1000, 800), (30, 30, 30), 4)
        self.parts = [part("resistor", 400, 185)]

    def test_warnings(self):
        """Net fotoğraf uyarısız; boş, bulanık, karanlık ve küçük olanlar uyarılı."""
        check = photo_check.photo_warnings
        self.assertEqual(check(self.image, self.parts), [])
        self.assertIn("bulunamadı", check(self.image, [])[0])
        self.assertIn("bulanık", check(cv2.GaussianBlur(self.image, (0, 0), 4), self.parts)[0])
        self.assertIn("karanlık", check((self.image * 0.3).astype(np.uint8), self.parts)[0])
        self.assertIn("küçük", check(self.image[:600, :700], self.parts)[0])

    def test_tilt(self):
        """Ölçülen eğim kadar döndürmek çizgiyi yatay yapar (işaret doğru)."""
        tilt = upright.wire_tilt([((0, 0), (100, 17.6)), ((100, 0), (82.4, 100))])
        self.assertAlmostEqual(tilt, 10, delta=0.2)
        line = np.full((400, 400, 3), 255, np.uint8)
        cv2.line(line, (100, 183), (300, 218), (0, 0, 0), 3)
        rows = np.where(upright.rotate(line, tilt).min(axis=(1, 2)) < 100)[0]
        self.assertLess(rows.max() - rows.min(), 8)


class FalseMerges(unittest.TestCase):
    """Ayrı düğümlerin yanlış birleşmesini önleyen kurallar (src/wires.py)."""

    def test_junction_on_crossing(self):
        """Kesişimle aynı yerdeki birleşim atılır; uzaktaki kalır."""
        parts = [part("crossover", 100, 100, 20, 20), part("junction", 101, 100, 20, 20), part("junction", 300, 100, 20, 20)]
        self.assertEqual(wires.junctions_on_crossings(parts), {1})

    def test_container(self):
        """Elemanları saran "diğer eleman" kutusu atılır; yalnız yazı saran ya da tek başına duran kalır."""
        parts = [part("other_component", 0, 0, 200, 200), part("inductor", 20, 20), part("other_component", 400, 0, 200, 200),
                 part("text", 420, 20)]
        self.assertEqual(wires.containers(parts, set()), {0})

    def test_islands(self):
        """Elemana değmeyen ok tel sayılmaz; elemana değen çizgi sayılır."""
        ink = np.zeros((300, 400), np.uint8)
        cv2.line(ink, (100, 50), (300, 50), 1, 3)
        cv2.line(ink, (100, 150), (300, 150), 1, 3)
        found = [((100, 50), (300, 50)), ((100, 150), (300, 150))]
        self.assertEqual(wires.drop_islands(found, ink, [part("resistor", 300, 35)]), found[:1])


class CurrentMerge(unittest.TestCase):
    """İki model birleşimi: akım kaynağı kutusu aynı sembole konmuş ana kutunun yerini alır, yazı ve uzak kutu kalır."""

    def test_replaces_same_symbol_only(self):
        main = [part("voltage.ac", 100, 100, 60, 60), part("text", 105, 105, 30, 15), part("resistor", 300, 100)]
        extra = [part("current.ac", 102, 98, 60, 60)]
        merged = detection.merge_current(main, extra)
        self.assertEqual(sorted(d["sinif"] for d in merged), ["current.ac", "resistor", "text"])


if __name__ == "__main__":
    unittest.main()
