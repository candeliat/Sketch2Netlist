"""Elle düzeltme: kullanıcının eleman türü, değer ve bağlantı düzeltmelerini otomatik sonuca uygular.

Neden: model ve tel bulma ne kadar iyileşse de her fotoğrafta hata kalabilir; son söz kullanıcıda olmalı.
Düzeltmeler sırayla bir listede tutulur ve her seferinde özgün sonuca baştan uygulanır; böylece "geri al" listenin sonunu silmektir.
Biçim: {"tur": "sinif", "eleman", "sinif"} | {"tur": "deger", "eleman", "deger"} | {"tur": "bagla", "a": uç, "b": uç} |
{"tur": "ayir", "a": uç} | {"tur": "cevir", "eleman"}; uç = {"eleman", "x", "y"}. Geçersiz düzeltme ValueError verir (mesaj kullanıcıya gösterilir).
"""
import math

from src import netlist, ocr

KINDS = {"sinif", "deger", "bagla", "ayir", "cevir"}  # Tanınan düzeltme türleri.
# Kullanıcının seçebileceği sınıflar: netlistte karşılığı olanlar, toprak ve simülasyona girmeyen ama çizilenler.
CLASSES = [*netlist.SPICE_PREFIX, "gnd", "terminal", "switch", "lamp", "integrated_circuit", "logic_gate"]


def check_kinds(edits):
    """Tanınmayan düzeltme türünde ValueError. Neden: sessizce yok sayılırsa kullanıcı düzeltmenin uygulandığını sanır."""
    if any(edit.get("tur") not in KINDS for edit in edits):
        raise ValueError("Bilinmeyen düzeltme türü.")


def element_index(value, detections):
    """Düzeltmedeki eleman sırasını denetler; listede yoksa ValueError."""
    if not isinstance(value, int) or not 0 <= value < len(detections):
        raise ValueError("Düzeltilecek eleman bulunamadı.")
    return value


def apply_classes(detections, edits):
    """Tür düzeltmeleri uygulanmış yeni tespit listesi. Neden önce tür: elemanın uç sayısı ve yeri türüne bağlı."""
    out = [dict(d) for d in detections]
    for edit in edits:
        if edit.get("tur") == "sinif":
            if edit.get("sinif") not in CLASSES:
                raise ValueError("Bilinmeyen eleman türü.")
            out[element_index(edit.get("eleman"), out)]["sinif"] = edit["sinif"]
    return out


def typed_value(text, class_name):
    """Kullanıcının yazdığı değer (ocr.parse_value biçiminde); anlaşılmazsa ya da birimi türe uymazsa None.

    OCR'dan farkı: önek ve birim yazılmamış sayı ("1") elemanın kendi birimiyle kabul edilir; OCR'da böyle bir sayı başka bir şey olabilir.
    """
    unit = ocr.CLASS_UNIT.get(class_name)
    if unit is None:
        return None
    value = ocr.parse_value(text) or ocr.parse_strict(ocr.normalize_text(text) + unit)
    if value is None or not ocr.value_fits_class(value, class_name):
        return None
    return value if value["value"] != 0 or unit == "V" else None  # Neden: 0 Ω, 0 F, 0 H elemanı kısa devre ya da boşluk yapar.


def edited_values(detections, edits):
    """Elle girilen değerler: {eleman sırası: ocr.parse_value çıktısı}. Okunamayan ya da birimi türe uymayan değer ValueError."""
    values = {}
    for edit in edits:
        if edit.get("tur") == "deger":
            index, text = element_index(edit.get("eleman"), detections), str(edit.get("deger", ""))
            value = typed_value(text, detections[index]["sinif"])
            if value is None:
                raise ValueError(f"\"{text}\" bu elemanın değeri olarak anlaşılamadı (örnek: 4.7k, 100nF, 12V).")
            values[index] = value
    return values


def edge_point(x, y, box):
    """Ucu, kutu merkezinden dışa doğru kutunun kenarına taşır. Neden: pil gibi elemanlarda iki uç ekranda üst üste geliyor, seçilemiyordu."""
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    ratios = [abs(d) / half for d, half in ((x - cx, (box[2] - box[0]) / 2), (y - cy, (box[3] - box[1]) / 2)) if half > 0]
    reach = max(ratios, default=0)
    return (x, y) if reach == 0 or reach >= 1 else (cx + (x - cx) / reach, cy + (y - cy) / reach)


# Çevrilince yer değiştiren rol çiftleri: iki uçluların kutupları, transistörde kollektör-emetör, op-amp'ta girişler.
FLIPPED = {"anot": "katot", "katot": "anot", "arti": "eksi", "eksi": "arti", "kollektor": "emetor", "emetor": "kollektor",
           "giren": "cikan", "cikan": "giren"}


def apply_flips(detections, role_map, edits):
    """Kutup çevirme düzeltmeleri uygulanmış yeni roller. Aynı eleman iki kez çevrilirse eski hâline döner."""
    out = dict(role_map)
    for edit in edits:
        if edit.get("tur") == "cevir":
            index = element_index(edit.get("eleman"), detections)
            if not set(out.get(index, {})) & set(FLIPPED):
                raise ValueError("Bu elemanın çevrilecek kutbu yok.")
            turned = {FLIPPED.get(role, role): (node, "elle") for role, (node, _) in out[index].items()}
            # Rol sırası korunur. Neden: çizim iki uçlularda birinci ucu sıradan okuyor; sıra dönerse çizim çevrilmemiş görünür.
            out[index] = {role: turned[role] for role in [*(r for r in out[index] if r in turned), *(r for r in turned if r not in out[index])]}
    return out


def find_end(point, ends):
    """Düzeltmedeki uca karşılık gelen kayıt: o elemanın en yakın ucu. Neden konumla: tür değişince uçların adı ve sayısı değişiyor."""
    try:
        own = [e for e in ends if e["eleman"] == point["eleman"]]
        return min(own, key=lambda e: math.hypot(e["x"] - point["x"], e["y"] - point["y"]))
    except (TypeError, KeyError, ValueError):
        raise ValueError("Seçilen uç bulunamadı.") from None


def connect(nets, a, b):
    """İki ucu tek düğümde birleştirir (nets yerinde değişir). Araya bir tel eklenir: eleman "tele bağlı" sayılsın ve çizimde görünsün."""
    if a is b:
        raise ValueError("Bağlamak için iki ayrı uç seçin.")
    old = {e["dugum"] for e in (a, b)} - {None}
    node = min(old) if old else new_node(nets)
    for end in nets["uclar"]:
        if end["dugum"] in old or end is a or end is b:
            end["dugum"] = node
    nets["tel_dugum"] = [node if n in old else n for n in nets["tel_dugum"]] + [node]
    nets["teller"] = [*nets["teller"], ((a["x"], a["y"]), (b["x"], b["y"]))]
    nets["elle_tel"] = nets.get("elle_tel", 0) + 1
    a["elle"] = b["elle"] = True


def new_node(nets):
    """Kullanılmayan düğüm numarası."""
    return max([n for n in [*nets["tel_dugum"], *(e["dugum"] for e in nets["uclar"])] if n is not None], default=-1) + 1


def separate(nets, end):
    """Ucu düğümünden ayırıp kendi düğümüne koyar (nets yerinde değişir); elemanın aynı düğümdeki öbür uçları yerinde kalır."""
    if end["dugum"] is None:
        raise ValueError("Bu uç zaten hiçbir yere bağlı değil.")
    for other in nets["uclar"]:  # Neden: iki uç aynı düğümdeyken temas noktası tellerden doğru bulunamaz, ucun kendi yeri kullanılır.
        if other["eleman"] == end["eleman"] and other["dugum"] == end["dugum"]:
            other["elle"] = True
    end["dugum"] = new_node(nets)


def apply_links(nets, edits):
    """Bağlama ve ayırma düzeltmeleri uygulanmış yeni nets (wires.extract_nets biçiminde). Verilen nets değişmez."""
    out = {**nets, "uclar": [dict(e) for e in nets["uclar"]]}
    for edit in edits:
        if edit.get("tur") == "bagla":
            connect(out, find_end(edit.get("a"), out["uclar"]), find_end(edit.get("b"), out["uclar"]))
        elif edit.get("tur") == "ayir":
            separate(out, find_end(edit.get("a"), out["uclar"]))
    nodes = {}
    for end in out["uclar"]:
        if end["dugum"] is not None:
            nodes.setdefault(end["dugum"], set()).add(end["eleman"])
    return {**out, "dugumler": {k: sorted(v) for k, v in nodes.items()}}
