"""Aşama 7 — Besleme yazıları (katman 1 kuralı): açık uçların (terminal) yanındaki "GND" ve "+12V" gibi yazılar.

Neden: CGHD çizimlerinin çoğunda toprak ve kaynak sembolü yok; besleme, açık uca yazıyla belirtiliyor. Bu yazılar
kullanılmazsa SPICE'ta 0 düğümü ve kaynak eksik kalıyor. Yazı kalıpları doğrulama çizerlerindeki okumalardan çıkarıldı.
"""
import re

from src import ocr

GROUND_RE = re.compile(r"^(GND|GROUND|MASS|MASSE|VSS|0V)$", re.IGNORECASE)
# Adı yazılıp gerilimi yazılmayan besleme: "VCC", "+VOLTS", "V+". Gerilim varsayılır ve netlistte işaretlenir.
NAMED_RE = re.compile(r"^(\+?VCC|\+?VDD|\+VOLTS?|V\+|\+V)$", re.IGNORECASE)
# Gerilimi yazılı besleme: "+12V", "-15V", "12V", "+12", "+9VDC". Birimsiz sayı ancak işaretliyse sayılır ("12" bacak no olabilir).
VOLTAGE_RE = re.compile(r"^(?:([+-])(\d+(?:[.,]\d+)?)(?:V(?:DC)?)?|(\d+(?:[.,]\d+)?)V(?:DC)?)$", re.IGNORECASE)
# İşaretli ve birimli gerilim: "+3.7V" (pil ayırt etmede; batteries_from_text).
SIGNED_VOLTAGE_RE = re.compile(r"^\+\d+(?:[.,]\d+)?V$", re.IGNORECASE)
# Bundan büyük gerilim (V) DC besleme sayılmaz. Neden 60: açık uçtaki "230V" şebeke gerilimidir (AC); şemalardaki DC beslemeler 3-48 V.
MAX_SUPPLY = 60
# Yazı ile açık uç arası en büyük uzaklık (yazı kutusunun uzun kenarının katı). Neden 1,5: doğrulama görüntülerinde besleme
# yazıları bu uzaklığın içinde; daha uzağı başka elemanın değeri olabiliyor.
REACH = 1.5


def parse_supply(text):
    """Yazıyı besleme bilgisine çevirir: {"tur": "toprak"} ya da {"tur": "kaynak", "gerilim": V veya None}; değilse None."""
    text = ocr.normalize_text(text)
    if GROUND_RE.match(text):
        return {"tur": "toprak"}
    if NAMED_RE.match(text):
        return {"tur": "kaynak", "gerilim": None}
    match = VOLTAGE_RE.match(text)
    if not match:
        return None
    value = float((match[2] or match[3]).replace(",", ".")) * (-1 if match[1] == "-" else 1)
    return {"tur": "kaynak", "gerilim": value} if 0 < abs(value) <= MAX_SUPPLY else None


def batteries_from_text(detections, texts):
    """Yanında "+3.7V" gibi işaretli gerilim yazan kondansatörleri pile çevirir. Çıktı: yeni tespit listesi.

    Neden: tek çizgi çiftli pil ile kondansatör aynı görünüyor, çizer farkı yazıyla belirtiyor. Koşullar: yazının en yakın elemanı o kondansatör
    ve elemanın F birimli değeri ya da C adı yok. Neden işaret şart: "25V" kondansatörün dayanma gerilimi de olabilir (etiketlerde yaygın).
    """
    parts = [i for i, d in enumerate(detections) if d["sinif"] not in {"text", "junction", "crossover"}]
    components = [detections[i] for i in parts]
    named = {parts[m["eleman"]] for m in ocr.match_texts(texts, components)}
    out = [dict(d) for d in detections]
    for text in texts:
        if not parts or not SIGNED_VOLTAGE_RE.match(ocr.normalize_text(text["metin"])):
            continue
        near = min(parts, key=lambda i: ocr.box_distance(text["kutu"], detections[i]["kutu"]))
        x1, y1, x2, y2 = detections[near]["kutu"]
        close = ocr.box_distance(text["kutu"], detections[near]["kutu"]) <= ocr.MAX_MATCH_DISTANCE * max(x2 - x1, y2 - y1)
        if close and near not in named and detections[near]["sinif"].startswith("capacitor"):
            out[near]["sinif"] = "voltage.battery"
    return out


def terminal_supplies(detections, nets, texts):
    """Besleme yazısı bağlanan açık uçlar: {açık uç sırası: besleme bilgisi}."""
    found = supply_nodes(detections, nets, texts)
    return {e["eleman"]: found[e["dugum"]] for e in nets["uclar"]
            if detections[e["eleman"]]["sinif"] == "terminal" and e["dugum"] in found}


def supply_nodes(detections, nets, texts):
    """Besleme yazılarını en yakın açık ucun düğümüne bağlar. Çıktı: {düğüm: {"tur", "gerilim"?, "yazi"}}.

    Yalnız "terminal" sınıfına bağlanır. Neden: kaynak sembolünün yanındaki "9V" o kaynağın değeridir, ikinci bir kaynak değildir.
    """
    node_of = {e["eleman"]: e["dugum"] for e in nets["uclar"] if e["dugum"] is not None}
    terminals = [i for i, d in enumerate(detections) if d["sinif"] == "terminal" and i in node_of]
    found = {}
    for text in texts:
        info = parse_supply(text["metin"])
        if info is None or not terminals:
            continue
        box = text["kutu"]
        near = min(terminals, key=lambda i: ocr.box_distance(box, detections[i]["kutu"]))
        if ocr.box_distance(box, detections[near]["kutu"]) <= REACH * max(box[2] - box[0], box[3] - box[1]):
            found.setdefault(node_of[near], {**info, "yazi": text["metin"]})
    return found
