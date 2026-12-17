"""Aşama 5 — Değer okuma (katman 3: hazır OCR sistemi) ve okunan metnin anlamlandırılması (bizim yazdığımız kurallar).

Akış: text kutusunu kırp → OCR ile oku → metni normalleştir → elektriksel değere çevir → en yakın uygun elemana ata.
"""
import os
from pathlib import Path
import re

import cv2
import numpy as np

# Kırpıntıya eklenen kenar boşluğu (kutunun kısa kenarının oranı). Neden 0: eğitim çizerlerinden 1500 yazıda en yüksek tam eşleşme
# (0: %60,0; 0.1: %58,7; 0.35: %51,5). Boşluk, komşu kabloları ve harfleri de kırpıntıya sokuyor.
CROP_PAD_RATIO = 0.0
# Yüksekliği genişliğinin bu katını aşan kırpıntı dönük yazı olabilir; 90 derece döndürülmüş hâlleri de okunur.
TALL_RATIO = 1.5
# Neden bu model: PP-OCRv6'nın varsayılan tanıma modeli; karakter listesinde Ω ve µ var (EasyOCR'ınkinde yok).
PADDLE_MODEL = "PP-OCRv6_medium_rec"
# İnce ayarlanmış modelin klasörü (inference.json/.pdiparams/.yml; Kaggle 6 çıktısı). Klasör yoksa resmî model kullanılır.
# Neden varsayılan ince ayar: testte (YOLO kutusu) doğru değer 0,581 → 0,820 (Aşama 5c, Kaggle 7).
FINE_TUNED_DIR = Path(__file__).resolve().parents[1] / "models" / "ocr_ince_ayar"
PADDLE_MODEL_DIR = os.environ.get("OCR_MODEL_DIR") or (str(FINE_TUNED_DIR) if (FINE_TUNED_DIR / "inference.pdiparams").exists() else None)
BATCH_SIZE = 32

# Aynı görünen Unicode karakterleri tek biçime indirir (Ohm işareti → Yunanca omega, Yunanca mü → mikro işareti).
SAME_CHARS = str.maketrans({"Ω": "Ω", "μ": "µ", "，": ",", "．": ".", "＋": "+", "－": "-", "–": "-", "—": "-"})

# SI ön ekleri. P piko sayılır (eğitim etiketlerinde "22P" gibi 80 yazı var, peta anlamsız). K ve k ikisi de kilo: el yazısında ayırt edilemiyor, devre şemalarında kelvin geçmiyor.
PREFIXES = {"p": 1e-12, "P": 1e-12, "n": 1e-9, "µ": 1e-6, "u": 1e-6, "m": 1e-3, "": 1.0, "k": 1e3, "K": 1e3, "M": 1e6, "G": 1e9}
UNITS = {"Ω": "Ω", "ohm": "Ω", "Ohm": "Ω", "R": "Ω", "F": "F", "f": "F", "H": "H", "V": "V", "v": "V", "A": "A", "W": "W", "Hz": "Hz"}
NUMBER = r"(?P<sign>[+-]?)(?:(?P<int>\d+)(?:[.,](?P<frac>\d+))?|[.,](?P<only>\d+))"  # "4.7", "47" ya da ".47" (".47µF" etiketlerde yaygın)
VALUE_RE = re.compile(rf"^{NUMBER}(?P<prefix>[pPnµumkKMG]?)(?P<unit>Ω|ohm|Ohm|R|F|f|Hz|H|V|v|A|W)?$")
# 4k7, 2n2, 4R7 gibi ön ekin ondalık ayırıcı olduğu yazım. Neden en çok 2 hane: 1N4148 gibi parça adları değer sanılmasın.
INFIX_RE = re.compile(r"^(?P<int>\d{1,3})(?P<prefix>[pnµukKMR])(?P<frac>\d{1,2})(?P<unit>Ω|F|H)?$")

# Rakama benzeyen harfler. Yalnız metin başka türlü değere çevrilemiyorsa ve sonuç geçerli bir değer oluyorsa uygulanır.
DIGIT_LOOKALIKES = str.maketrans({"O": "0", "o": "0", "Q": "0", "D": "0", "l": "1", "I": "1", "|": "1", "i": "1", "Z": "2", "z": "2",
                                  "S": "5", "s": "5", "B": "8"})

# OCR'ın tipik birim hataları: (desen, düzeltilmiş hâli). Yalnız OCR çıktısına uygulanır. Her kural eğitim çizerlerinin okumalarından
# çıkarıldı ve desenin gerçek bir yazım olup olmadığı eğitimdeki 72 bin etikette sayıldı (parantezde).
MISREAD_RULES = [(re.compile(pattern), fixed) for pattern, fixed in (
    (r"^([\d.,]+[kKM]?)(?:-2|几|r)$", r"\1Ω"),       # 560-2, 100几, 220r → Ω ("-2" ile biten değer: 0)
    (r"^(\d{2,}[kK])2$", r"\1Ω"),                   # 10K2 → 10KΩ (gerçek 10K2: 0). 2K2 ve 8K2 gerçek yazım, dokunulmaz.
    (r"^(1[kK])2$", r"\1Ω"),                        # 1K2 → 1KΩ (etiketlerde 1KΩ 191, 1K2 yalnız 8 kez; gerçek 1K2 kaybedilir)
    (r"^([\d.,]+[kKM]?)[0oO]hm$", r"\1Ω"),          # 80hm → 8Ω
    (r"^([\d.,]+)[MmN]F$", r"\1µF"),                # 1MF, 220NF → µF (megafarad: 0, NF: 7, mF: 8; µF/uF: 1814)
    (r"^([\d.,]*\d)[04]F$", r"\1µF"),               # 0.14F, 220F → 0.1µF, 22µF (ön eksiz farad gerçekçi değil)
    (r"^[oO][vV]$", "0V"))]                         # OV → 0V
# Hiç rakam içermeyen okumalar ("lok" → 10k) yalnız bu eklerle düzeltilir. Neden: "OR", "SR" gibi gerçek yazılar bozulmasın.
LETTER_ONLY_RE = re.compile(r"^([OolIisSzZ]+)([kK]|[nuµp]F|[nuµp]f)$|^([lIi][OolIisSzZ]+)(R)$")

# Birimsiz sayılar (parse_bare). Eğitim etiketlerinde dirence en yakın birimsiz sayılar çoğunlukla değer (470, 100, 330, 220); 1-16 arası
# ise entegre bacak numarası. Neden 20: bacak numaraları bunun altında. Kondansatörde yalnız ondalıklı küçük sayılar ("0,1", ".047").
BARE_RE = re.compile(r"^(?:\d+(?:[.,]\d+)?|[.,]\d+)$")
MIN_BARE_OHM = 20
# Birimsiz sayıda en çok bu kadar anlamlı rakam olabilir. Neden 2: standart direnç değerleri (E24: 47, 560, 4.7) iki rakamlıdır;
# OCR "680Ω"yi "6808", "100Ω"yi "1009" okuyor, bu kural onları eliyor.
MAX_BARE_DIGITS = 2
MAX_BARE_MICROFARAD = 10  # Neden: "0,22", "4,7" µF yazımı; daha büyüğü pF da olabilir, belirsiz.
# Eleman sınıfı → kabul edilen birim. Neden: en yakın eleman yanlış olabilir, ama farad bir dirence ait olamaz.
CLASS_UNIT = {"resistor": "Ω", "capacitor.unpolarized": "F", "capacitor.polarized": "F", "inductor": "H",
              "voltage.dc": "V", "voltage.ac": "V", "voltage.battery": "V", "current.dc": "A", "current.ac": "A"}
# Birimi yazılmamış değerlerde ön ekin uyduğu birimler ("10k" yalnız direnç, "10n" kondansatör ya da bobin olabilir).
PREFIX_UNITS = {"k": {"Ω"}, "K": {"Ω"}, "M": {"Ω"}, "p": {"F"}, "P": {"F"}, "n": {"F", "H"}, "µ": {"F", "H"}, "u": {"F", "H"}, "m": {"H"}}
# Eleman adının harf kısmı → sınıflar (R1 → direnç). Şemalarda yaygın adlandırma.
REF_CLASSES = {"R": {"resistor"}, "P": {"resistor"}, "RV": {"resistor"}, "VR": {"resistor"},
               "C": {"capacitor.unpolarized", "capacitor.polarized"}, "L": {"inductor"},
               "D": {"diode", "diode.light_emitting"}, "LED": {"diode.light_emitting"},
               "Q": {"transistor.bjt", "transistor.fet"}, "T": {"transistor.bjt", "transistor.fet"},
               "S": {"switch"}, "SW": {"switch"}, "V": {"voltage.dc", "voltage.ac", "voltage.battery"},
               "I": {"current.dc", "current.ac"}, "B": {"voltage.battery"}, "BT": {"voltage.battery"},
               "U": {"integrated_circuit", "operational_amplifier"}, "IC": {"integrated_circuit", "operational_amplifier"}}
# Eleman adlarında rakam yerine okunan harfler: DI → D1, CS → C5. V hariç (VI 41 kez gerçek yazı), S → 5 yalnız C ve D'de
# (RS 112 kez gerçek yazı). 1C3 → IC3.
REF_FIXES = [(re.compile(r"^(R|C|L|D|Q|T|U|S|IC|SW)[Il|i]$"), r"\g<1>1"), (re.compile(r"^([CD])[Ss]$"), r"\g<1>5"),
             (re.compile(r"^[1l][Cc](\d+)$"), r"IC\1")]
REF_RE = re.compile(r"^(?P<letters>[A-Za-z]{1,3})_?(?P<number>\d{1,3})$")
# Değer ya da ad taşımayan sınıflar; yazılar bunlara bağlanmaz.
NOT_COMPONENTS = {"text", "junction", "crossover", "terminal"}
# Bağlama yöntemi: "genel" (Macar algoritması) ya da "acgozlu". Neden genel: doğrulama çizerlerinde (480 görüntü) iki yöntem
# 22 yazıda ayrıştı; incelenen bütün ayrışmalarda genel doğruydu. Testte (elle bakılan 10 görüntü) yanlış bağlantı 6 → 2.
MATCH_METHOD = os.environ.get("OCR_MATCH_METHOD", "genel")
# Genel atamada eşitlik bozucu: kenar uzaklığı eşitse (ikisi de değiyorsa) merkezi yakın olan seçilsin. Küçük olmalı ki
# kenar uzaklığını ezmesin.
TIE_WEIGHT = 1e-3
# Aday olmayan çiftin bedeli. Neden sonlu: linear_sum_assignment sonsuz bedelle her durumda çalışmıyor.
FORBIDDEN_COST = 1e12
# Bağlamlı çözmede pay (log olasılık): elemana uyan aday en olası okumadan en çok bu kadar düşükse seçilir. 0 = kapalı.
# Neden 3: doğrulamada ince ayarlı modelle doğru değer 0,930 → 0,944, yanlış 0,041 → 0,039 (5'te yanlış arttı). Testte bir kez:
# doğru +1,4 puan, yanlış +0,3 puan (küçük ve karışık katkı; Aşama 5c). Kapatmak için OCR_CONTEXT_MARGIN=0.
CONTEXT_MARGIN = float(os.environ.get("OCR_CONTEXT_MARGIN", 3))
# Yazı elemandan en fazla bu kadar uzakta olabilir (elemanın uzun kenarının katı). Neden: uzak yazı başka bir şeye aittir.
MAX_MATCH_DISTANCE = 1.5


def crop_text(image_bgr, box, pad_ratio=CROP_PAD_RATIO):
    """Yazı kutusunu kenar boşluğuyla keser. Girdi: BGR görüntü, (x1, y1, x2, y2). Çıktı: BGR kırpıntı.

    Neden boşluk: dar kutular harf uçlarını kesebilir. Neden ayrıca büyütme yok: OCR modeli kırpıntıyı kendisi
    48 piksel yüksekliğe ölçekler.
    """
    height, width = image_bgr.shape[:2]
    x1, y1, x2, y2 = box
    pad = pad_ratio * min(y2 - y1, x2 - x1)
    left, top = int(max(0, np.floor(x1 - pad))), int(max(0, np.floor(y1 - pad)))
    right, bottom = int(min(width, np.ceil(x2 + pad))), int(min(height, np.ceil(y2 + pad)))
    return image_bgr[top:max(bottom, top + 1), left:max(right, left + 1)].copy()


def rotations(crop):
    """Okunacak yönleri döndürür: {açı: kırpıntı}. Dik kırpıntılarda 90 ve 270 derece de denenir."""
    views = {0: crop}
    if crop.shape[0] > TALL_RATIO * crop.shape[1]:
        views[90] = cv2.rotate(crop, cv2.ROTATE_90_CLOCKWISE)
        views[270] = cv2.rotate(crop, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return views


def load_paddle(device="cpu", model_dir=PADDLE_MODEL_DIR):
    """PaddleOCR'ın yalnız tanıma modelini yükler. Neden: yazının yerini zaten YOLO buluyor, OCR'ın tespit kısmı gereksiz."""
    from paddleocr import TextRecognition
    # enable_mkldnn=False: PaddlePaddle 3.3.1'in oneDNN yolu Windows'ta hata veriyor (Aşama 0'da görüldü).
    return TextRecognition(model_name=PADDLE_MODEL, model_dir=model_dir, device=device, enable_mkldnn=False)


def flush_denormals():
    """İşlemcide alt normal (sıfıra çok yakın) sayıları sıfır sayar (flush-to-zero), varsa PyTorch üzerinden.

    Neden: ince ayarlı model işlemcide resmî modelden ~3 kat yavaştı; aynı grafik farklı ağırlıklarla yavaşladığı için neden
    alt normal sayılarla hesap. Açınca 12 kırpıntı 22 sn → 2,9 sn, okumalar ve güvenler birebir aynı (14.12.2026 ölçümü).
    Ayar iş parçacığına özgü; sunucu istekleri ayrı iş parçacıklarında çalıştığı için her okumada çağrılır.
    Torch yoksa (Kaggle'daki ayrı Paddle ortamı) hiçbir şey yapmaz; GPU'da etkisi yok.
    """
    try:
        import torch
    except ImportError:
        return
    torch.set_flush_denormal(True)


def read_paddle(model, crops):
    """Kırpıntıları PaddleOCR ile okur. Çıktı: [(metin, güven)], girdiyle aynı sırada."""
    if not crops:
        return []
    flush_denormals()
    return [(r["rec_text"], float(r["rec_score"])) for r in model.predict(crops, batch_size=BATCH_SIZE)]


def read_paddle_topk(model, crops):
    """read_paddle gibi okur; ayrıca her kırpıntının adım başına en olası K karakterini döndürür (ctc.compress).

    Çıktı: [(metin, güven, ids, probs)]. Neden kanca: PaddleX olasılık tablosunu yalnız iç çözücüsüne (post_op) veriyor;
    çözücüyü sarıp tabloyu yakalıyoruz. Sıkıştırma hemen yapılır, yoksa tam tablolar GB'larca bellek tutar.
    """
    from src import ctc
    predictor = model.paddlex_predictor
    original, captured = predictor.post_op, []

    def hook(pred, **kwargs):
        """Olasılık tablosunu sıkıştırıp saklar, sonra özgün çözücüyü çağırır."""
        captured.extend(ctc.compress(p) for p in np.asarray(pred[0]))
        return original(pred, **kwargs)

    predictor.post_op = hook
    try:
        texts = read_paddle(model, crops)
    finally:
        predictor.post_op = original
    return [(text, score, ids, probs) for (text, score), (ids, probs) in zip(texts, captured)]


def paddle_characters(model):
    """Modelin karakter listesi (0: blank). Olasılık tablosundaki sıra numaralarını harfe çevirmek için."""
    return list(model.paddlex_predictor.post_op.character)


def reading_variants(text):
    """Kuralların bir okuma için önerdiği düzeltilmiş metinler (birim hataları, rakama benzeyen harfler, ad düzeltmeleri).

    Neden ayrı: bağlamlı çözmede bu öneriler doğrudan uygulanmaz, CTC ile görüntüye ne kadar uyduklarına bakılır.
    """
    text = normalize_text(text)
    out = {apply_rules(text, MISREAD_RULES), apply_rules(text, REF_FIXES)}
    match = re.match(r"^([+-]?[\dOoQDlI|iZzSsB.,]+)(.*)$", text)
    if match and any(c.isdigit() for c in text):
        out.add(apply_rules(match[1].translate(DIGIT_LOOKALIKES) + match[2], MISREAD_RULES))
    return out - {text}


def nearby_classes(box, components, max_distance=MAX_MATCH_DISTANCE):
    """Yazı kutusunun bağlanabileceği uzaklıktaki eleman sınıfları (match_texts ile aynı sınır)."""
    return {c["sinif"] for c in components
            if box_distance(box, c["kutu"]) <= max_distance * max(c["kutu"][2] - c["kutu"][0], c["kutu"][3] - c["kutu"][1])}


def fits_context(text, classes):
    """Metin yakındaki elemanlardan birine değer ya da ad olarak bağlanabilir mi?"""
    value, reference = parse_value(text), parse_reference(text)
    return bool(value and any(value_fits_class(value, c) for c in classes)) or bool(reference and reference["siniflar"] & classes)


def decode_in_context(text, arrays, characters, classes, margin=CONTEXT_MARGIN):
    """Bağlamlı çözme: okuma yakındaki elemana uymuyorsa CTC adayları arasından uyanı arar.

    Girdi: hazır sistemin okuması, (ids, probs) (ctc.compress), karakter listesi, yakındaki sınıflar, pay. Çıktı: metin.
    Okuma zaten uyuyorsa ya da pay 0 ise dokunulmaz. Neden: yalnız şüpheli okumalarda görüntünün başka bir yorumuna bakılır.
    """
    from src import ctc
    if margin <= 0 or not classes or fits_context(text, classes):
        return text
    scored = ctc.candidates(*arrays, characters, reading_variants)
    return ctc.choose(scored, lambda t: fits_context(t, classes), margin) if scored else text


def load_easyocr(gpu=False):
    """EasyOCR'ın yalnız tanıma modelini yükler (karşılaştırma için)."""
    import easyocr
    return easyocr.Reader(["en"], gpu=gpu, verbose=False, detector=False)


def read_easyocr(reader, crops):
    """Kırpıntıları EasyOCR ile okur. Çıktı: [(metin, güven)]."""
    results = []
    for crop in crops:
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        found = reader.recognize(gray, horizontal_list=[[0, gray.shape[1], 0, gray.shape[0]]], free_list=[])
        results.append((found[0][1], float(found[0][2])) if found else ("", 0.0))
    return results


def pick_rotation(readings):
    """Aynı kırpıntının farklı yönlerdeki okumalarından birini seçer. Girdi: {açı: (metin, güven)}. Çıktı: (metin, güven).

    Dönük okuma ancak en az 2 karakterse yarışır. Neden: tek başına "1" yan yatınca "-" olarak yüksek güvenle okunur.
    """
    candidates = [r for angle, r in readings.items() if angle == 0 or len(normalize_text(r[0])) >= 2]
    return max(candidates, key=lambda r: r[1])


def normalize_text(text):
    """Boşlukları atar ve aynı görünen Unicode karakterleri birleştirir. Karşılaştırma ve ayrıştırma bu biçimde yapılır."""
    return re.sub(r"\s+", "", str(text).translate(SAME_CHARS))


def apply_rules(text, rules):
    """Uyan ilk düzeltme kuralını uygular. Girdi: metin, [(desen, yeni hâli)]. Çıktı: metin."""
    for pattern, fixed in rules:
        if pattern.match(text):
            return pattern.sub(fixed, text)
    return text


def parse_strict(text):
    """Metni düzeltme yapmadan değere çevirir.

    Çıktı: {"value": sayı, "unit": birim veya None, "prefix": ön ek} ya da None. Birimi de ön eki de olmayan sayı (örn. "3")
    değer sayılmaz; bunlar çoğunlukla entegre bacak numarasıdır.
    """
    match = INFIX_RE.match(text)
    if match:
        prefix = "" if match["prefix"] == "R" else match["prefix"]
        unit = "Ω" if match["prefix"] == "R" else match["unit"]
        return {"value": float(f"{match['int']}.{match['frac']}") * PREFIXES[prefix], "unit": unit, "prefix": prefix}
    match = VALUE_RE.match(text)
    if not match or not (match["prefix"] or match["unit"]):
        return None
    number = float(f"{match['sign']}{match['int'] or 0}.{match['frac'] or match['only'] or 0}")
    unit = UNITS[match["unit"]] if match["unit"] else None
    if match["sign"] and unit != "V":  # Neden: işaret yalnız gerilimlerde anlamlı (+5V, -12V).
        return None
    return {"value": number * PREFIXES[match["prefix"]], "unit": unit, "prefix": match["prefix"]}


def parse_value(text):
    """Okunan metni elektriksel değere çevirir; tipik OCR hatalarını düzeltir.

    Girdi: OCR metni. Çıktı: parse_strict ile aynı. Sıra: birim hataları (MISREAD_RULES) → doğrudan ayrıştırma → sayı kısmında
    rakama benzeyen harfler. Metinde gerçek rakam yoksa yalnız LETTER_ONLY_RE'ye uyanlar düzeltilir; yoksa "OUT" gibi yazılar
    sayıya dönüşürdü.
    """
    text = apply_rules(normalize_text(text), MISREAD_RULES)
    parsed = parse_strict(text)
    if parsed:
        return parsed
    letters = LETTER_ONLY_RE.match(text)
    if letters:
        return parse_strict((letters[1] or letters[3]).translate(DIGIT_LOOKALIKES) + (letters[2] or letters[4]))
    if not any(c.isdigit() for c in text):
        return None
    match = re.match(r"^([+-]?[\dOoQDlI|iZzSsB.,]+)(.*)$", text)
    return parse_strict(apply_rules(match[1].translate(DIGIT_LOOKALIKES) + match[2], MISREAD_RULES)) if match else None


def parse_bare(text, class_name):
    """Birimsiz sayıyı elemanın sınıfına göre değere çevirir: direncin yanındaki "470" → 470 Ω, kondansatörün yanındaki "0,1" → 0,1 µF.

    Çıktı: parse_strict ile aynı ya da None. Küçük tam sayılar değer sayılmaz (entegre bacak numarası olabilir).
    """
    match = BARE_RE.match(normalize_text(text))
    number = float(match[0].replace(",", ".")) if match else 0
    digits = re.sub(r"[.,]", "", match[0]).strip("0") if match else ""
    if number <= 0 or len(digits) > MAX_BARE_DIGITS:
        return None
    decimal = not match[0].isdigit()
    if class_name == "resistor" and (decimal or number >= MIN_BARE_OHM):
        return {"value": number, "unit": "Ω", "prefix": ""}
    if class_name.startswith("capacitor") and decimal and number <= MAX_BARE_MICROFARAD:
        return {"value": number * PREFIXES["µ"], "unit": "F", "prefix": "µ"}
    return None


def read_value(text, class_name):
    """Bir elemana bağlanmış yazının değeri: birimliyse parse_value, değilse parse_bare."""
    return parse_value(text) or parse_bare(text, class_name)


def same_value(a, b, tolerance=1e-6):
    """İki değer aynı mı? Birimlerden biri yazılmamışsa yalnız sayı karşılaştırılır ("10K" ile "10kΩ" aynıdır)."""
    if a is None or b is None:
        return False
    units_ok = a["unit"] is None or b["unit"] is None or a["unit"] == b["unit"]
    return units_ok and abs(a["value"] - b["value"]) <= tolerance * max(abs(a["value"]), abs(b["value"]), 1e-30)


def parse_reference(text):
    """Eleman adını (R1, C2) ayrıştırır. Çıktı: {"ad": düzeltilmiş ad, "siniflar": uygun sınıflar}; ad değilse None."""
    match = REF_RE.match(apply_rules(normalize_text(text), REF_FIXES))
    if not match or match["letters"].upper() not in REF_CLASSES:
        return None
    letters = match["letters"].upper()
    return {"ad": letters + match["number"], "siniflar": REF_CLASSES[letters]}


def value_fits_class(value, class_name):
    """Değerin birimi (yoksa ön eki) bu eleman sınıfına uyuyor mu?"""
    expected = CLASS_UNIT.get(class_name)
    if expected is None:
        return False
    return value["unit"] == expected if value["unit"] else expected in PREFIX_UNITS.get(value["prefix"], set())


def box_distance(a, b, metric="kenar"):
    """İki kutu arası uzaklık. "kenar": kutuların en yakın kenarları (değiyorsa 0); "merkez": merkezler arası."""
    if metric == "merkez":
        return float(np.hypot((a[0] + a[2] - b[0] - b[2]) / 2, (a[1] + a[3] - b[1] - b[3]) / 2))
    return float(np.hypot(max(b[0] - a[2], a[0] - b[2], 0), max(b[1] - a[3], a[1] - b[3], 0)))


def candidate_pairs(texts, components, metric="kenar", max_distance=MAX_MATCH_DISTANCE):
    """Türü uyan ve yeterince yakın (yazı, eleman) çiftleri. Çıktı: [(uzaklık, merkez uzaklığı, i, j, tür)].

    Tür: değerin birimi elemana uyuyorsa "deger", ad harfi elemanın sınıfına uyuyorsa "ad"; ikisi de değilse aday olmaz.
    """
    pairs = []
    for i, text in enumerate(texts):
        value, reference = parse_value(text["metin"]), parse_reference(text["metin"])
        for j, comp in enumerate(components):
            kind = "deger" if value and value_fits_class(value, comp["sinif"]) else                    "ad" if reference and comp["sinif"] in reference["siniflar"] else None
            x1, y1, x2, y2 = comp["kutu"]
            if kind and box_distance(text["kutu"], comp["kutu"]) <= max_distance * max(x2 - x1, y2 - y1):
                pairs.append((box_distance(text["kutu"], comp["kutu"], metric),
                              box_distance(text["kutu"], comp["kutu"], "merkez"), i, j, kind))
    return pairs


def assign_greedy(pairs):
    """En yakın çiftten başlayarak atar (eşitlikte merkezi yakın olan önce). Çıktı: [(i, j, tür, uzaklık)]."""
    used_texts, used_slots, chosen = set(), set(), []
    for distance, _, i, j, kind in sorted(pairs):
        if i not in used_texts and (j, kind) not in used_slots:
            used_texts.add(i)
            used_slots.add((j, kind))
            chosen.append((i, j, kind, distance))
    return chosen


def assign_global(pairs):
    """Bütün atamaları birlikte seçer: önce bağlanan yazı sayısı en çok, sonra toplam uzaklık en az (Macar algoritması).

    Neden: açgözlü yöntem alt alta dizili benzer elemanlarda (D1, D2, D3) bir yanlış seçimle bütün sırayı kaydırıyor.
    Yöntem: satırlar yazılar, sütunlar (eleman, tür) yuvaları + her yazı için bir "bağlanmadı" sütunu. Bağlanmamanın bedeli
    bütün gerçek uzaklıklardan büyük seçilir; böylece önce eşleşme sayısı, sonra toplam uzaklık en iyilenir.
    """
    from scipy.optimize import linear_sum_assignment
    if not pairs:
        return []
    distance = {(i, j, kind): d for d, _, i, j, kind in pairs}
    texts, slots = sorted({p[2] for p in pairs}), sorted({(p[3], p[4]) for p in pairs})
    row, col = {t: k for k, t in enumerate(texts)}, {s: k for k, s in enumerate(slots)}
    cost = np.full((len(texts), len(slots) + len(texts)), FORBIDDEN_COST)
    for d, center, i, j, kind in pairs:
        cost[row[i], col[(j, kind)]] = d + TIE_WEIGHT * center
    unmatched = 1 + 2 * cost[cost < FORBIDDEN_COST].max()  # Her gerçek atamadan pahalı.
    cost[:, len(slots):][np.diag_indices(len(texts))] = unmatched
    rows, cols = linear_sum_assignment(cost)
    return [(texts[r], *slots[c], distance[(texts[r], *slots[c])]) for r, c in zip(rows, cols) if c < len(slots)]


def bare_matches(texts, components, matches, max_distance=MAX_MATCH_DISTANCE):
    """Boşta kalan birimsiz sayıları, en yakın elemanları direnç ya da kondansatörse ve değeri yoksa ona bağlar: [(i, j, "deger", uzaklık)].

    Neden ikinci geçiş: birimli yazılar önce yerleşsin. Neden yalnız en yakın eleman: başka bir elemanın numarası alınmasın.
    """
    used, filled = {m[0] for m in matches}, {m[1] for m in matches if m[2] == "deger"}
    found = []
    for i, text in enumerate(texts):
        if i in used or not components or not BARE_RE.match(normalize_text(text["metin"])):
            continue
        j = min(range(len(components)), key=lambda k: box_distance(text["kutu"], components[k]["kutu"]))
        x1, y1, x2, y2 = components[j]["kutu"]
        distance = box_distance(text["kutu"], components[j]["kutu"])
        if j not in filled and distance <= max_distance * max(x2 - x1, y2 - y1) and parse_bare(text["metin"], components[j]["sinif"]):
            found.append((distance, i, j))
    chosen = {}
    for distance, i, j in sorted(found):
        chosen.setdefault(j, (i, j, "deger", distance))
    return list(chosen.values())


def match_texts(texts, components, metric="kenar", max_distance=MAX_MATCH_DISTANCE, method=MATCH_METHOD):
    """Yazıları elemanlara atar.

    Girdi: texts = [{"kutu", "metin"}], components = [{"kutu", "sinif"}], method = "genel" ya da "acgozlu".
    Çıktı: [{"yazi": i, "eleman": j, "tur": "deger"/"ad", "uzaklik": piksel}]. Her yazı bir elemana, her elemana en çok
    bir değer ve bir ad gider.
    """
    pairs = candidate_pairs(texts, components, metric, max_distance)
    chosen = assign_global(pairs) if method == "genel" else assign_greedy(pairs)
    chosen = chosen + bare_matches(texts, components, chosen, max_distance)
    return [{"yazi": i, "eleman": j, "tur": kind, "uzaklik": round(d, 1)} for i, j, kind, d in sorted(chosen)]


def format_value(value, class_name):
    """Değeri okunur yazar: 4700 ve resistor → "4.7 kΩ". Girdi: parse_value çıktısı, eleman sınıfı (yazılmamış birim için)."""
    number, unit = value["value"], value["unit"] or CLASS_UNIT.get(class_name, "")
    for prefix in ("G", "M", "k", "", "m", "µ", "n", "p"):
        # 0.9999: kayan nokta yüzünden 1e-06'nın biraz altında kalan 1 µ, "1000 n" yazılmasın.
        if abs(number) >= PREFIXES[prefix] * 0.9999:
            return f"{number / PREFIXES[prefix]:.4g} {prefix}{unit}"
    return f"{number:.4g} {unit}"


def read_texts(model, image_bgr, detections, margin=CONTEXT_MARGIN):
    """Tespitlerdeki text kutularını PaddleOCR ile okur. Çıktı: [{"kutu", "metin", "guven"}].

    margin > 0 ise yakındaki elemana uymayan okumalar bağlamlı çözülür (decode_in_context); olasılık tablosu seçilen yönün
    okumasından alınır (değerlendirmedeki chosen_angle ile aynı kural).
    """
    boxes = [d["kutu"] for d in detections if d["sinif"] == "text"]
    views = [rotations(crop_text(image_bgr, box)) for box in boxes]
    crops = [crop for view in views for crop in view.values()]
    flat = iter(read_paddle_topk(model, crops) if margin > 0 else [(*r, None, None) for r in read_paddle(model, crops)])
    components = [d for d in detections if d["sinif"] not in NOT_COMPONENTS]
    characters = paddle_characters(model) if margin > 0 and crops else None
    texts = []
    for box, view in zip(boxes, views):
        results = {angle: next(flat) for angle in view}
        text, confidence = pick_rotation({angle: r[:2] for angle, r in results.items()})
        if margin > 0:
            angle = next(a for a, r in results.items() if r[:2] == (text, confidence))
            text = decode_in_context(text, results[angle][2:], characters, nearby_classes(box, components), margin)
        texts.append({"kutu": box, "metin": text, "guven": round(confidence, 3)})
    return texts


def assign_values(texts, detections):
    """Okunan yazıları elemanlara bağlar.

    Çıktı: (elemanlar, bağlanmayan metinler). Eleman: {"no", "sinif", "kutu", "ad", "deger", "yazilar"}. "yazilar" ham okumaları ve
    kutularını tutar. Neden: düzeltme kuralları yanılabilir; kullanıcı OCR'ın gerçekte ne okuduğunu da görebilmeli.
    """
    components = [d for d in detections if d["sinif"] not in NOT_COMPONENTS]
    rows, matches = {}, match_texts(texts, components)
    for match in matches:
        comp, text = components[match["eleman"]], texts[match["yazi"]]
        row = rows.setdefault(match["eleman"], {"sinif": comp["sinif"], "kutu": comp["kutu"], "ad": None, "deger": None, "yazilar": []})
        row[match["tur"]] = parse_reference(text["metin"])["ad"] if match["tur"] == "ad" else \
            format_value(read_value(text["metin"], comp["sinif"]), comp["sinif"])
        row["yazilar"].append(text)
    ordered = sorted(rows.values(), key=lambda r: (r["sinif"], r["ad"] or "~"))  # "~": adsızlar sınıfın sonuna gelsin
    used = {m["yazi"] for m in matches}
    return [{"no": i, **row} for i, row in enumerate(ordered, 1)], [t["metin"] for i, t in enumerate(texts) if i not in used and t["metin"]]
