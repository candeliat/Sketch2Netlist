"""Aşama 4b — Eğitim kümesine ek veri: Digitize-HCD çizimleri ve sentetik (kopyala-yapıştır) görüntüler. Kaggle'da çalışır.

Neden: op-amp, DC/AC kaynak, lamba gibi sınıflarda eğitim örneği az ve testteki başarı düşük. Yalnız EĞİTİM kümesine eklenir;
doğrulama ve test görüntüleri önceki deneylerle aynı kalır, sonuçlar doğrudan karşılaştırılabilir.
"""
import json
import random
import re
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

# Digitize-HCD sınıfı → bizim sınıf. "V-DC (one port)" besleme oku: CGHD'de açık uç (terminal) ve yanında "+12V" yazısı karşılığı.
# Akım kaynağı için sınıfımız yok → other_component (CGHD eşlemesinde de öyle). Zener CGHD eşlemesinde de diyot.
HCD_MAP = {"BJT-NPN": "transistor.bjt", "BJT-PNP": "transistor.bjt", "Capacitor": "capacitor.unpolarized", "Diode": "diode",
           "GND": "gnd", "I-AC": "other_component", "I-DC": "other_component", "Inductor": "inductor", "MOSFET-N": "transistor.fet",
           "MOSFET-P": "transistor.fet", "Op-Amp": "operational_amplifier", "Resistor": "resistor", "V-AC": "voltage.ac",
           "V-DC": "voltage.dc", "V-DC (one port)": "terminal", "Wire Crossover": "crossover", "Zener Diode": "diode"}
# Akım kaynağı deneyi (Kaggle 15): iki yeni sınıf. CGHD'de akım kaynağı etiketi hiç yok, örneklerin tümü HCD'den gelir.
CURRENT_MAP = {**HCD_MAP, "I-AC": "current.ac", "I-DC": "current.dc"}
HOLDOUT_SPLIT = "hcd_val"  # Eğitime girmeyen HCD çizimlerinin klasör adı (images/hcd_val, labels/hcd_val).
# HCD'de etiketlenmemiş sınıflar, önceki modelimize işaretletilir. Neden: etiketsiz bırakılan nesneyi model "arka plan" öğrenirdi.
PSEUDO_CLASSES = {"junction", "terminal", "crossover"}
PSEUDO_CONF = 0.5         # Sözde etiket için güven eşiği. Neden uygulamadaki 0,25'ten yüksek: yanlış etiket, eksik etiketten zararlı.
PSEUDO_MAX_OVERLAP = 0.2  # Elle konmuş bir kutuyla bu kadar örtüşen sözde etiket atılır (aynı nesne iki kez sayılmasın).
MAX_SIDE, JPEG_QUALITY = 1600, 92  # Uzun kenar sınırı CGHD hazırlığıyla aynı (max_image_side).

# Sentetik: az örnekli sınıfların gerçek çizimleri başka eğitim görüntülerinin boş yerlerine yapıştırılır.
RARE_CLASSES = ("operational_amplifier", "voltage.dc", "voltage.ac", "voltage.battery", "lamp", "diode.light_emitting",
                "capacitor.polarized", "switch", "transistor.fet")
SYNTHETIC_IMAGES = 1500   # Üretilecek görüntü sayısı. Neden: ~2.300 gerçek görüntünün altında kalsın, gerçek veri çoğunlukta olsun.
PASTES_PER_IMAGE = 4
PLACE_TRIES = 40          # Boş yer için deneme sayısı; bulunamazsa o yapıştırma atlanır.
SCALE_RANGE = (0.8, 1.3)  # Hedef görüntünün ortanca eleman boyuna göre ölçek.
MIN_CROP_PX = 24          # Bundan küçük kırpıntılar büyütülünce bulanık kalıyor.
CROP_PAD = 0.04           # Kırpıntıya kutunun dışından eklenen pay (çizgi ucu kesilmesin).
# Kırpıntıdaki kâğıt rengi bu pencerede (uzun kenarın oranı) tahmin edilir. Neden tek renk yetmez: gölgeli kırpıntı, yapıştırıldığı
# yerde dikdörtgen leke bırakıyordu (deneme koşusunda görüldü); model sembol yerine lekeyi öğrenebilirdi.
PAPER_KERNEL_RATIO = 0.2
PAPER_LEVEL = 0.85        # Kâğıdın bu oranından açık pikseller kâğıt sayılır.
SEED = 0


def write_label(path, boxes, size):
    """Kutuları YOLO etiket dosyasına yazar. boxes: [(sınıf no, x1, y1, x2, y2)], size: (en, boy)."""
    w, h = size
    lines = [f"{c} {(a + x) / 2 / w:.6f} {(b + y) / 2 / h:.6f} {(x - a) / w:.6f} {(y - b) / h:.6f}" for c, a, b, x, y in boxes]
    Path(path).write_text("\n".join(lines), encoding="utf-8")


def read_label(path, size):
    """YOLO etiket dosyasını piksel kutularına çevirir. Çıktı: [(sınıf no, x1, y1, x2, y2)]."""
    w, h = size
    rows = [list(map(float, line.split())) for line in Path(path).read_text().splitlines() if line.strip()]
    return [(int(c), (x - a / 2) * w, (y - b / 2) * h, (x + a / 2) * w, (y + b / 2) * h) for c, x, y, a, b in rows]


def overlap(a, b):
    """İki kutunun kesişiminin küçük olan kutunun alanına oranı."""
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    return w * h / max(1.0, min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1])))


def pseudo_boxes(model, image, names, manual):
    """Önceki modelin PSEUDO_CLASSES tahminlerinden, elle konmuş kutularla örtüşmeyenler. Çıktı: [(sınıf no, x1, y1, x2, y2)]."""
    result = model.predict(image, imgsz=1280, conf=PSEUDO_CONF, max_det=1000, verbose=False)[0]
    out = []
    for box, c in zip(result.boxes.xyxy.tolist(), result.boxes.cls.tolist()):
        name = result.names[int(c)]
        if name in PSEUDO_CLASSES and all(overlap(box, m[1:]) < PSEUDO_MAX_OVERLAP for m in manual):
            out.append((names.index(name), *box))
    return out


def add_classes(yaml_path, new_names):
    """dataset.yaml'ın sınıf listesinin SONUNA yeni sınıflar ekler. Çıktı: yeni ad listesi. Neden sona: eski etiket numaraları değişmesin."""
    import yaml
    cfg = yaml.safe_load(Path(yaml_path).read_text(encoding="utf-8"))
    names = list(cfg["names"].values()) if isinstance(cfg["names"], dict) else list(cfg["names"])
    names += [n for n in new_names if n not in names]
    cfg.update(names=dict(enumerate(names)), nc=len(names))
    Path(yaml_path).write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return names


def holdout_files(file_names, ratio):
    """Eğitime girmeyecek HCD dosyaları: çizim numarasına göre sondaki ratio kadarı. Çıktı: küme.

    Neden rastgele değil: aynı devrenin çizimleri uzak numaralarda yineleniyor, ardışık çizimler aynı elden çıkmış olabilir; blok ayırmak
    aynı çizerin iki tarafa düşmesini azaltır. Çizer bilgisi veri setinde yok, bu yüzden tam çizer ayrımı garanti değildir.
    """
    ordered = sorted(file_names, key=lambda n: (int(re.findall(r"\d+", Path(n).stem)[-1]), n))
    return set(ordered[len(ordered) - round(ratio * len(ordered)):])


def add_hcd(source, data, names, weights, text_index, mapping=HCD_MAP, holdout=0.0):
    """Digitize-HCD'yi eğitim kümesine ekler (hcd_*.jpg). Girdi: veri setinin kökü, YOLO klasörü, sınıf adları, önceki best.pt.

    mapping: HCD sınıfı → bizim sınıf. holdout: eğitime değil HOLDOUT_SPLIT klasörüne yazılacak oran (0 = hepsi eğitime).
    Çıktı: {sınıf: eğitime eklenen kutu}. Yazı kutuları text_annotations.json'dan gelir ("text" sınıfı).
    """
    from ultralytics import YOLO
    model, counts = YOLO(str(weights)), defaultdict(int)
    folder = next(Path(source).rglob("component_annotations.json")).parent
    coco = json.loads((folder / "component_annotations.json").read_text(encoding="utf-8"))
    texts = {t["file_name"]: t["instances"] for t in
             json.loads((folder / "text_annotations.json").read_text(encoding="utf-8"))["data_list"]}
    categories = {c["id"]: names.index(mapping[c["name"]]) for c in coco["categories"]}
    marks = defaultdict(list)
    for a in coco["annotations"]:
        x, y, w, h = a["bbox"]
        marks[a["image_id"]].append((categories[a["category_id"]], x, y, x + w, y + h))
    held = holdout_files([i["file_name"] for i in coco["images"]], holdout)
    for split in ("train", *([HOLDOUT_SPLIT] if held else [])):
        for kind in ("images", "labels"):
            (data / kind / split).mkdir(parents=True, exist_ok=True)
    for info in coco["images"]:
        image = cv2.imread(str(folder / "Circuit Diagram Images" / info["file_name"]))
        boxes = marks[info["id"]] + [(text_index, *t["bbox"]) for t in texts.get(info["file_name"], [])]
        scale = min(1.0, MAX_SIDE / max(image.shape[:2]))
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        boxes = [(c, *(v * scale for v in b)) for c, *b in boxes]
        boxes += pseudo_boxes(model, image, names, [b for b in boxes if b[0] != text_index])
        stem, split = f"hcd_{Path(info['file_name']).stem}", HOLDOUT_SPLIT if info["file_name"] in held else "train"
        cv2.imwrite(str(data / "images" / split / f"{stem}.jpg"), image, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        write_label(data / "labels" / split / f"{stem}.txt", boxes, image.shape[1::-1])
        for box in boxes if split == "train" else ():
            counts[names[box[0]]] += 1
    return dict(counts)


def collect_crops(data, names):
    """Az örnekli sınıfların eğitimdeki yerleri. Çıktı: {sınıf no: [(görüntü yolu, kutu)]} (yalnız eğitim çizerleri)."""
    rare, crops = {names.index(n) for n in RARE_CLASSES}, defaultdict(list)
    for label in sorted((data / "labels/train").glob("*.txt")):
        path = data / "images/train" / f"{label.stem}.jpg"
        lines = label.read_text().splitlines()
        if not any(int(line.split()[0]) in rare for line in lines if line.strip()):
            continue
        h, w = cv2.imread(str(path)).shape[:2]
        for c, *box in read_label(label, (w, h)):
            if c in rare and min(box[2] - box[0], box[3] - box[1]) >= MIN_CROP_PX:
                crops[c].append((path, box))
    return crops


def ink_layer(path, box, size, turns):
    """Kırpıntının kâğıda göre geçirgenliği (0-1, HxWx3): mürekkep koyu, kâğıt 1. Neden bölme: kâğıt rengi ve gölgesi taşınmasın."""
    image = cv2.imread(str(path))
    pad = CROP_PAD * max(box[2] - box[0], box[3] - box[1])
    x1, y1, x2, y2 = (int(v) for v in (max(0, box[0] - pad), max(0, box[1] - pad), box[2] + pad, box[3] + pad))
    crop = image[y1:y2, x1:x2].astype(np.float32)
    size_px = max(3, int(PAPER_KERNEL_RATIO * max(crop.shape[:2])) | 1)
    kernel = np.ones((size_px, size_px), np.uint8)
    paper = cv2.blur(cv2.morphologyEx(crop, cv2.MORPH_CLOSE, kernel), (size_px, size_px))  # çizgileri silip yerel kâğıt rengini bırakır
    layer = np.clip(crop / np.maximum(paper, 1), 0, 1)
    layer = np.where(layer.min(axis=2, keepdims=True) > PAPER_LEVEL, 1.0, layer)  # kâğıt dokusu tamamen saydam
    scale = size / max(layer.shape[:2])
    layer = cv2.resize(layer.astype(np.float32), None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    return np.rot90(layer, turns).copy()


def free_place(rng, boxes, size, shape):
    """Hiçbir kutuyla örtüşmeyen rastgele sol üst köşe; bulunamazsa None. size: (en, boy), shape: hedef görüntü."""
    h, w = shape[:2]
    if size[0] >= w or size[1] >= h:
        return None
    for _ in range(PLACE_TRIES):
        x, y = rng.randrange(w - size[0]), rng.randrange(h - size[1])
        if all(overlap((x, y, x + size[0], y + size[1]), b[1:]) == 0 for b in boxes):
            return x, y
    return None


def paste_one(rng, image, boxes, crops, side):
    """Bir kırpıntıyı görüntüye çarparak yapıştırır. Çıktı: yeni kutu ya da None. Sınıf, sınıflar arasında eşit olasılıkla seçilir."""
    c = rng.choice(sorted(crops))
    path, box = rng.choice(crops[c])
    layer = ink_layer(path, box, side * rng.uniform(*SCALE_RANGE), rng.randrange(4))
    h, w = layer.shape[:2]
    place = free_place(rng, boxes, (w, h), image.shape)
    if place is None:
        return None
    x, y = place
    region = image[y:y + h, x:x + w]
    image[y:y + h, x:x + w] = (region * layer).astype(np.uint8)
    return (c, x, y, x + w, y + h)


def add_synthetic(data, names, text_index):
    """Eğitim görüntülerinin boş yerlerine az örnekli elemanlar yapıştırıp sen_*.jpg olarak ekler. Çıktı: {sınıf: eklenen kutu}."""
    rng, crops, counts = random.Random(SEED), collect_crops(data, names), defaultdict(int)
    sources = sorted((data / "images/train").glob("*.jpg"))
    small = {names.index(n) for n in ("junction", "terminal", "crossover")} | {text_index}
    for k, path in enumerate(rng.choices(sources, k=SYNTHETIC_IMAGES)):
        image = cv2.imread(str(path))
        boxes = read_label(data / "labels/train" / f"{path.stem}.txt", image.shape[1::-1])
        sides = [max(b[3] - b[1], b[4] - b[2]) for b in boxes if b[0] not in small]
        if not sides:
            continue
        for _ in range(PASTES_PER_IMAGE):
            new = paste_one(rng, image, boxes, crops, float(np.median(sides)))
            if new:
                boxes.append(new)
                counts[names[new[0]]] += 1
        cv2.imwrite(str(data / "images/train" / f"sen_{k}.jpg"), image, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        write_label(data / "labels/train" / f"sen_{k}.txt", boxes, image.shape[1::-1])
    return dict(counts)


def preview(data, prefix, out, names, count=8):
    """Eklenen görüntülerden kutulu örnekler kaydeder (gözle denetim için)."""
    for path in sorted((data / "images/train").glob(f"{prefix}*.jpg"))[:count]:
        image = cv2.imread(str(path))
        for c, *b in read_label(data / "labels/train" / f"{path.stem}.txt", image.shape[1::-1]):
            x1, y1, x2, y2 = map(int, b)
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(image, names[c][:12], (x1, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 60, 0), 1)
        cv2.imwrite(str(Path(out) / f"onizleme_{path.stem}.jpg"), image)
