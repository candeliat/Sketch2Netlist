"""Aşama 6 — Kablo bağlantılarının değerlendirmesi.

Referans: CGHD'nin kendi çizgi maskesi ve eleman poligonlarından üretilen bağlantılar (cghd_ref.py, circuit-digitization,
MIT). Yazarların ölçümüne göre insan etiketiyle uyumu F1 ≈ 0,97; yani elle etiketlemeye yakın, ama kusursuz değil.
Ölçüt: aynı düğümü paylaşan ELEKTRİKSEL eleman çiftleri üzerinden precision / recall / F1 (yayımlanan çalışmayla aynı).
Kaggle kısmı (komut satırı): python -m src.wires_eval hazirla | referans | yolo | tahmin
Yerel kısım: puanla (ayarlar doğrulama çizerlerinde seçilir, test bir kez ölçülür).
"""
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src import ocr_eval, wires

DATA = Path(os.environ.get("WIRES_DATA", "/tmp/tel_veri"))
OUT = Path(os.environ.get("WIRES_OUT", "/kaggle/working/asama6"))
LIMIT = int(os.environ.get("WIRES_LIMIT", 0))  # 0 = hepsi; deneme sürümünde küçük tutulur.
SPLITS = ("val", "test")
IOU_MATCH = 0.3  # Referans poligonu ile kutunun eşleşme eşiği. Neden 0,3: poligonlar kaba çizilmiş (yazarlarla aynı eşik).
# Denenen ayarlar: (kesişim elemanı verilsin mi, tel çıkarıcının girdisi).
VARIANTS = [(True, "gri"), (False, "gri"), (True, "ikili"), (False, "ikili"), (True, "ikili_temiz"), (False, "ikili_temiz")]
# Ana tespit modelini eğiten not defteri (models/best.pt = Kaggle 3).
MAIN_DETECTOR_KERNEL = "kaggle-3-egitim-1280"
YOLO_CONF = 0.25      # Uygulamadaki eşikle aynı.
REVISION2 = wires.THIRD_PARTY / "wire_detection" / "benchmark" / "revision2"


def rows():
    """Maskesi ve poligonu olan doğrulama/test görüntüleri (manifest satırları)."""
    manifest, _ = ocr_eval.read_manifest()
    chosen = manifest[manifest.segmentation.notna() & manifest.instances.notna() & manifest.split.isin(SPLITS)]
    return chosen.head(LIMIT) if LIMIT else chosen


def prepare():
    """Görüntü, maske ve poligon dosyalarını Zenodo zip'inden indirir (klasör yapısı korunur)."""
    from src import zenodo_zip
    OUT.mkdir(parents=True, exist_ok=True)
    chosen = rows()
    start = time.time()
    size = zenodo_zip.download([*chosen.image, *chosen.segmentation, *chosen.instances], DATA)
    chosen.to_csv(OUT / "goruntuler.csv", index=False)
    print(len(chosen), "görüntü", f"{size / 1e6:.0f} MB", f"{(time.time() - start) / 60:.1f} dk", chosen.split.value_counts().to_dict())


def frame_candidates(box, mask_wh, effective_wh):
    """Maske çerçevesindeki kutunun bizim görüntü çerçevemizdeki olası karşılıkları: {ad: kutu}.

    Neden birden çok: bazı fotoğraflar EXIF ile dönük ve maskenin hangi yönde kaydedildiği belli değil (Aşama 3'te de
    görüldü). Doğru dönüşüm puanlamada gerçek kutularla en çok eşleşen olarak seçilir (choose_frame).
    """
    (w, h), (ew, eh) = mask_wh, effective_wh
    x1, y1, x2, y2 = box
    out = {}
    if (w, h) == (ew, eh):
        out["ayni"] = [x1, y1, x2, y2]
        out["180"] = [w - x2, h - y2, w - x1, h - y1]
    if (h, w) == (ew, eh):
        out["saat"] = [h - y2, x1, h - y1, x2]       # 90° saat yönünde
        out["ters_saat"] = [y1, w - x2, y2, w - x1]  # 90° saat yönünün tersine
    return out


def reference_one(row):
    """Tek görüntünün referans bağlantıları. Çıktı: {"nets", "elemanlar": [{"etiket", "kutu", "elektriksel"}], "temiz"}."""
    sys.path.insert(0, str(REVISION2))
    from cghd_common import is_electrical  # noqa: E402 — hazır kodun düz içe aktarma biçimi
    from cghd_ref import PARAMS, build_reference  # noqa: E402
    shapes_json = json.loads((DATA / row.instances).read_text(encoding="utf-8"))
    shapes = [{"label": s["label"], "points": np.asarray(s["points"], dtype=np.float64)} for s in shapes_json["shapes"]
              if np.asarray(s["points"]).ndim == 2 and len(s["points"]) >= 3]
    mask = cv2.imread(str(DATA / row.segmentation), cv2.IMREAD_GRAYSCALE) <= 127
    result = build_reference(shapes, mask, PARAMS)
    elements = []
    for s in shapes:
        x1, y1 = s["points"].min(axis=0)
        x2, y2 = s["points"].max(axis=0)
        elements.append({"etiket": s["label"], "elektriksel": bool(is_electrical(s["label"])),
                         "kutu": [float(x1), float(y1), float(x2), float(y2)]})
    return {"nets": [sorted(int(i) for i in net) for net in result["nets"]], "elemanlar": elements,
            "temiz": bool(result["clean"]), "maske_boyutu": list(mask.shape[::-1])}


def build_references():
    """Bütün görüntülerin referanslarını referans.json'a yazar."""
    out = {}
    for row in pd.read_csv(OUT / "goruntuler.csv").itertuples():
        out[row.yolo_name] = reference_one(row)
        r = out[row.yolo_name]
        print(row.yolo_name, "düğüm", len(r["nets"]), "temiz", r["temiz"], "maske", r["maske_boyutu"],
              "etkin", [int(row.eff_w), int(row.eff_h)], flush=True)
    (OUT / "referans.json").write_text(json.dumps(out), encoding="utf-8")


def truth_detections(meta, mapping, name):
    """Görüntünün gerçek (XML) kutuları, bizim sınıf adlarıyla. Çıktı: [{"sinif", "kutu"}]."""
    import xml.etree.ElementTree as ET
    out = []
    for obj in ET.fromstring(meta.read(f"voc_annotations/{name}.xml")).iter("object"):
        target = mapping["mapping"].get(obj.findtext("name"), mapping["other_class"])
        if target:
            out.append({"sinif": target, "kutu": [float(obj.findtext(f"bndbox/{k}")) for k in ("xmin", "ymin", "xmax", "ymax")]})
    return out


def find_weights(kernel):
    """Adı verilen Kaggle not defterinin eğittiği tespit modelini bulur; 1 tane değilse durur (yanlış model ölçülmesin).

    Neden adla: girdilerde birden çok eğitim (ana model + akım kaynağı modeli) olabiliyor; "ilk bulunan" rastgele seçerdi.
    """
    found = [p for p in ocr_eval.INPUT.rglob("best.pt") if "egitim_ciktilari" in str(p) and kernel in str(p)]
    if len(found) != 1:
        raise RuntimeError(f"{kernel}: 1 model beklenirken {len(found)} bulundu")
    return found[0]


def run_yolo():
    """Görüntülerde eğitilmiş YOLO modelini çalıştırır. Çıktı: yolo_kutular.json {görüntü: [{"sinif", "kutu", "guven"}]}."""
    from ultralytics import YOLO
    model, out = YOLO(str(find_weights(MAIN_DETECTOR_KERNEL))), {}
    ocr_eval.DATA = DATA
    for row in pd.read_csv(OUT / "goruntuler.csv").itertuples():
        result = model.predict(ocr_eval.load_image(row), imgsz=ocr_eval.YOLO_IMG_SIZE, conf=YOLO_CONF, max_det=1000,
                               verbose=False)[0]
        out[row.yolo_name] = [{"sinif": result.names[int(c)], "kutu": b, "guven": round(s, 3)} for b, c, s in
                              zip(result.boxes.xyxy.tolist(), result.boxes.cls.tolist(), result.boxes.conf.tolist())]
    (OUT / "yolo_kutular.json").write_text(json.dumps(out), encoding="utf-8")
    print("yolo", len(out), "görüntü", sum(map(len, out.values())), "tespit")


def predict():
    """Her görüntü × kutu kaynağı × ayar için düğümleri çıkarır. Çıktı: tahmin.json (tespitler, düğümler, süre)."""
    _, meta = ocr_eval.read_manifest()
    mapping = json.loads(meta.read("class_mapping.json"))
    detected = json.loads((OUT / "yolo_kutular.json").read_text(encoding="utf-8"))
    ocr_eval.DATA, out = DATA, {}
    for row in pd.read_csv(OUT / "goruntuler.csv").itertuples():
        image = ocr_eval.load_image(row)
        # Girdi görüntüsü görüntü başına bir kez hesaplanır (önceden her ayar ve kutu kaynağı için tekrarlanıyordu: 4 kat süre).
        start = time.time()
        prepared = {name: wires.wire_input(image, name) for name in {source for _, source in VARIANTS}}
        prepare_time = round(time.time() - start, 2)
        for source, dets in (("gercek", truth_detections(meta, mapping, row.yolo_name)), ("yolo", detected[row.yolo_name])):
            for crossover, wire_source in VARIANTS:
                start = time.time()
                try:
                    result = wires.extract_nets(image, dets, crossover, wire_source, prepared[wire_source])
                    nodes = {str(k): v for k, v in result["dugumler"].items()}
                except Exception as error:  # noqa: BLE001 — tek görüntünün hatası bütün ölçümü durdurmasın; kaydedilir
                    nodes, error_text = None, repr(error)[:200]
                else:
                    error_text = ""
                key = f"{row.yolo_name}|{source}|{int(crossover)}|{wire_source}"
                out[key] = {"tespitler": dets, "dugumler": nodes, "hata": error_text, "sure": round(time.time() - start, 2),
                            "girdi_sure": prepare_time}
        print(row.yolo_name, "tamam", flush=True)
    (OUT / "tahmin.json").write_text(json.dumps(out), encoding="utf-8")


def is_electrical(class_name):
    """Bizim sınıf elektriksel mi? Referansla aynı kural: SPICE'ta karşılığı olan önekler (R, C, L, V, D, Q, U)."""
    from wire_detection.core.component_classes import COMPONENT_TYPES, PREFIX_MAP, SIMULATABLE_PREFIXES
    type_name = COMPONENT_TYPES.get(wires.CLASS_IDS.get(class_name, -1), "")
    return PREFIX_MAP.get(type_name) in SIMULATABLE_PREFIXES


def match_boxes(reference_boxes, predicted_boxes, threshold=IOU_MATCH):
    """IoU ile bire bir eşleme (Macar algoritması). Girdi: iki kutu listesi. Çıktı: {tahmin sırası: referans sırası}."""
    from scipy.optimize import linear_sum_assignment
    if not reference_boxes or not predicted_boxes:
        return {}
    a, b = np.asarray(reference_boxes, float), np.asarray(predicted_boxes, float)
    size = np.clip(np.minimum(a[:, None, 2:], b[None, :, 2:]) - np.maximum(a[:, None, :2], b[None, :, :2]), 0, None)
    inter = size.prod(axis=2)
    iou = inter / ((a[:, 2:] - a[:, :2]).prod(1)[:, None] + (b[:, 2:] - b[:, :2]).prod(1)[None] - inter + 1e-9)
    rows_, cols = linear_sum_assignment(-iou)
    return {int(c): int(r) for r, c in zip(rows_, cols) if iou[r, c] >= threshold}


def reference_elements(reference, frame, effective_wh):
    """Referansın elektriksel elemanları seçilen çerçevede: {referans sırası: kutu}."""
    out = {}
    for index, element in enumerate(reference["elemanlar"]):
        if element["elektriksel"]:
            box = frame_candidates(element["kutu"], reference["maske_boyutu"], effective_wh).get(frame)
            if box is not None:
                out[index] = box
    return out


def choose_frame(reference, truth_dets, effective_wh):
    """Gerçek kutularla en çok eşleşen çerçeve dönüşümünü seçer. Çıktı: (ad, eşleşen sayısı)."""
    truth_boxes = [d["kutu"] for d in truth_dets if is_electrical(d["sinif"])]
    names = frame_candidates([0, 0, 1, 1], reference["maske_boyutu"], effective_wh)
    scores = {name: len(match_boxes(list(reference_elements(reference, name, effective_wh).values()), truth_boxes))
              for name in names}
    return max(scores.items(), key=lambda kv: kv[1]) if scores else (None, 0)


def pair_counts(reference, frame, effective_wh, prediction):
    """Tek görüntü için doğru/yanlış/kaçan çift sayıları. Eşleşmeyen tahmin elemanının çiftleri yanlış sayılır."""
    elements = reference_elements(reference, frame, effective_wh)
    keys = list(elements)
    truth = set(wires.component_pairs({i: n for i, n in enumerate(reference["nets"])}, set(keys)))
    dets = prediction["tespitler"]
    # Tel aşamasının attığı kutular eşleşmeye de girmez; eski kayıtlarda "atilan" yok, yalnız çakışma ayıklaması vardı.
    dropped = prediction.get("atilan", wires.overlapping_duplicates(dets))
    electrical = [i for i, d in enumerate(dets) if is_electrical(d["sinif"]) and i not in dropped]
    match = match_boxes([elements[k] for k in keys], [dets[i]["kutu"] for i in electrical])
    to_ref = {electrical[p]: keys[r] for p, r in match.items()}
    nodes = {int(k): v for k, v in (prediction["dugumler"] or {}).items()}
    predicted = {tuple(sorted((to_ref.get(a, ("tahmin", a)), to_ref.get(b, ("tahmin", b))), key=str))
                 for a, b in wires.component_pairs(nodes, set(electrical))}
    truth = {tuple(sorted(p, key=str)) for p in truth}
    tp = len(predicted & truth)
    return {"dogru": tp, "yanlis": len(predicted) - tp, "kacan": len(truth) - tp, "eslesen_eleman": len(match),
            "referans_eleman": len(keys), "tam": int(predicted == truth)}


def score(folder=OUT):
    """Bütün tahminleri puanlar. Çıktı: görüntü başına satırlar (tel_puanlar.csv) ve özet tablo (tel_ozet.csv)."""
    folder = Path(folder)
    references = json.loads((folder / "referans.json").read_text(encoding="utf-8"))
    predictions = json.loads((folder / "tahmin.json").read_text(encoding="utf-8"))
    images = pd.read_csv(folder / "goruntuler.csv").set_index("yolo_name")
    rows_ = []
    for key, prediction in predictions.items():
        name, source, crossover, wire_source = key.split("|")
        row, reference = images.loc[name], references[name]
        effective = (int(row.eff_w), int(row.eff_h))
        frame, _ = choose_frame(reference, predictions[f"{name}|gercek|{crossover}|{wire_source}"]["tespitler"], effective)
        counts = pair_counts(reference, frame, effective, prediction) if prediction["dugumler"] is not None else {}
        rows_.append({"goruntu": name, "split": row.split, "drafter": row.drafter, "kaynak": source, "kesisim": int(crossover),
                      "girdi": wire_source, "cerceve": frame, "referans_temiz": reference["temiz"], "hata": prediction["hata"],
                      "sure": prediction["sure"], **counts})
    frame_ = pd.DataFrame(rows_)
    frame_.to_csv(folder / "tel_puanlar.csv", index=False)
    return summarize(frame_, folder)


def summarize(frame, folder):
    """Bölme × kaynak × ayar için mikro precision/recall/F1 ve tam doğru devre oranı. Çıktı: DataFrame (tel_ozet.csv)."""
    groups = frame.groupby(["split", "kaynak", "kesisim", "girdi"])
    table = groups[["dogru", "yanlis", "kacan", "tam"]].agg({"dogru": "sum", "yanlis": "sum", "kacan": "sum", "tam": "mean"})
    table["precision"] = table.dogru / (table.dogru + table.yanlis).clip(lower=1)
    table["recall"] = table.dogru / (table.dogru + table.kacan).clip(lower=1)
    table["f1"] = 2 * table.precision * table.recall / (table.precision + table.recall).clip(lower=1e-9)
    table["goruntu"] = groups.size()
    table = table.round(4).reset_index()
    table.to_csv(Path(folder) / "tel_ozet.csv", index=False)
    return table


STEPS = {"hazirla": prepare, "referans": build_references, "yolo": run_yolo, "tahmin": predict, "puanla": score}

if __name__ == "__main__":
    STEPS[sys.argv[1]]()
