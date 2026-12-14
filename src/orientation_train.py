"""Aşama 7 — Yön sınıflandırıcısının verisi, eğitimi ve ölçümü (Kaggle'da çalışır: python -m src.orientation_train <adım>).

Veri: kaggle-1 çıktısı (cghd_yolo.zip: küçültülmüş görüntüler; meta.zip: XML, bölme, sınıf eşlemesi).
Yalnız "uyumlu" görüntüler: XML kutusu orada doğrudan hizalı görüntünün koordinatıdır (× scale = arşivdeki görüntü).
Eğitim kırpıntıları 4 yöne döndürülerek çoğaltılır (etiket de kayar); doğrulama ve test olduğu gibi kalır.
"""
import io
import json
import os
import re
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src import orientation

INPUT = Path(os.environ.get("ORIENT_INPUT", "/kaggle/input"))
OUT = Path(os.environ.get("ORIENT_OUT", "/kaggle/working/yon"))
DATA = OUT / "veri"
LIMIT = int(os.environ.get("ORIENT_LIMIT", 0))  # >0: çizer başına en çok bu kadar görüntü (deneme sürümü)
TEST_DRAFTERS = {5, 24, 25, 27, 31}  # Eğitime asla girmez (bölme kuralı); gelirse durulur.
# Eğitim ayarları. Neden: yatay/dikey çevirme yön etiketini bozar (kapalı); rastgele kırpma uçları kesmesin diye alan
# %80-100; RandAugment kapalı (içinde döndürme var). Model: yolo26s-cls ön eğitimli ağırlıklar (Ultralytics).
TRAIN_ARGS = dict(imgsz=orientation.CROP_SIZE, epochs=int(os.environ.get("ORIENT_EPOCHS", 30)), batch=128, patience=8,
                  fliplr=0.0, flipud=0.0, scale=0.2, auto_augment=None, erasing=0.1, seed=0, deterministic=True)
MODEL_WEIGHTS = "yolo26s-cls.pt"


def find_one(pattern):
    """/kaggle/input altında desene uyan ilk dosya."""
    hits = sorted(INPUT.rglob(pattern))
    assert hits, f"bulunamadı: {pattern}"
    return hits[0]


def read_objects(xml_text):
    """XML'deki nesneler: [(ad, rotation ya da None, [x1, y1, x2, y2])]."""
    out = []
    for obj in re.findall(r"<object>(.*?)</object>", xml_text, re.S):
        rotation = re.search(r"<rotation>(.*?)</rotation>", obj)
        box = [float(re.search(f"<{k}>(.*?)</{k}>", obj)[1]) for k in ("xmin", "ymin", "xmax", "ymax")]
        out.append((re.search(r"<name>(.*?)</name>", obj)[1], rotation[1] if rotation else None, box))
    return out


def labelled_objects(meta, mapping, row):
    """Bir görüntünün yönü etiketli, yönü önemli nesneleri: [(bizim sınıf, açı, arşivdeki kutu)]."""
    out = []
    for name, rotation, box in read_objects(meta.read(f"voc_annotations/{row.yolo_name}.xml").decode("utf-8", "ignore")):
        target = mapping["mapping"].get(name, mapping["other_class"])
        angle = orientation.angle_bin(rotation) if rotation is not None else None
        if target in orientation.ORIENTED_CLASSES and angle is not None:
            out.append((target, angle, [v * row.scale for v in box]))
    return out


def save_samples(crop, angle, split, stem, rows, extra):
    """Kırpıntıyı kaydeder; eğitimde 4 döndürülmüş kopyası. rows listesine etiket satırları eklenir."""
    turns = range(4) if split == "train" else range(1)
    for k in turns:
        image, label = orientation.rotate_sample(crop, angle, k)
        path = DATA / split / str(label) / f"{stem}_r{k}.jpg"
        path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(path), image)
        rows.append({"bolme": split, "dosya": str(path.relative_to(DATA)), "aci": label, "dondurme": k, **extra})


def chosen_rows(manifest):
    """Kullanılacak görüntüler: uyumlu olanlar (deneme sürümünde çizer başına LIMIT tane)."""
    rows = manifest[manifest.orientation_status == "uyumlu"]
    if LIMIT:
        rows = rows.groupby(["split", "drafter"]).head(LIMIT)
    assert not set(rows[rows.split == "train"].drafter) & TEST_DRAFTERS, "test çizeri eğitime giriyor"
    return rows


def build():
    """Kırpıntı veri setini kurar: veri/{train,val,test}/{açı}/*.jpg ve etiketler.csv."""
    meta = zipfile.ZipFile(find_one("meta.zip"))
    manifest = pd.read_csv(io.BytesIO(meta.read("bolme_manifest.csv")))
    mapping = json.loads(meta.read("class_mapping.json"))
    archive = zipfile.ZipFile(find_one("cghd_yolo.zip"))
    paths = {Path(n).stem: n for n in archive.namelist() if "/images/" in f"/{n}" and n.endswith(".jpg")}
    rows, skipped = [], 0
    for row in chosen_rows(manifest).itertuples():
        objects = labelled_objects(meta, mapping, row)
        if not objects or row.yolo_name not in paths:
            skipped += bool(objects)
            continue
        image = cv2.imdecode(np.frombuffer(archive.read(paths[row.yolo_name]), np.uint8), cv2.IMREAD_COLOR)
        for index, (cls, angle, box) in enumerate(objects):
            crop = orientation.square_crop(image, box)
            save_samples(crop, angle, row.split, f"{row.yolo_name}_{index}", rows,
                         {"sinif": cls, "goruntu": row.yolo_name, "cizer": row.drafter})
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "etiketler.csv", index=False)
    print("görüntüsü bulunamayan:", skipped)
    print(table.groupby(["bolme", "sinif"]).size().unstack(0).fillna(0).astype(int).to_string())


def train():
    """Sınıflandırıcıyı eğitir; en iyi dönemi doğrulama doğruluğu seçer (Ultralytics best.pt)."""
    from ultralytics import YOLO
    model = YOLO(MODEL_WEIGHTS)
    model.train(data=str(DATA), project=str(OUT), name="egitim", exist_ok=True, **TRAIN_ARGS)


def evaluate():
    """best.pt ile doğrulama ve test kırpıntılarını tahmin eder. Çıktı: tahminler.csv, yon_sonuclari.csv (sınıf başına)."""
    from ultralytics import YOLO
    model = YOLO(str(OUT / "egitim" / "weights" / "best.pt"))
    table = pd.read_csv(OUT / "etiketler.csv")
    table = table[table.bolme.isin(["val", "test"])].reset_index(drop=True)
    predicted, confidence = [], []
    for start in range(0, len(table), 256):
        for result in model.predict([str(DATA / f) for f in table.dosya[start:start + 256]], imgsz=orientation.CROP_SIZE, verbose=False):
            predicted.append(int(result.names[int(result.probs.top1)]))
            confidence.append(float(result.probs.top1conf))
    table["tahmin"], table["guven"] = predicted, confidence
    table["dogru"] = table.tahmin == table.aci
    table["ters"] = (table.tahmin - table.aci) % 360 == 180  # kutupluluk tam tersine çevrilmiş
    table.to_csv(OUT / "tahminler.csv", index=False)
    summary = table.groupby(["bolme", "sinif"]).agg(adet=("dogru", "size"), dogruluk=("dogru", "mean"), ters=("ters", "mean"))
    total = table.groupby("bolme").agg(adet=("dogru", "size"), dogruluk=("dogru", "mean"), ters=("ters", "mean"))
    summary = pd.concat([summary, total.assign(sinif="HEPSİ").set_index("sinif", append=True)]).round(3)
    summary.to_csv(OUT / "yon_sonuclari.csv")
    print(summary.to_string())


STEPS = {"veri": build, "egit": train, "olc": evaluate}

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    STEPS[sys.argv[1]]()
