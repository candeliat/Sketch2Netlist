"""Aşama 5 — OCR değerlendirmesi.

Kaggle kısmı (komut satırı): ham okumaları üretir. Adımlar ayrı süreçlerde çalışır, çünkü PyTorch ve PaddlePaddle aynı
süreçte CUDA kitaplıkları yüzünden çakışabiliyor.
    python -m src.ocr_eval dene_torch | dene_paddle | hazirla | yolo | ayar | paddle | easyocr
Yerel kısım: score() ham okumalardan metrikleri hesaplar. Neden ayrı: düzeltme kuralları değişince OCR'ı yeniden çalıştırmak
gerekmez; kurallar yalnız EĞİTİM okumalarına bakılarak geliştirilir.
"""
import io
import json
import os
import sys
import time
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from src import ocr

INPUT = Path(os.environ.get("OCR_INPUT", "/kaggle/input"))
DATA = Path(os.environ.get("OCR_DATA", "/tmp/ocr_veri"))
OUT = Path(os.environ.get("OCR_OUT", "/kaggle/working/asama5"))
# Eğitim çizeri başına alınan şema sayısı. Neden: her çizerden eşit örnek; aynı şemanın tekrar fotoğrafları alınmaz.
TRAIN_CIRCUITS_PER_DRAFTER = int(os.environ.get("OCR_TRAIN_N", 6))
TEST_LIMIT = int(os.environ.get("OCR_TEST_N", 0))  # 0 = bütün test görüntüleri; küçük yerel deneme için sınırlanabilir.
TUNE_SAMPLES = int(os.environ.get("OCR_TUNE_N", 1500))  # Ayar seçiminde okunan yazı sayısı.
SEED = 0
PAD_RATIOS = (0.0, 0.1, 0.2, 0.35)
ROTATED_STATUSES = ("exif_donmus", "xml_yanlis_exif_donmus")  # Kutuların EXIF uygulanmış görüntüye göre olduğu durumlar.
IOU_MATCH = 0.5        # YOLO kutusunun gerçek kutuyla eşleşme eşiği (mAP50 ile aynı ölçüt).
YOLO_IMG_SIZE = 1280   # Uygulamadaki modelle aynı.
CHUNK = 512            # Bir seferde belleğe alınan kırpıntı sayısı.


def read_manifest():
    """kaggle-1 çıktısından bölme listesini ve etiket arşivini bulur. Çıktı: (DataFrame, ZipFile)."""
    meta = zipfile.ZipFile(next(INPUT.rglob("meta.zip")))
    return pd.read_csv(io.BytesIO(meta.read("bolme_manifest.csv"))), meta


def choose_images(manifest):
    """Bütün test görüntüleri + eğitim çizerlerinden şema başına bir fotoğraf seçer."""
    test = manifest[manifest.split == "test"]
    test = test.sample(TEST_LIMIT, random_state=SEED) if TEST_LIMIT else test
    train = manifest[manifest.split == "train"].sample(frac=1, random_state=SEED)
    train = train.assign(circuit=train["sample"].str.split("_").str[0]).drop_duplicates(["drafter", "circuit"])
    return pd.concat([test, train.groupby("drafter").head(TRAIN_CIRCUITS_PER_DRAFTER)]).drop(columns="circuit")


def load_image(row):
    """Görüntüyü etiket kutularıyla aynı yönde okur (veri hazırlamadaki kuralın aynısı)."""
    image = Image.open(DATA / row.image)
    image = ImageOps.exif_transpose(image) if row.orientation_status in ROTATED_STATUSES else image
    bgr = cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2BGR)
    assert (bgr.shape[1], bgr.shape[0]) == (int(row.eff_w), int(row.eff_h)), f"Boyut uyuşmuyor: {row.yolo_name}"
    return bgr


def prepare():
    """Görüntüleri indirir; gerçek kutuları (text ve diğer elemanlar) CSV'ye yazar."""
    from src import zenodo_zip
    OUT.mkdir(parents=True, exist_ok=True)
    manifest, meta = read_manifest()
    mapping = json.loads(meta.read("class_mapping.json"))
    images = choose_images(manifest)
    images.to_csv(OUT / "goruntuler.csv", index=False)
    start = time.time()
    size = zenodo_zip.download(images.image.tolist(), DATA)
    print(f"{len(images)} görüntü, {size / 1e6:.0f} MB, {(time.time() - start) / 60:.1f} dk", images.split.value_counts().to_dict())
    rows = []
    for image in images.itertuples():
        for obj in ET.fromstring(meta.read(f"voc_annotations/{image.yolo_name}.xml")).iter("object"):
            name = obj.findtext("name")
            target = mapping["mapping"].get(name, mapping["other_class"])
            if target is None:
                continue
            box = [float(obj.findtext(f"bndbox/{k}")) for k in ("xmin", "ymin", "xmax", "ymax")]
            rows.append([image.split, image.drafter, image.yolo_name, target, *box, obj.findtext("text") or "",
                         float(obj.findtext("bndbox/rotation") or 0)])
    frame = pd.DataFrame(rows, columns=["split", "drafter", "goruntu", "sinif", "x1", "y1", "x2", "y2", "gercek", "rotation"])
    frame.to_csv(OUT / "gercek_kutular.csv", index=False)
    print("kutu", len(frame), "metni yazılı text", int(((frame.sinif == "text") & (frame.gercek != "")).sum()))


def run_yolo():
    """Test görüntülerinde eğitilmiş modeli çalıştırır; bütün tespitleri kaydeder."""
    from ultralytics import YOLO
    weights = [p for p in INPUT.rglob("best.pt") if "egitim_ciktilari" in str(p)]
    model, rows = YOLO(str(weights[0])), []
    print("model", weights[0])
    for image in pd.read_csv(OUT / "goruntuler.csv").query("split == 'test'").itertuples():
        result = model.predict(load_image(image), imgsz=YOLO_IMG_SIZE, conf=0.25, max_det=1000, verbose=False)[0]
        for box, cls, conf in zip(result.boxes.xyxy.tolist(), result.boxes.cls.tolist(), result.boxes.conf.tolist()):
            rows.append([image.split, image.drafter, image.yolo_name, result.names[int(cls)], *box, conf])
    frame = pd.DataFrame(rows, columns=["split", "drafter", "goruntu", "sinif", "x1", "y1", "x2", "y2", "guven"])
    frame.to_csv(OUT / "yolo_kutular.csv", index=False)
    print("tespit", len(frame), "text", int((frame.sinif == "text").sum()))


def load_engine(name):
    """OCR motorunu GPU varsa GPU'da yükler. Çıktı: kırpıntı listesini okuyan fonksiyon."""
    if name == "easyocr":
        import torch
        reader = ocr.load_easyocr(gpu=torch.cuda.is_available())
        return lambda crops: ocr.read_easyocr(reader, crops)
    import paddleocr  # noqa: F401 — Neden önce: PyTorch'u o yüklüyor; Windows'ta paddle önce yüklenirse torch DLL hatası veriyor.
    import paddle
    device = "gpu:0" if paddle.is_compiled_with_cuda() and paddle.device.cuda.device_count() else "cpu"
    print("paddle aygıtı:", device)
    model = ocr.load_paddle(device)
    return lambda crops: ocr.read_paddle(model, crops)


def read_boxes(boxes, images, read, pad_ratio):
    """Kutuları okur. Çıktı: boxes + her yön için metin_/guven_ sütunları (0, 90, 270)."""
    texts, keys, crops = {}, [], []

    def flush():
        for key, result in zip(keys, read(crops)):
            texts[key] = result
        keys.clear()
        crops.clear()

    for name, group in boxes.groupby("goruntu", sort=False):
        image = load_image(images.loc[name])
        for index, box in group[["x1", "y1", "x2", "y2"]].iterrows():
            for angle, view in ocr.rotations(ocr.crop_text(image, box.tolist(), pad_ratio)).items():
                keys.append((index, angle))
                crops.append(view)
        if len(crops) >= CHUNK:
            flush()
    flush()
    out = boxes.copy()
    for angle in (0, 90, 270):
        out[f"metin_{angle}"] = [texts.get((i, angle), ("", np.nan))[0] for i in out.index]
        out[f"guven_{angle}"] = [texts.get((i, angle), ("", np.nan))[1] for i in out.index]
    return out


def final_text(frame):
    """Her satır için yönlerden seçilen metni döndürür."""
    result = []
    for row in frame.itertuples():
        readings = {a: (str(getattr(row, f"metin_{a}")), getattr(row, f"guven_{a}")) for a in (0, 90, 270)}
        result.append(ocr.pick_rotation({a: r for a, r in readings.items() if a == 0 or not pd.isna(r[1])})[0])
    return result


def truth_texts():
    """Metni yazılı gerçek text kutuları."""
    frame = pd.read_csv(OUT / "gercek_kutular.csv", keep_default_na=False)
    return frame[(frame.sinif == "text") & (frame.gercek.str.strip() != "")]


def tune():
    """Kenar boşluğunu EĞİTİM çizerlerinden örneklenen yazılarda seçer (en yüksek tam eşleşme)."""
    images = pd.read_csv(OUT / "goruntuler.csv").set_index("yolo_name", drop=False)
    train = truth_texts().query("split == 'train'")
    sample, read, rows = train.sample(min(TUNE_SAMPLES, len(train)), random_state=SEED), load_engine("paddle"), []
    for pad in PAD_RATIOS:
        start = time.time()
        result = read_boxes(sample, images, read, pad)
        rows.append({"bosluk": pad, **text_metrics(result.gercek, final_text(result)), "sn": round(time.time() - start, 1)})
        print(rows[-1], flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "bosluk_denemeleri.csv", index=False)
    (OUT / "bosluk.txt").write_text(str(table.loc[table.tam_eslesme.idxmax(), "bosluk"]))


def read_all(engine):
    """Seçilen boşlukla gerçek kutuları (eğitim örneği + test) ve YOLO'nun text kutularını okur."""
    pad = float((OUT / "bosluk.txt").read_text())
    images = pd.read_csv(OUT / "goruntuler.csv").set_index("yolo_name", drop=False)
    read = load_engine(engine)
    detected = pd.read_csv(OUT / "yolo_kutular.csv")
    for source, boxes in (("gercek", truth_texts()), ("yolo", detected[detected.sinif == "text"])):
        start = time.time()
        result = read_boxes(boxes, images, read, pad)
        result.to_csv(OUT / f"okuma_{engine}_{source}.csv", index=False)
        print(engine, source, len(result), f"{(time.time() - start) / 60:.1f} dk", flush=True)
        if source == "gercek":
            for split, part in result.groupby("split"):
                print("  ", split, text_metrics(part.gercek, final_text(part)), flush=True)


def edit_distance(a, b):
    """Levenshtein uzaklığı: a'yı b'ye çevirmek için gereken en az ekleme, silme, değiştirme sayısı."""
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[-1] + 1, previous[j - 1] + (ca != cb)))
        previous = current
    return previous[-1]


def text_metrics(truth, predicted):
    """CER (toplam düzenleme / toplam gerçek karakter) ve tam eşleşme oranı. Boşluklar ve eş görünümlü karakterler sayılmaz."""
    pairs = [(ocr.normalize_text(t), ocr.normalize_text(p)) for t, p in zip(truth, predicted)]
    errors = sum(edit_distance(p, t) for t, p in pairs)
    return {"n": len(pairs), "cer": round(errors / max(1, sum(len(t) for t, _ in pairs)), 4),
            "tam_eslesme": round(float(np.mean([t == p for t, p in pairs])), 4)}


def load_readings(engine, source, folder):
    """Kaydedilmiş okumaları yükler ve yönlerden seçilen metni "okunan" sütununa yazar."""
    frame = pd.read_csv(Path(folder) / f"okuma_{engine}_{source}.csv", dtype=str, keep_default_na=False)
    for column in ("x1", "y1", "x2", "y2", "guven_0", "guven_90", "guven_270"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame["okunan"] = final_text(frame)
    return frame


def text_kind(text):
    """Gerçek metnin türü: deger (10k), ad (R1) veya diger."""
    text = ocr.normalize_text(text)
    match = ocr.REF_RE.match(text)
    if ocr.parse_strict(text):
        return "deger"
    return "ad" if match and match["letters"].upper() in ocr.REF_CLASSES else "diger"


def value_metrics(truth, predicted, parser=ocr.parse_value):
    """Gerçekte değer olan yazılarda: doğru sayı, yanlış sayı ve değere çevrilemeyen oranları."""
    pairs = [(ocr.parse_strict(ocr.normalize_text(t)), parser(p)) for t, p in zip(truth, predicted)]
    pairs = [(t, p) for t, p in pairs if t]
    correct, missing = np.mean([ocr.same_value(t, p) for t, p in pairs]), np.mean([p is None for _, p in pairs])
    return {"deger_n": len(pairs), "deger_dogru": round(correct, 4), "deger_yanlis": round(1 - correct - missing, 4),
            "deger_cevrilemedi": round(missing, 4)}


def parse_without_rules(text):
    """Düzeltme kuralları olmadan ayrıştırma (kuralların katkısını ölçmek için)."""
    return ocr.parse_strict(ocr.normalize_text(text))


def pair_with_truth(truth, detected):
    """YOLO kutularını gerçek kutularla IoU ≥ IOU_MATCH ile bire bir eşler. Çıktı: gerçek sırasıyla okunan metin (yoksa "")."""
    texts = pd.Series("", index=truth.index)
    for name, real in truth.groupby("goruntu"):
        found = detected[detected.goruntu == name]
        a, b = real[["x1", "y1", "x2", "y2"]].to_numpy(float), found[["x1", "y1", "x2", "y2"]].to_numpy(float)
        if not len(b):
            continue
        size = np.clip(np.minimum(a[:, None, 2:], b[None, :, 2:]) - np.maximum(a[:, None, :2], b[None, :, :2]), 0, None)
        inter = size.prod(axis=2)
        iou = inter / ((a[:, 2:] - a[:, :2]).prod(1)[:, None] + (b[:, 2:] - b[:, :2]).prod(1)[None] - inter)
        while iou.max() >= IOU_MATCH:  # En yüksek IoU'dan başlayarak eşle; eşlenen satır ve sütun kapanır.
            i, j = np.unravel_index(iou.argmax(), iou.shape)
            texts[real.index[i]] = found.okunan.iloc[j] or " "  # " " = kutu bulundu ama metin boş okundu
            iou[i, :], iou[:, j] = -1, -1
    return texts


def score(folder, out_path):
    """Bütün son metrikleri hesaplayıp CSV'ye yazar. Girdi: okumaların klasörü. Çıktı: DataFrame.

    Uçtan uca ölçümde bulunamayan yazı boş okunmuş sayılır; yani tespit kaçağı da OCR hatası gibi cezalandırılır.
    """
    rows = []
    for engine in ("paddle", "easyocr"):
        truth, detected = load_readings(engine, "gercek", folder), load_readings(engine, "yolo", folder)
        test = truth[truth.split == "test"]
        paired = pair_with_truth(test, detected)
        for name, part, texts in (("egitim_gercek_kutu", truth[truth.split == "train"], None), ("test_gercek_kutu", test, None),
                                  ("test_yolo_kutu", test, paired)):
            texts = part.okunan if texts is None else texts
            kinds = part.gercek.map(text_kind)
            row = {"motor": engine, "olcum": name, **text_metrics(part.gercek, texts)}
            row.update({f"tam_{k}": text_metrics(part.gercek[kinds == k], texts[kinds == k])["tam_eslesme"] for k in ("deger", "ad", "diger")})
            row["deger_dogru_kuralsiz"] = value_metrics(part.gercek, texts, parse_without_rules)["deger_dogru"]
            rows.append({**row, **value_metrics(part.gercek, texts), "bulunan_kutu": round(float((texts != "").mean()), 4)
                         if name == "test_yolo_kutu" else 1.0})
    table = pd.DataFrame(rows)
    table.to_csv(out_path, index=False, encoding="utf-8-sig")
    return table


def smoke_test(engine):
    """Motoru yükleyip üzerine "10k" yazılmış yapay bir görüntüyü okutur. Neden: ortam sorunu uzun adımlardan önce görülsün."""
    image = np.full((64, 160, 3), 255, np.uint8)
    cv2.putText(image, "10k", (15, 48), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 0), 3)
    print(engine, "denemesi:", load_engine(engine)([image]), flush=True)


def smoke_test_torch():
    """PyTorch tarafını (YOLO ve EasyOCR) dener."""
    from ultralytics import YOLO  # noqa: F401
    smoke_test("easyocr")


STEPS = {"dene_torch": smoke_test_torch, "dene_paddle": lambda: smoke_test("paddle"), "hazirla": prepare, "yolo": run_yolo, "ayar": tune,
         "paddle": lambda: read_all("paddle"), "easyocr": lambda: read_all("easyocr"),
         "puanla": lambda: print(score(OUT, OUT / "ocr_sonuclari.csv").T.to_string())}

if __name__ == "__main__":
    STEPS[sys.argv[1]]()
