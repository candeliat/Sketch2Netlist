"""Aşama 5b — PaddleOCR tanıma modelini kendi el yazısı verimizle ince ayarlamak için veri hazırlığı (Kaggle'da çalışır).

Yalnız EĞİTİM ve DOĞRULAMA çizerlerinin yazıları kullanılır; test çizerlerine dokunulmaz. Doğrulama çizerleri en iyi
dönemi (epoch) seçmek içindir. Görüntüler parça parça indirilir, yazılar kırpılıp kaydedilir, görüntü silinir
(neden: bütün veri ~4 GB, Kaggle diskini ve süresini korumak).
    python -m src.ocr_train veri       → OCR_TRAIN_DATA altında images/, train_list.txt, val_list.txt
Etiket biçimi PaddleOCR'ınki: "images/ad.jpg<TAB>metin".
"""
import os
import random
import shutil
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import pandas as pd

from src import ocr, ocr_eval, zenodo_zip

DATASET = Path(os.environ.get("OCR_TRAIN_DATA", "/tmp/rec_data"))
REPORT = Path(os.environ.get("OCR_TRAIN_REPORT", "/kaggle/working/ocr_egitim"))
DICT_PATH = Path(os.environ.get("OCR_DICT", "/tmp/PaddleOCR/ppocr/utils/dict/ppocrv6_dict.txt"))
# Deneme çalıştırması için çizer başına görüntü sınırı (0 = hepsi). Neden: kurulum hatası tam veri indirilmeden görülsün.
IMAGE_LIMIT = int(os.environ.get("OCR_TRAIN_IMAGE_LIMIT", 0))
SPLITS = ("train", "val")
# Aşama 1'de seçilen test çizerleri. Neden burada da: test verisi eğitime sızarsa sonuçlar geçersiz olur; sızarsa dur.
TEST_DRAFTERS = {5, 24, 25, 27, 31}
DOWNLOAD_BATCH = 100       # Bir seferde indirilip kırpılan görüntü sayısı (disk ~150 MB).
MIN_CROP_SIDE = 4          # Bundan küçük kırpıntı okunamaz; etiket hatası sayılır.
MAX_TEXT_LENGTH = 25       # PP-OCRv6 eğitim ayarındaki max_text_length; daha uzun etiket eğitimde atılırdı.
ROTATION_PROBE = 200       # Dönme yönünü belirlemek için okunan 90° etiketli yazı sayısı.
JPEG_QUALITY = 95          # Kırpıntılar küçük; yüksek kalite ince harf çizgilerini korur.
SEED = 0


def label_text(raw):
    """Etiketi eğitim biçimine getirir: eş görünümlü karakterler birleşir, fazla boşluk tek boşluk olur."""
    return " ".join(str(raw).translate(ocr.SAME_CHARS).split())


def collect_boxes(manifest, meta):
    """Eğitim ve doğrulama görüntülerindeki metni yazılı text kutularını toplar. Çıktı: DataFrame."""
    images = manifest[manifest.split.isin(SPLITS)]
    used = set(images.drafter.astype(int))
    assert not used & TEST_DRAFTERS, f"Test çizeri eğitim verisinde: {used & TEST_DRAFTERS}"
    print({s: sorted(g.drafter.unique().tolist()) for s, g in images.groupby("split") if s != "train"}, "eğitim çizeri:", len(used), flush=True)
    if IMAGE_LIMIT:
        images = images.groupby("drafter").head(IMAGE_LIMIT)
    rows = []
    for image in images.itertuples():
        for obj in ET.fromstring(meta.read(f"voc_annotations/{image.yolo_name}.xml")).iter("object"):
            text = label_text(obj.findtext("text") or "")
            if obj.findtext("name") == "text" and text:
                box = [float(obj.findtext(f"bndbox/{k}")) for k in ("xmin", "ymin", "xmax", "ymax")]
                rows.append([image.split, image.drafter, image.yolo_name, *box, text, float(obj.findtext("bndbox/rotation") or 0)])
    return images, pd.DataFrame(rows, columns=["split", "drafter", "goruntu", "x1", "y1", "x2", "y2", "gercek", "rotation"])


def keep_reason(text, alphabet):
    """Etiket eğitimde kullanılabilir mi? Çıktı: "" (uygun) ya da atılma nedeni."""
    if len(text) > MAX_TEXT_LENGTH:
        return "uzun"
    return "" if all(c in alphabet or c == " " for c in text) else "sozlukte_yok"


def upright(crop, rotation, clockwise_for_90):
    """Etiketteki dönme açısına göre kırpıntıyı düz okunur hâle getirir. clockwise_for_90: 90° için yön (veriden seçilir)."""
    quarter = int(round(rotation / 90)) % 4
    if quarter == 0:
        return crop
    if quarter == 2:
        return cv2.rotate(crop, cv2.ROTATE_180)
    turn_cw = clockwise_for_90 if quarter == 1 else not clockwise_for_90
    return cv2.rotate(crop, cv2.ROTATE_90_CLOCKWISE if turn_cw else cv2.ROTATE_90_COUNTERCLOCKWISE)


def fetch_images(images):
    """Görüntüleri indirir (ocr_eval.DATA altına). Çıktı: indirilen bayt."""
    return zenodo_zip.download(images.image.tolist(), ocr_eval.DATA)


def choose_direction(boxes, images):
    """90° etiketli yazılarda iki dönme yönünü temel modelle okuyup daha çok tam eşleşme vereni seçer.

    Neden veriden: CGHD belgesi açının saat yönünde mi tersinde mi ölçüldüğünü söylemiyor; tahmin etmek yerine ölçüyoruz.
    Çıktı: True → saat yönünde döndür.
    """
    probe = boxes[(boxes.split == "train") & ((boxes.rotation / 90).round() % 4 == 1) & (boxes.neden == "")]
    if probe.empty:
        return True
    probe = probe.sample(min(ROTATION_PROBE, len(probe)), random_state=SEED)
    fetch_images(images[images.yolo_name.isin(probe.goruntu)])
    read, scores = ocr_eval.load_engine("paddle"), {}
    crops = [ocr.crop_text(ocr_eval.load_image(images.loc[r.goruntu]), [r.x1, r.y1, r.x2, r.y2]) for r in probe.itertuples()]
    for clockwise in (True, False):
        texts = [t for t, _ in read([upright(c, 90, clockwise) for c in crops])]
        scores[clockwise] = ocr_eval.text_metrics(probe.gercek, texts)["tam_eslesme"]
    print("90° yön denemesi (saat yönü: tam eşleşme):", scores, flush=True)
    return scores[True] >= scores[False]


def save_crops(images, boxes, clockwise):
    """Bir parça görüntünün yazılarını kırpıp kaydeder. Çıktı: [(split, "images/ad.jpg<TAB>metin")]."""
    lines = []
    for name, group in boxes.groupby("goruntu", sort=False):
        image = ocr_eval.load_image(images.loc[name])
        for index, row in group.iterrows():
            crop = upright(ocr.crop_text(image, [row.x1, row.y1, row.x2, row.y2]), row.rotation, clockwise)
            if min(crop.shape[:2]) < MIN_CROP_SIDE:
                continue
            path = f"images/{name}_{index}.jpg"
            cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])[1].tofile(str(DATASET / path))
            lines.append((row.split, f"{path}\t{row.gercek}"))
    return lines


def build():
    """Veri setini kurar: dönme yönünü seçer, görüntüleri parça parça indirip kırpar, etiket listelerini ve raporu yazar."""
    manifest, meta = ocr_eval.read_manifest()
    images, boxes = collect_boxes(manifest, meta)
    images = images.set_index("yolo_name", drop=False)
    alphabet = set(DICT_PATH.read_text(encoding="utf-8").splitlines())
    boxes["neden"] = [keep_reason(t, alphabet) for t in boxes.gercek]
    (DATASET / "images").mkdir(parents=True, exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)
    clockwise, lines, start = choose_direction(boxes, images), [], time.time()
    names = images.yolo_name.tolist()
    for i in range(0, len(names), DOWNLOAD_BATCH):
        part = images.loc[names[i:i + DOWNLOAD_BATCH]]
        fetch_images(part)
        lines += save_crops(images, boxes[(boxes.neden == "") & boxes.goruntu.isin(part.yolo_name)], clockwise)
        shutil.rmtree(ocr_eval.DATA, ignore_errors=True)  # Neden: disk dolmasın; kırpıntılar zaten kaydedildi.
        print(f"{i + len(part)}/{len(names)} görüntü, {len(lines)} kırpıntı, {(time.time() - start) / 60:.1f} dk", flush=True)
    write_lists(lines, boxes, clockwise)


def write_lists(lines, boxes, clockwise):
    """train_list.txt / val_list.txt ve atılan etiketlerin raporunu yazar."""
    random.Random(SEED).shuffle(lines)
    for split in SPLITS:
        rows = [line for s, line in lines if s == split]
        (DATASET / f"{split}_list.txt").write_text("\n".join(rows) + "\n", encoding="utf-8")
        print(split, len(rows), "örnek", flush=True)
    dropped = boxes[boxes.neden != ""]
    dropped.to_csv(REPORT / "atilan_etiketler.csv", index=False)
    summary = {"yon_saat": clockwise, "kullanilan": len(lines), **dropped.neden.value_counts().to_dict()}
    pd.Series(summary).to_csv(REPORT / "veri_ozeti.csv", header=["deger"])
    print("özet", summary, flush=True)


def compare_models():
    """Doğrulama kırpıntılarında resmî ve ince ayarlı modeli BİZİM okuma yolumuzla (TextRecognition) karşılaştırır.

    Neden ayrıca: PaddleOCR'ın eğitim içi doğruluğu sabit 320 px genişlikle ölçüyor; uygulamada kullanılan yol farklı.
    """
    import numpy as np
    rows = [line.split("	", 1) for line in (DATASET / "val_list.txt").read_text(encoding="utf-8").splitlines() if line]
    crops = [cv2.imdecode(np.fromfile(str(DATASET / path), np.uint8), cv2.IMREAD_COLOR) for path, _ in rows]
    truth, result = [label for _, label in rows], []
    for name, model_dir in (("resmi", None), ("ince_ayar", str(REPORT / "model"))):
        model = ocr.load_paddle(device="gpu:0", model_dir=model_dir)
        texts = [text for text, _ in ocr.read_paddle(model, crops)]
        result.append({"model": name, **ocr_eval.text_metrics(truth, texts), **ocr_eval.value_metrics(truth, texts)})
        print(result[-1], flush=True)
    pd.DataFrame(result).to_csv(REPORT / "dogrulama_karsilastirma.csv", index=False)


STEPS = {"veri": build, "karsilastir": compare_models}

if __name__ == "__main__":
    import sys
    STEPS[sys.argv[1]]()
