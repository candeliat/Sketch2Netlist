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
# Doğrulama çizerlerini de oku (Aşama 5c: aday seçimi ve bağlama yöntemi doğrulamada seçilir, testte bir kez ölçülür).
INCLUDE_VAL = os.environ.get("OCR_VAL", "0") == "1"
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
    val = manifest[manifest.split == "val"] if INCLUDE_VAL else manifest.iloc[:0]
    return pd.concat([test, val, train.groupby("drafter").head(TRAIN_CIRCUITS_PER_DRAFTER)]).drop(columns="circuit")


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
    """Test (ve OCR_VAL=1 ise doğrulama) görüntülerinde eğitilmiş modeli çalıştırır; bütün tespitleri kaydeder."""
    from ultralytics import YOLO
    weights = [p for p in INPUT.rglob("best.pt") if "egitim_ciktilari" in str(p)]
    model, rows = YOLO(str(weights[0])), []
    print("model", weights[0])
    for image in pd.read_csv(OUT / "goruntuler.csv").query("split in ('test', 'val')").itertuples():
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
    """Kutuları okur. Çıktı: boxes + her yön için metin_/guven_ sütunları (0, 90, 270).

    read ek dizi döndürüyorsa (read_paddle_topk) bunlar da "diziler" özniteliğinde {(satır, açı): (ids, probs)} olarak gelir.
    """
    texts, keys, crops = {}, [], []

    def flush():
        """Biriken kırpıntıları okur ve listeleri boşaltır. Neden: hepsi birden belleğe sığmıyor."""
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
    out.attrs["diziler"] = {key: result[2:] for key, result in texts.items() if len(result) > 2}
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


def save_arrays(arrays, path):
    """{(satır, açı): (ids, probs)} sözlüğünü tek npz dosyasına yazar (değişken uzunluklu diziler uç uca eklenir)."""
    keys = sorted(arrays)
    lengths = [len(arrays[k][0]) for k in keys]
    np.savez_compressed(path, keys=np.array(keys, dtype=np.int64).reshape(-1, 2), lengths=np.array(lengths, dtype=np.int32),
                        ids=np.concatenate([arrays[k][0] for k in keys]), probs=np.concatenate([arrays[k][1] for k in keys]))


def load_arrays(path):
    """save_arrays'in tersi. Çıktı: {(satır, açı): (ids, probs)}.

    Diziler dosyadan bir kez okunur. Neden: npz'de data["probs"] her erişimde bütün diziyi yeniden açıyor; ilk sürüm bunu
    okuma başına yapıyordu (18 bin okumada bellek hatası, 12.12.2026).
    """
    with np.load(path) as data:
        keys, lengths, ids, probs = data["keys"].tolist(), data["lengths"], data["ids"], data["probs"]
    ends = np.cumsum(lengths)
    return {tuple(k): (ids[e - n:e], probs[e - n:e]) for k, n, e in zip(keys, lengths, ends)}


def read_candidates():
    """Resmî ve (varsa) ince ayarlı PaddleOCR ile doğrulama+test gerçek kutularını ve YOLO kutularını okur; adayları saklar."""
    import paddleocr  # noqa: F401 — PyTorch'tan önce (bkz. load_engine)
    pad = float((OUT / "bosluk.txt").read_text()) if (OUT / "bosluk.txt").exists() else ocr.CROP_PAD_RATIO
    images = pd.read_csv(OUT / "goruntuler.csv").set_index("yolo_name", drop=False)
    detected = pd.read_csv(OUT / "yolo_kutular.csv")
    tuned = [p.parent for p in INPUT.rglob("ocr_egitim/model/inference.yml")]
    for name, model_dir in (("resmi", None), *((("ince_ayar", str(tuned[0])),) if tuned else ())):
        model = ocr.load_paddle(device="gpu:0", model_dir=model_dir)
        # JSON: listede boşluk karakteri de var; satır satır yazmak onu kaybettirebilirdi.
        (OUT / f"karakterler_{name}.json").write_text(json.dumps(ocr.paddle_characters(model), ensure_ascii=False), encoding="utf-8")
        for source, boxes in (("gercek", truth_texts()), ("yolo", detected[detected.sinif == "text"])):
            start = time.time()
            result = read_boxes(boxes, images, lambda crops: ocr.read_paddle_topk(model, crops), pad)
            save_arrays(result.attrs.pop("diziler"), OUT / f"olasilik_{name}_{source}.npz")
            result.to_csv(OUT / f"okuma_{name}_{source}.csv", index=False)
            print(name, source, len(result), f"{(time.time() - start) / 60:.1f} dk", flush=True)


CONTEXT_MARGINS = (0.5, 1.0, 2.0, 3.0, 5.0, 8.0)  # Doğrulamada denenen paylar (log olasılık; 1 ≈ e kat daha az olası).


def components_by_image(source, folder):
    """Görüntü adı → [{"kutu", "sinif"}] elemanlar. Gerçek kutu ölçümünde gerçek elemanlar, YOLO ölçümünde tespitler."""
    frame = pd.read_csv(Path(folder) / ("gercek_kutular.csv" if source == "gercek" else "yolo_kutular.csv"), keep_default_na=False)
    frame = frame[~frame.sinif.isin(ocr.NOT_COMPONENTS)]
    return {name: [{"kutu": box, "sinif": cls} for box, cls in zip(g[["x1", "y1", "x2", "y2"]].to_numpy(float).tolist(), g.sinif)]
            for name, g in frame.groupby("goruntu")}


def chosen_angle(row):
    """final_text'in seçtiği metnin açısı (olasılık tablosu o açının okumasından alınır)."""
    readings = {a: (str(row[f"metin_{a}"]), row[f"guven_{a}"]) for a in (0, 90, 270)}
    readings = {a: r for a, r in readings.items() if a == 0 or not pd.isna(r[1])}
    best = ocr.pick_rotation(readings)
    return next(a for a, r in readings.items() if r == best)


def context_cache(frame, arrays, characters, components):
    """Bağlama uymayan okumaların CTC adaylarını bir kez hesaplar. Çıktı: {satır: (yakın sınıflar, {aday: log olasılık})}.

    Neden önbellek: pay değerleri denenirken aday listesi değişmez; yalnız seçim değişir.
    """
    from src import ctc
    cache = {}
    for index, row in frame.iterrows():
        box = [row.x1, row.y1, row.x2, row.y2]
        classes = ocr.nearby_classes(box, components.get(row.goruntu, []))
        key = (index, chosen_angle(row))
        if classes and key in arrays and not ocr.fits_context(row.okunan, classes):
            cache[index] = (classes, ctc.candidates(*arrays[key], characters, ocr.reading_variants))
    return cache


def apply_context(frame, cache, margin):
    """Önbellekteki adaylardan pay ile seçim yapar. Çıktı: yeni okunan metinler (Series)."""
    from src import ctc
    texts = frame.okunan.copy()
    for index, (classes, scored) in cache.items():
        if margin > 0 and scored:
            texts[index] = ctc.choose(scored, lambda t, c=classes: ocr.fits_context(t, c), margin)
    return texts


def load_model_readings(folder, model, source):
    """k7 çıktısından bir modelin okumalarını, olasılık tablolarını ve karakter listesini yükler."""
    folder = Path(folder)
    frame = pd.read_csv(folder / f"okuma_{model}_{source}.csv", dtype={"gercek": str, "metin_0": str, "metin_90": str, "metin_270": str},
                        keep_default_na=False)
    for column in ("guven_0", "guven_90", "guven_270"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame["okunan"] = final_text(frame)
    characters = json.loads((folder / f"karakterler_{model}.json").read_text(encoding="utf-8"))
    return frame, remap_keys(load_arrays(folder / f"olasilik_{model}_{source}.npz"), folder, source, len(frame)), characters


def remap_keys(arrays, folder, source, n_rows):
    """Olasılık anahtarlarını kutu tablosunun satır numarasından okuma CSV'sinin sırasına çevirir.

    Neden: read_candidates anahtar olarak gercek_kutular/yolo_kutular tablosundaki asıl satır numarasını saklıyor; okuma CSV'si
    ise index olmadan kaydediliyor ve 0'dan yeniden numaralanıyor. Düzeltmeden önce her okumaya başka yazının olasılıkları
    geliyordu (12.12.2026). Sınama: eşleme sonrası CTC çözümü kayıtlı okumayla %98-99 aynı.
    """
    boxes = pd.read_csv(Path(folder) / ("gercek_kutular.csv" if source == "gercek" else "yolo_kutular.csv"), keep_default_na=False)
    boxes = boxes[boxes.sinif == "text"]
    if source == "gercek":  # truth_texts ile aynı süzgeç
        boxes = boxes[boxes.gercek.str.strip() != ""]
    if len(boxes) != n_rows:
        raise ValueError(f"{source}: kutu tablosunda {len(boxes)} yazı, okuma tablosunda {n_rows} satır; eşleme yapılamaz.")
    position = {original: p for p, original in enumerate(boxes.index)}
    return {(position[i], angle): value for (i, angle), value in arrays.items()}


def tune_context(folder):
    """Bağlamlı çözmenin payını DOĞRULAMA çizerlerinde seçer (gerçek kutular, değer doğruluğu). Çıktı: baglam_ayari.csv."""
    rows = []
    for model in [m for m in ("resmi", "ince_ayar") if (Path(folder) / f"okuma_{m}_gercek.csv").exists()]:
        frame, arrays, characters = load_model_readings(folder, model, "gercek")
        val = frame[frame.split == "val"]
        cache = context_cache(val, arrays, characters, components_by_image("gercek", folder))
        for margin in (0.0, *CONTEXT_MARGINS):
            texts = apply_context(val, cache, margin)
            rows.append({"model": model, "pay": margin, "degisen": int((texts != val.okunan).sum()), "aday_bakilan": len(cache),
                         **text_metrics(val.gercek, texts), **value_metrics(val.gercek, texts)})
            print(rows[-1], flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(Path(folder) / "baglam_ayari.csv", index=False, encoding="utf-8-sig")
    return table


def score_context(folder, margin, split="test"):
    """Resmî/ince ayarlı model × bağlamlı çözme açık/kapalı × gerçek/YOLO kutu ölçümü. Pay doğrulamada seçilmiş olmalı.

    Çıktı: baglam_sonuclari_<split>.csv. YOLO ölçümünde bulunamayan yazı boş okunmuş sayılır (score ile aynı kural).
    """
    rows = []
    for model in [m for m in ("resmi", "ince_ayar") if (Path(folder) / f"okuma_{m}_gercek.csv").exists()]:
        truth, truth_arrays, characters = load_model_readings(folder, model, "gercek")
        detected, det_arrays, _ = load_model_readings(folder, model, "yolo")
        truth, detected = truth[truth.split == split], detected[detected.split == split]
        caches = {"gercek": context_cache(truth, truth_arrays, characters, components_by_image("gercek", folder)),
                  "yolo": context_cache(detected, det_arrays, characters, components_by_image("yolo", folder))}
        for use in (0.0, margin):
            frame = detected.copy()
            frame["okunan"] = apply_context(detected, caches["yolo"], use)
            for source, texts in (("gercek_kutu", apply_context(truth, caches["gercek"], use)), ("yolo_kutu", pair_with_truth(truth, frame))):
                rows.append({"model": model, "baglam_payi": use, "olcum": f"{split}_{source}", **text_metrics(truth.gercek, texts),
                             **value_metrics(truth.gercek, texts)})
                print(rows[-1], flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(Path(folder) / f"baglam_sonuclari_{split}.csv", index=False, encoding="utf-8-sig")
    return table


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
         "adaylar": read_candidates, "puanla": lambda: print(score(OUT, OUT / "ocr_sonuclari.csv").T.to_string())}

if __name__ == "__main__":
    STEPS[sys.argv[1]]()
