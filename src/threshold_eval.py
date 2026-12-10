"""Aşama 3 — Dört eşikleme yöntemini segmentasyon maskeleriyle karşılaştırır (Kaggle'da CPU ile çalışır).

Akış: (1) her yöntemin parametreleri EĞİTİM çizerlerinin maskelerinde seçilir, (2) temizlik ayarı yine orada seçilir,
(3) sonuç hiç dokunulmamış TEST çizerlerinde raporlanır. Neden: parametreyi test maskelerinde seçmek sonucu şişirirdi.
Perspektif düzeltme kapalıdır, çünkü maskeler orijinal görüntü koordinatlarındadır.
"""
import itertools
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from src import preprocessing as pp

# Maskeler JPEG olduğu için ara gri değerler içeriyor; orta nokta ikiye ayırır.
MASK_THRESHOLD = 128
# Maske ile görüntünün en-boy oranı bundan fazla ayrılırsa çift kullanılmaz (yanlış hizalı maske metrikleri bozar).
MAX_ASPECT_DIFF = 0.01
# Denenen değerler. Neden bu aralıklar: başlangıç değerlerinin altını ve üstünü kapsar; en iyi değer uçta çıkarsa rapor uyarır.
FIXED_VALUES = (60, 80, 100, 120, 140, 160, 180)
BLOCK_RATIOS = (0.0125, 0.025, 0.05, 0.1, 0.2)
C_VALUES = (5, 10, 15, 20, 30, 40, 60)
KERNEL_RATIOS = (0.01, 0.02, 0.04)
OPEN_VALUES, AREA_VALUES, CLOSE_VALUES = (0, 3), (0, 40, 100, 250), (0, 3, 5)
# İkinci tur: ilk turdaki tam aramada (296 ayar) sabit, Otsu ve adaptif için seçilenler aynen alınır; gölge+adaptifin en iyi
# değeri aralığın ucunda çıktığı için yalnız onun çevresi genişletilir. Neden: tam arama 90 dakika sürüyor.
FIRST_ROUND_BEST = [("sabit", True, {"value": 100}), ("otsu", True, {}), ("adaptif", False, {"block_ratio": 0.05, "c": 20})]
REFINE_KERNELS, REFINE_BLOCKS, REFINE_C = (0.005, 0.0075, 0.01, 0.015), (0.1, 0.2, 0.4), (30, 40, 50, 60)
METRICS = ["f1", "iou", "dogruluk", "precision", "recall"]


def method_configs():
    """Denenecek (yöntem, clahe, parametre) listesini üretir."""
    configs = []
    for clahe in (False, True):
        configs += [("sabit", clahe, {"value": v}) for v in FIXED_VALUES]
        configs += [("otsu", clahe, {})]
        configs += [("adaptif", clahe, {"block_ratio": b, "c": c}) for b, c in itertools.product(BLOCK_RATIOS, C_VALUES)]
        configs += [("golge_adaptif", clahe, {"kernel_ratio": k, "block_ratio": b, "c": c})
                    for k, b, c in itertools.product(KERNEL_RATIOS, BLOCK_RATIOS, C_VALUES)]
    return configs


def refined_configs():
    """İkinci turun ayarları: ilk turun seçtikleri + gölge+adaptif için genişletilmiş arama."""
    return FIRST_ROUND_BEST + [("golge_adaptif", False, {"kernel_ratio": k, "block_ratio": b, "c": c})
                               for k, b, c in itertools.product(REFINE_KERNELS, REFINE_BLOCKS, REFINE_C)]


def clean_configs():
    """Denenecek temizlik ayarları; ilk sıradaki (hepsi 0) "temizlik yok" demektir."""
    return [{"open_px": o, "min_area": a, "close_px": c}
            for o, a, c in itertools.product(OPEN_VALUES, AREA_VALUES, CLOSE_VALUES)]


def scores(pred, truth):
    """İki mantıksal maskeden F1 (Dice), IoU, piksel doğruluğu, precision, recall hesaplar."""
    tp = int(np.count_nonzero(pred & truth))
    n_pred, n_truth = int(np.count_nonzero(pred)), int(np.count_nonzero(truth))
    union = n_pred + n_truth - tp
    return {"f1": 2 * tp / max(n_pred + n_truth, 1), "iou": tp / max(union, 1), "dogruluk": 1 - (union - tp) / truth.size,
            "precision": tp / max(n_pred, 1), "recall": tp / max(n_truth, 1)}


def load_pair(image_path, mask_path):
    """Görüntü ve maskeyi aynı yön ve boyutta okur.

    Çıktı: (BGR görüntü, mantıksal maske, yön) veya hizalanamazsa (None, None, neden).
    Neden iki yön: bazı fotoğraflar EXIF ile dönük, maskenin hangi yönde çizildiği yazmıyor. Boyutu tutan yön alınır;
    ikisi de tutuyorsa Otsu ile daha çok örtüşen seçilir.
    """
    with Image.open(mask_path) as m:
        truth = np.asarray(ImageOps.exif_transpose(m).convert("L")) < MASK_THRESHOLD
    raw = Image.open(image_path)
    candidates = {"ham": raw.convert("RGB")}
    if raw.getexif().get(274, 1) != 1:
        candidates["exif"] = ImageOps.exif_transpose(raw).convert("RGB")
    best = (None, None, "boyut_uyumsuz")
    best_f1 = -1.0
    for name, image in candidates.items():
        if abs(image.width / image.height / (truth.shape[1] / truth.shape[0]) - 1) > MAX_ASPECT_DIFF:
            continue
        bgr = pp.resize_to_work(cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR))
        resized = cv2.resize(truth.astype(np.float32), (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_AREA) >= 0.5
        f1 = scores(pp.threshold_otsu(pp.to_gray(bgr)) > 0, resized)["f1"]
        if f1 > best_f1:
            best, best_f1 = (bgr, resized, name), f1
    return best


def evaluate_one(job):
    """Tek görüntüde verilen ayarların hepsini dener. Girdi: (satır, ayarlar). Çıktı: metrik satırları."""
    row, configs = job
    cv2.setNumThreads(1)  # Neden: paralellik görüntü düzeyinde; iç içe iş parçacıkları yavaşlatır.
    image, truth, orientation = load_pair(row["image_path"], row["mask_path"])
    if image is None:
        return [{"drafter": row["drafter"], "sample": row["sample"], "split": row["split"], "ayar": -1, "yon": orientation}]
    gray, out, cache = pp.to_gray(image), [], {}
    for index, (method, clahe, params, clean) in configs:
        key = (method, clahe, tuple(params.items()))
        if key not in cache:
            cache = {key: pp.binarize(gray, method, clahe, **params)}  # Yalnız son eşikleme saklanır (bellek).
        ink = cache[key] if clean is None else pp.clean_mask(cache[key], **clean)
        out.append({"drafter": row["drafter"], "sample": row["sample"], "split": row["split"], "ayar": index,
                    "yon": orientation, "murekkep_orani": float(truth.mean()), **scores(ink > 0, truth)})
    return out


def evaluate(rows, configs, workers):
    """Bütün görüntüleri paralel değerlendirir. configs: (yöntem, clahe, parametre, temizlik) listesi. Çıktı: DataFrame."""
    jobs = [(row, list(enumerate(configs))) for row in rows]
    with ProcessPoolExecutor(workers) as pool:
        return pd.DataFrame([r for part in pool.map(evaluate_one, jobs) for r in part])


def best_per_method(frame, configs):
    """Her yöntem için görüntü başına F1 ortalaması en yüksek ayarı seçer. Çıktı: {yöntem: ayar numarası}."""
    mean = frame[frame.ayar >= 0].groupby("ayar").f1.mean()
    return {m: int(mean[[i for i in mean.index if configs[i][0] == m]].idxmax()) for m in pp.METHODS}


def tune(rows, workers, configs):
    """Eğitim maskelerinde önce eşikleme, sonra temizlik ayarını seçer.

    Çıktı: (temizliksiz ayarlar, temizlikli ayarlar, bütün denemelerin tablosu); ilk ikisi {yöntem: ayar}.
    Neden iki adımda: hepsini birlikte denemek 24 kat daha uzun sürerdi.
    """
    stage1 = [(m, c, p, None) for m, c, p in configs]
    frame1 = evaluate(rows, stage1, workers)
    raw = {m: stage1[i] for m, i in best_per_method(frame1, stage1).items()}
    stage2 = [(*raw[m][:3], clean) for m in pp.METHODS for clean in clean_configs()]
    frame2 = evaluate(rows, stage2, workers)
    cleaned = {m: stage2[i] for m, i in best_per_method(frame2, stage2).items()}
    tables = []
    for name, frame, configs in (("esikleme", frame1, stage1), ("temizlik", frame2, stage2)):
        mean = frame[frame.ayar >= 0].groupby("ayar")[METRICS].mean().reset_index()
        for k, column in enumerate(("yontem", "clahe", "parametre", "temizlik")):
            mean[column] = [str(configs[i][k]) for i in mean.ayar]
        tables.append(mean.assign(adim=name))
    return raw, cleaned, pd.concat(tables, ignore_index=True)


def edge_warnings(chosen, configs):
    """Seçilen değer denenen aralığın ucundaysa uyarı üretir (en iyi değer aralığın dışında olabilir)."""
    warnings = []
    for method, (_, _, params, _) in chosen.items():
        for key, value in params.items():
            tried = {p[key] for m, _, p in configs if m == method}
            if len(tried) > 1 and value in (min(tried), max(tried)):
                warnings.append(f"{method}: {key}={value} denenen aralığın ucunda")
    return warnings


def summarize(frame, configs):
    """Bölme ve ayar başına ortalama metrikler, F1 medyanı ve en kötü çizerin F1'i."""
    ok = frame[frame.ayar >= 0]
    table = ok.groupby(["split", "ayar"])[METRICS].mean()
    table["f1_medyan"] = ok.groupby(["split", "ayar"]).f1.median()
    table["f1_en_kotu_cizer"] = ok.groupby(["split", "ayar", "drafter"]).f1.mean().groupby(["split", "ayar"]).min()
    table["n"] = ok.groupby(["split", "ayar"]).size()
    table = table.reset_index()
    table.insert(1, "yontem", [configs[i][0] for i in table.ayar])
    table.insert(2, "temizlik", ["yok" if configs[i][3] is None else "var" for i in table.ayar])
    table["ayarlar"] = [str(configs[i][1:]) for i in table.ayar]
    return table.drop(columns="ayar").round(4)


def comparison_figure(row, configs, path, height=420):
    """Bir görüntü için fotoğraf, maske ve yöntem sonuçlarını F1 değerleriyle yan yana kaydeder."""
    image, truth, _ = load_pair(row["image_path"], row["mask_path"])
    gray = pp.to_gray(image)
    panels = [("fotograf", image), ("maske", np.where(truth, 0, 255).astype(np.uint8))]
    for method, clahe, params, clean in configs:
        ink = pp.binarize(gray, method, clahe, **params)
        ink = ink if clean is None else pp.clean_mask(ink, **clean)
        panels.append((f"{method} F1={scores(ink > 0, truth)['f1']:.2f}", 255 - ink))
    tiles = []
    for title, panel in panels:
        panel = panel if panel.ndim == 3 else cv2.cvtColor(panel, cv2.COLOR_GRAY2BGR)
        scale = min(height / panel.shape[0], 700 / panel.shape[1])
        small = cv2.resize(panel, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        tile = np.full((height + 40, 710, 3), 200, np.uint8)
        tile[40:40 + small.shape[0], :small.shape[1]] = small
        cv2.putText(tile, title, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 180), 2)
        tiles.append(tile)
    pp.save_step(Path(path).parent, Path(path).name, np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:])]))
