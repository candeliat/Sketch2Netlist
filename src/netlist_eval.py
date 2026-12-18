"""Aşama 7 — Uçtan uca netlist değerlendirmesi (Kaggle'da: python -m src.netlist_eval <adım>; puanlama yerelde).

Görüntüler: Aşama 6'nın maskeli doğrulama + test görüntüleri (bağlantı F1'i aynı referansla ölçülsün diye).
Zincir: tespit (gerçek / YOLO) → yön modeli → tel düğümleri (varsayılan ayar) → uç rolleri → OCR yazıları (Kaggle 7
okumaları, bağlamlı çözme ocr.CONTEXT_MARGIN) → SPICE → ngspice çalışma noktası.
Ayarlar doğrulamada seçilir; test yalnız raporlanır.
"""
import json
import os
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import pandas as pd

from src import detection, netlist, ocr, ocr_eval, orientation, roles, wires, wires_eval

OUT = Path(os.environ.get("WIRES_OUT", "/kaggle/working/asama7"))
# Akım kaynağı modelini eğiten not defteri (models/akim.pt = Kaggle 15); girdilerde yoksa yalnız ana model.
CURRENT_KERNEL = "kaggle-15-akim"
INPUT = Path(os.environ.get("NETLIST_INPUT", "/kaggle/input"))
CIR = OUT / "cir"
# Ölçülen ayarlar: yanlış birleşme kuralları (wires.py: köprüdeki birleşim, saran kutu, değmeyen mürekkep) kapalı / açık. Önceki eklemelerin
# katkısı önceki koşularda ölçüldü (outputs/kaggle10_*); "" = uygulamadaki hâl.
VARIANTS = {"-onceki": False, "": True}
MERGE_RULES = ("PREFER_CROSSOVER", "DROP_CONTAINERS", "DROP_ISLANDS")
NGSPICE_TIMEOUT = 30  # saniye; çalışma noktası küçük devrede anında biter, takılan çözüm hata sayılır.
# Boşta düğüm deneyi: her düğümden 0'a 1 TΩ. Neden: kopuk tel yüzünden çözülemeyen devreleri diğer hatalardan ayırır;
# direnç gerçek akımları değiştirmeyecek kadar büyük. Netlist bu satırı artık boşta düğüm varken uyarıyla kendisi de ekliyor (netlist.RSHUNT_LINE); bu ölçümden sonraki koşularda "sonuc" sütunu eskisiyle karşılaştırılamaz.
RSHUNT_LINE = ".options rshunt=1e12"


def k7_folder():
    """Kaggle 7 çıktısının (okumalar) klasörü."""
    return next(INPUT.rglob("okuma_ince_ayar_gercek.csv")).parent


def texts_by_image(folder, source, names):
    """Kaggle 7 ince ayarlı okumalarından, bağlamlı çözme uygulanmış yazılar: {görüntü: [{"kutu", "metin"}]}."""
    frame, arrays, characters = ocr_eval.load_model_readings(folder, "ince_ayar", source)
    frame = frame[frame.goruntu.isin(names)]
    cache = ocr_eval.context_cache(frame, arrays, characters, ocr_eval.components_by_image(source, folder))
    frame = frame.assign(okunan=ocr_eval.apply_context(frame, cache, ocr.CONTEXT_MARGIN))
    return {name: [{"kutu": [r.x1, r.y1, r.x2, r.y2], "metin": r.okunan} for r in g.itertuples()]
            for name, g in frame.groupby("goruntu")}


def run_one(image, dets, prepared, angles, nets, texts, use_supplies=True):
    """Tek görüntü × kutu kaynağı için roller ve netlist (angles={} → yönsüz). Çıktı: kayıt sözlüğü (JSON'a yazılabilir) ve SPICE metni."""
    start = time.time()
    role_map = roles.assign_roles(dets, nets, angles, prepared < 128)
    result = netlist.build(dets, nets, role_map, texts, use_supplies)
    record = {"tespitler": dets, "dugumler": {str(k): v for k, v in nets["dugumler"].items()},
              "atilan": nets["atilan"], "acilar": {str(k): v for k, v in angles.items()}, "elemanlar": result["elemanlar"],
              "atlananlar": result["atlananlar"], "uyarilar": result["uyarilar"], "sure": round(time.time() - start, 2)}
    return record, result["spice"]


def run_variants(image, dets, model, texts):
    """Aynı görüntüde VARIANTS'taki her ayarla netlist. Tel girdisi ayarlardan bağımsız, bir kez hesaplanır. Çıktı: {ek: (kayıt, spice)}."""
    out = {}
    try:
        ink = wires.wire_input(image, detections=dets)
        for name, enabled in VARIANTS.items():
            for rule in MERGE_RULES:
                setattr(wires, rule, enabled)
            nets = wires.extract_nets(image, dets, prepared=ink)
            angles = roles.element_angles(model, image, dets, nets, ink < 128)
            out[name] = run_one(image, dets, ink, angles, nets, texts)
    except Exception as error:  # noqa: BLE001 — tek görüntünün hatası bütün ölçümü durdurmasın; kaydedilir
        return {name: ({"hata": repr(error)[:300]}, None) for name in VARIANTS}
    return out


def scaled_detector():
    """Uygulamadaki tespit: ana model + (girdilerde varsa) akım kaynağı modeli (detection.load_detector)."""
    main = wires_eval.find_weights(wires_eval.MAIN_DETECTOR_KERNEL)
    has_current = any(CURRENT_KERNEL in str(p) for p in INPUT.rglob("best.pt"))
    current = wires_eval.find_weights(CURRENT_KERNEL) if has_current else Path("yok")
    print("tespit:", main, "| akım kaynağı:", current if has_current else "YOK", flush=True)
    return detection.load_detector(main, current)


def detect_boxes():
    """YOLO kutuları: düz (önceki ölçümlerle aynı) ve uygulamadaki ölçek düzeltmeli. Çıktı: yolo_kutular.json, yolo_olcek_kutular.json."""
    wires_eval.run_yolo()
    model, out, ocr_eval.DATA = scaled_detector(), {}, wires_eval.DATA
    for row in pd.read_csv(OUT / "goruntuler.csv").itertuples():
        out[row.yolo_name] = detection.detect(model, ocr_eval.load_image(row))[0]
    (OUT / "yolo_olcek_kutular.json").write_text(json.dumps(out), encoding="utf-8")


def build_all():
    """Bütün görüntüler için netlist üretir. Çıktı: netlist.json, cir/<görüntü>_<kaynak>.cir."""
    _, meta = ocr_eval.read_manifest()
    mapping = json.loads(meta.read("class_mapping.json"))
    detected = json.loads((OUT / "yolo_kutular.json").read_text(encoding="utf-8"))
    # Yön modeli yoksa (Kaggle 9 girdisi eklenmemiş) roller temel duruşla varsayılır: karşılaştırma (ablasyon) ölçümü.
    weights = next(INPUT.rglob("yon/egitim/weights/best.pt"), None)
    model = orientation.load_model(weights) if weights else None
    print("yön modeli:", weights or "YOK (roller varsayılan)", flush=True)
    images = pd.read_csv(OUT / "goruntuler.csv")
    scaled = json.loads((OUT / "yolo_olcek_kutular.json").read_text(encoding="utf-8"))
    texts = {s: texts_by_image(k7_folder(), s, set(images.yolo_name)) for s in ("gercek", "yolo")}
    texts["yolo-olcek"] = texts["yolo"]  # Yazılar düz YOLO kutularından okunmuştu; yeniden OCR gerekmesin diye aynısı.
    ocr_eval.DATA, records = wires_eval.DATA, {}
    CIR.mkdir(parents=True, exist_ok=True)
    for row in images.itertuples():
        image = ocr_eval.load_image(row)
        for source, dets in (("gercek", wires_eval.truth_detections(meta, mapping, row.yolo_name)), ("yolo", detected[row.yolo_name]),
                             ("yolo-olcek", scaled[row.yolo_name])):
            for variant, (record, spice) in run_variants(image, dets, model, texts[source].get(row.yolo_name, [])).items():
                records[f"{row.yolo_name}|{source}{variant}"] = record
                if spice:
                    (CIR / f"{row.yolo_name}_{source}{variant}.cir").write_text(spice, encoding="utf-8")
        print(row.yolo_name, "tamam", flush=True)
    (OUT / "netlist.json").write_text(json.dumps(records), encoding="utf-8")


def simulate(path):
    """Tek .cir dosyasını ngspice ile çözer. Çıktı: (sonuç adı, günlük)."""
    try:
        done = subprocess.run(["ngspice", "-b", str(path)], capture_output=True, text=True, timeout=NGSPICE_TIMEOUT)
    except subprocess.TimeoutExpired:
        return "zaman_asimi", "zaman aşımı"
    log = done.stdout + done.stderr
    return netlist.classify_log(log, done.returncode), log


def run_ngspice():
    """Her .cir dosyasında ngspice çalışma noktası analizi. Çıktı: ngspice_sonuclari.csv ve günlükler (cir/*.log)."""
    rows = []
    for path in sorted(CIR.glob("*.cir")):
        result, log = simulate(path)
        shunted = path.with_suffix(".rshunt")
        shunted.write_text(path.read_text(encoding="utf-8").replace("\n.op\n", f"\n{RSHUNT_LINE}\n.op\n"), encoding="utf-8")
        path.with_suffix(".log").write_text(log, encoding="utf-8")
        name, source = path.stem.rsplit("_", 1)
        rows.append({"goruntu": name, "kaynak": source, "sonuc": result, "sonuc_rshunt": simulate(shunted)[0]})
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "ngspice_sonuclari.csv", index=False)
    print(table.groupby(["kaynak", "sonuc"]).size().to_string())


def image_row(name, record, reference, row, ngspice):
    """Tek görüntü × kaynak için ölçüm satırı: bağlantı çiftleri, değer kaynakları, rol yöntemleri, ngspice sonucu."""
    effective = (int(row.eff_w), int(row.eff_h))
    frame, _ = wires_eval.choose_frame(reference, record["tespitler"], effective)
    counts = wires_eval.pair_counts(reference, frame, effective, record)
    elements = record["elemanlar"]
    methods = [m for e in elements for m in e["yontemler"].values()]
    valued = [e for e in elements if e.get("deger_kaynagi") in ("ocr", "varsayilan")]
    return {**counts, "eleman": len(elements), "eksik_baglanti": sum(e["satir"].startswith("*") for e in elements),
            "deger_ocr": sum(e.get("deger_kaynagi") == "ocr" for e in valued), "deger_gereken": len(valued),
            "rol_olculen": sum(m in ("yon", "ok", "isaret") for m in methods), "rol_varsayilan": methods.count("varsayilan"),
            "transistor": sum(e["sinif"] == "transistor.bjt" for e in elements),
            "tip_parca_adi": sum(e.get("tip_kaynagi") == "parca_adi" for e in elements),
            "toprak_yok": int(any("toprak" in w for w in record["uyarilar"])), "ngspice": ngspice.get("sonuc", "yok"),
            "ngspice_rshunt": ngspice.get("sonuc_rshunt", "yok")}


def score(folder=OUT):
    """Yerel puanlama. Çıktı: netlist_puanlar.csv (görüntü başına) ve netlist_ozet.csv (bölme × kaynak)."""
    folder = Path(folder)
    records = json.loads((folder / "netlist.json").read_text(encoding="utf-8"))
    references = json.loads((folder / "referans.json").read_text(encoding="utf-8"))
    images = pd.read_csv(folder / "goruntuler.csv").set_index("yolo_name")
    spice = pd.read_csv(folder / "ngspice_sonuclari.csv").set_index(["goruntu", "kaynak"]).to_dict("index")
    rows = []
    for key, record in records.items():
        name, source = key.split("|")
        base = {"goruntu": name, "split": images.loc[name].split, "kaynak": source, "hata": record.get("hata", "")}
        if "hata" not in record:
            base.update(image_row(name, record, references[name], images.loc[name], spice.get((name, source), {})))
        rows.append(base)
    table = pd.DataFrame(rows)
    table.to_csv(folder / "netlist_puanlar.csv", index=False)
    return summarize(table, folder)


def summarize(table, folder):
    """Bölme × kaynak özeti: bağlantı F1, ngspice başarı oranı, OCR'dan gelen değer oranı, ölçülen rol oranı."""
    rows = []
    for (split, source), g in table.groupby(["split", "kaynak"]):
        tp, fp, fn = g.dogru.sum(), g.yanlis.sum(), g.kacan.sum()
        rows.append({"split": split, "kaynak": source, "goruntu": len(g), "hata": int((g.hata.fillna("") != "").sum()),
                     "baglanti_f1": round(2 * tp / max(2 * tp + fp + fn, 1), 4), "tam_devre": round(g.tam.mean(), 3),
                     "ngspice_basarili": round((g.ngspice == "basarili").mean(), 3),
                     "ngspice_rshunt_basarili": round((g.ngspice_rshunt == "basarili").mean(), 3),
                     "deger_ocr_orani": round(g.deger_ocr.sum() / max(g.deger_gereken.sum(), 1), 3),
                     "rol_olculen_orani": round(g.rol_olculen.sum() / max(g.rol_olculen.sum() + g.rol_varsayilan.sum(), 1), 3),
                     "transistor_tip_parca_adi": f"{int(g.tip_parca_adi.sum())}/{int(g.transistor.sum())}",
                     "eksik_baglantili_eleman": f"{int(g.eksik_baglanti.sum())}/{int(g.eleman.sum())}",
                     "toprak_yok": int(g.toprak_yok.sum())})
        errors = g.ngspice.value_counts().to_dict()
        rows[-1]["ngspice_dagilim"] = json.dumps(errors, ensure_ascii=False)
    summary = pd.DataFrame(rows)
    summary.to_csv(folder / "netlist_ozet.csv", index=False)
    return summary


STEPS = {"hazirla": wires_eval.prepare, "referans": wires_eval.build_references, "yolo": detect_boxes,
         "netlist": build_all, "ngspice": run_ngspice}

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    STEPS[sys.argv[1]]()
