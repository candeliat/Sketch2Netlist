"""notebooks/kaggle_15_akim.ipynb dosyasını üretir (Aşama 4c: akım kaynağı sınıflarıyla eğitim).

Taban Kaggle 12'nin not defteridir (CGHD + Digitize-HCD, aynı model, çözünürlük ve tohum). İki fark: akım kaynakları "diğer eleman"
yerine current.dc / current.ac sınıfı, ve HCD'nin son %15'i eğitime girmeyip akım kaynağı başarısını ölçmeye ayrılıyor.
Kullanım: python kaggle/k15_akim/olustur.py [--deneme]   (--deneme: 1 dönem, zincir sınaması)
"""
import importlib.util
import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[2]
NAME = "kaggle_15_akim"
INTRO = """# Aşama 4c — Akım kaynağı sınıflarıyla eğitim
Taban: `kaggle_12_ek_veri` (aynı model, 1280 piksel, aynı tohum). Farklar: iki yeni sınıf (current.dc, current.ac) ve eğitimden ayrılan
Digitize-HCD bölümü (%15). CGHD doğrulama ve test aynı kalır; orada akım kaynağı yok, başarısı ayrılan HCD bölümünde ölçülür.
Girdiler: `kaggle-1-veri-hazirlama`, `kaggle-3-egitim-1280` (sözde etiket için best.pt), `ashvanths/digitised-hcd`
(N. Ahmed vd., Digitize-HCD, Data in Brief 59, 2025, 111315)."""
HOLDOUT_RATIO = 0.15  # ~190 çizim, sınıf başına yaklaşık 60-120 akım kaynağı: recall için yeterli, eğitimden az örnek eksiltiyor.
EVALUATE_HCD = '''def evaluate_hcd(weights):
    """Modeli eğitime girmeyen HCD çizimlerinde ölçer. Çıktı: sınıf tablosu (DataFrame).
    Neden ayrı: CGHD testinde akım kaynağı yok; yeni sınıfların başarısı yalnız burada görülebilir."""
    cfg = yaml.safe_load(DATA_YAML.read_text())
    cfg["val"] = f"images/{extra_data.HOLDOUT_SPLIT}"
    path = LOCAL_DATA / "hcd_val.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
    m = YOLO(str(weights)).val(data=str(path), split="val", imgsz=IMG_SIZE, batch=BATCH, device=DEVICE, plots=True,
                               project=str(RUNS_DIR), name=f"{RUN_NAME}_hcd", exist_ok=True)
    rows = [dict(zip(("precision", "recall", "mAP50", "mAP50-95"), m.box.class_result(i)), sinif=m.names[int(c)], ornek=int(m.nt_per_class[c]))
            for i, c in enumerate(m.box.ap_class_index)]
    return pd.DataFrame(rows).sort_values("mAP50-95")


if TRAINING_DONE:
    hcd_table = evaluate_hcd(RUN_DIR / "weights" / "best.pt")
    hcd_table.to_csv(OUT_DIR / "hcd_sinif_metrikleri.csv", index=False)
    for f in (RUNS_DIR / f"{RUN_NAME}_hcd").glob("confusion_matrix*.png"):
        shutil.copy2(f, OUT_DIR / f"hcd_{f.name}")
    print(hcd_table.round(3).to_string(index=False))'''


def load_base():
    """Kaggle 12'nin üretici betiğini modül olarak yükler (aynı taban ikinci kez yazılmasın)."""
    spec = importlib.util.spec_from_file_location("k12", ROOT / "kaggle" / "k12_ek_veri" / "olustur.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build(trial):
    """Kaggle 12 not defterini üretip yeni sınıfları, ayrılan HCD bölümünü ve onun ölçümünü ekler."""
    base, path = load_base(), ROOT / "notebooks" / f"{NAME}.ipynb"
    base.build(NAME, "hcd", trial)
    nb = nbf.read(path, 4)
    for cell in nb.cells:
        if "EXPERIMENTS = {" in cell.source:
            cell.source = base.replace(cell.source, 'EXPERIMENT = "hcd" ', 'EXPERIMENT = "hcd_akim" ')
            cell.source = base.replace(cell.source, '    "hcd": {', '    "hcd_akim": {"model": "yolo26s.pt", "imgsz": 1280},\n    "hcd": {')
        if "marker = LOCAL_DATA" in cell.source:
            cell.source = base.replace(cell.source, "marker = LOCAL_DATA", 'names = extra_data.add_classes(DATA_YAML, ["current.dc", "current.ac"])\n'
                                       "marker = LOCAL_DATA")
            cell.source = base.replace(cell.source, 'previous, names.index("text"))}', 'previous, names.index("text"),\n'
                                       f"                                         extra_data.CURRENT_MAP, {HOLDOUT_RATIO})}}")
            cell.source += '\nprint("ayrılan HCD:", len(list((LOCAL_DATA / "images" / extra_data.HOLDOUT_SPLIT).glob("*.jpg"))), "| sınıflar:", names)'
    nb.cells[0].source = INTRO + ("\n\n**DENEME** (1 dönem)." if trial else "")
    nb.cells += [nbf.v4.new_markdown_cell("## 8. Akım kaynakları: eğitime girmeyen HCD çizimlerinde ölçüm"), nbf.v4.new_code_cell(EVALUATE_HCD)]
    nbf.validate(nb)
    nbf.write(nb, path)


if __name__ == "__main__":
    build("--deneme" in sys.argv)
    print("yazıldı", "(deneme)" if "--deneme" in sys.argv else "(tam)")
