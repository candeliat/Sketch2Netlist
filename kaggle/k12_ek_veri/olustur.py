"""notebooks/kaggle_12_ek_veri.ipynb ve kaggle_13_sentetik.ipynb dosyalarını üretir (Aşama 4b: ek veriyle eğitim).

Taban kaggle_3_egitim_1280 not defteridir; aynı model, çözünürlük ve tohum kullanılır, tek fark eğitim verisidir:
kaggle_12 = CGHD + Digitize-HCD, kaggle_13 = CGHD + Digitize-HCD + sentetik.
Kullanım: python kaggle/k12_ek_veri/olustur.py [--deneme]   (--deneme: 1 dönem, zincir sınaması)
"""
import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[2]
EXPERIMENTS = {"kaggle_12_ek_veri": "hcd", "kaggle_13_sentetik": "hcd_sentetik"}
INTRO = """# Aşama 4b — Ek veriyle eğitim: {name}
Taban: `kaggle_3_egitim_1280` (aynı model, 1280 piksel, aynı tohum). Tek fark eğitim verisi; doğrulama ve test aynı.
Girdiler: `kaggle-1-veri-hazirlama`, `kaggle-3-egitim-1280` (sözde etiket için best.pt), `ashvanths/digitised-hcd`
(N. Ahmed vd., Digitize-HCD, Data in Brief 59, 2025, 111315)."""
ADD_DATA = """import sys
sys.path.insert(0, "/kaggle/working")
from src import extra_data
PREVIEW = WORK / "onizleme"; PREVIEW.mkdir(exist_ok=True)
names = list(yaml.safe_load(DATA_YAML.read_text())["names"].values()) if isinstance(yaml.safe_load(DATA_YAML.read_text())["names"], dict) \\
    else yaml.safe_load(DATA_YAML.read_text())["names"]
marker = LOCAL_DATA / "ek_veri.json"
if not marker.exists():
    previous = next(p for p in find_input_file("best.pt") if "egitim_ciktilari" in str(p) and "egitim-1280" in str(p))
    added = {"hcd": extra_data.add_hcd("/kaggle/input", LOCAL_DATA, names, previous, names.index("text"))}
    extra_data.preview(LOCAL_DATA, "hcd_", PREVIEW, names)
    if EXPERIMENT == "hcd_sentetik":
        added["sentetik"] = extra_data.add_synthetic(LOCAL_DATA, names, names.index("text"))
        extra_data.preview(LOCAL_DATA, "sen_", PREVIEW, names)
    marker.write_text(json.dumps(added))
    (PREVIEW / "eklenen.json").write_text(json.dumps(added, indent=1))
print(marker.read_text())
print("eğitim görüntüsü:", len(list((LOCAL_DATA / "images/train").glob("*.jpg"))))"""


def replace(text, old, new):
    """Tam bir kez geçmesi gereken metni değiştirir; geçmiyorsa durur (taban not defteri değişmişse fark edilsin)."""
    if text.count(old) != 1:
        raise ValueError(f"{text.count(old)} kez bulundu: {old[:60]}")
    return text.replace(old, new)


def build(name, experiment, trial):
    """Taban not defterinden bir deneyin not defterini üretir."""
    nb = nbf.read(ROOT / "notebooks" / "kaggle_3_egitim_1280.ipynb", 4)
    cells = []
    for cell in nb.cells:
        source = cell.source
        if "EXPERIMENTS = {" in source:
            source = replace(source, 'EXPERIMENT = "imgsz1280" ', f'EXPERIMENT = "{experiment}" ')
            source = replace(source, '    "imgsz1280": {', '    "hcd": {"model": "yolo26s.pt", "imgsz": 1280},\n'
                             '    "hcd_sentetik": {"model": "yolo26s.pt", "imgsz": 1280},\n    "imgsz1280": {')
            source = replace(source, 'f"yolo26s_{IMG_SIZE}"', 'f"yolo26s_{IMG_SIZE}_{EXPERIMENT}"')
            if trial:
                source = replace(source, "EPOCHS = 100 ", "EPOCHS = 1 ")
        cells.append(nbf.v4.new_markdown_cell(source) if cell.cell_type == "markdown" else nbf.v4.new_code_cell(source))
        if "DATA_YAML = prepare_dataset()" in source:
            cells.append(nbf.v4.new_markdown_cell("## 1b. Eğitim kümesine ek veri"))
            cells.append(nbf.v4.new_code_cell("!mkdir -p /kaggle/working/src && touch /kaggle/working/src/__init__.py"))
            code = (ROOT / "src" / "extra_data.py").read_text(encoding="utf-8")
            cells.append(nbf.v4.new_code_cell(f"%%writefile /kaggle/working/src/extra_data.py\n{code}"))
            cells.append(nbf.v4.new_code_cell(ADD_DATA))
    cells[0] = nbf.v4.new_markdown_cell(INTRO.format(name=experiment) + ("\n\n**DENEME** (1 dönem)." if trial else ""))
    out = nbf.v4.new_notebook(cells=cells, metadata=nb.metadata)
    nbf.validate(out)
    nbf.write(out, ROOT / "notebooks" / f"{name}.ipynb")


if __name__ == "__main__":
    for notebook, kind in EXPERIMENTS.items():
        build(notebook, kind, "--deneme" in sys.argv)
    print("yazıldı", "(deneme)" if "--deneme" in sys.argv else "(tam)")
