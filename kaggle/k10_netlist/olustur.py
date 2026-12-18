"""notebooks/kaggle_10_netlist.ipynb dosyasını üretir (Aşama 7: uçtan uca netlist ve ngspice denetimi).

src/ ve third_party/ dosyaları not defterine aynen, düz metin olarak gömülür (tek kaynak; ne çalıştığı görünsün diye).
Kullanım: python kaggle/k10_netlist/olustur.py [--deneme]   (--deneme: 4 görüntü, zincir sınaması)
"""
import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[2]
INTRO = """# Aşama 7 — Uçtan uca netlist: yön modeli + tel düğümleri + uç rolleri + OCR → SPICE → ngspice
GPU GEREKMEZ, internet açık olmalı (Zenodo, apt). Girdiler: `kaggle-1-veri-hazirlama`, `kaggle-3-egitim-1280` (YOLO),
`kaggle-7-ocr-aday` (ince ayarlı OCR okumaları), `kaggle-9-yon` (yön modeli), `kaggle-15-akim` (akım kaynağı modeli; yalnız
uygulamadaki ölçek düzeltmeli tespitte, ana modelin yanında). Görüntüler: Aşama 6'nın maskeli doğrulama + test
görüntüleri. Puanlama yerelde (doğrulamada seçim, test bir kez)."""
INSTALL = "!pip install -q ultralytics==8.4.226 2>&1 | tail -2\n!apt-get -qq update && apt-get -qq install -y ngspice > /dev/null && ngspice -v | head -2"
RUN = """import os, subprocess, sys
ENV = dict(os.environ, WIRES_LIMIT="{limit}", WIRES_OUT="/kaggle/working/asama7", PYTHONUNBUFFERED="1")
def run(step):
    \"\"\"Bir adımı ayrı süreçte çalıştırır, çıktısını gösterir, hata verirse durur.\"\"\"
    process = subprocess.Popen([sys.executable, "-u", "-m", "src.netlist_eval", step], cwd="/kaggle/working", env=ENV,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in process.stdout:
        print(line, end="")
    if process.wait():
        raise RuntimeError(f"{{step}} adımı hata verdi")
"""
STEPS = ("hazirla", "referans", "yolo", "netlist", "ngspice")
SRC_FILES = ("__init__.py", "ocr.py", "ctc.py", "zenodo_zip.py", "ocr_eval.py", "preprocessing.py", "wires.py", "wires_eval.py",
             "detection.py", "orientation.py", "emitter.py", "roles.py", "supply.py", "netlist.py", "netlist_eval.py")


def code_cells():
    """src/ ve third_party/circuit_digitization/ dosyaları için %%writefile hücreleri."""
    cells = []
    for name in SRC_FILES:
        code = (ROOT / "src" / name).read_text(encoding="utf-8-sig")
        cells.append(nbf.v4.new_code_cell(f"%%writefile /kaggle/working/src/{name}\n{code}" if code.strip()
                                          else f"!touch /kaggle/working/src/{name}"))
    third = ROOT / "third_party" / "circuit_digitization"
    folders = sorted({p.parent.relative_to(ROOT).as_posix() for p in third.rglob("*.py")})
    cells.append(nbf.v4.new_code_cell("\n".join(f"!mkdir -p /kaggle/working/{f}" for f in folders)))
    for path in sorted(third.rglob("*.py")):
        rel, text = path.relative_to(ROOT).as_posix(), path.read_text(encoding="utf-8")
        # Boş dosyada %%writefile hata veriyor (gövde boş olamaz); boş paket dosyaları touch ile oluşturulur.
        cells.append(nbf.v4.new_code_cell(f"%%writefile /kaggle/working/{rel}\n{text}" if text.strip()
                                          else f"!touch /kaggle/working/{rel}"))
    return cells


def main():
    """Hücreleri birleştirip not defterini yazar."""
    trial = "--deneme" in sys.argv
    cells = [nbf.v4.new_markdown_cell(INTRO + ("\n\n**DENEME SÜRÜMÜ** (4 görüntü)." if trial else "")),
             nbf.v4.new_code_cell("!mkdir -p /kaggle/working/src")]
    cells += code_cells()
    cells += [nbf.v4.new_code_cell(INSTALL), nbf.v4.new_code_cell(RUN.format(limit=4 if trial else 0))]
    cells += [nbf.v4.new_code_cell(f'run("{step}")') for step in STEPS]
    nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3",
                                                                    "language": "python"}})
    nbf.validate(nb)
    nbf.write(nb, ROOT / "notebooks" / "kaggle_10_netlist.ipynb")
    print("yazıldı", "(deneme)" if trial else "(tam)", len(cells), "hücre")


if __name__ == "__main__":
    main()
