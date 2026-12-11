"""notebooks/kaggle_8_tel.ipynb dosyasını üretir (Aşama 6: tel bağlantılarının değerlendirmesi).

src/ ve third_party/ dosyaları not defterine aynen, düz metin olarak gömülür (tek kaynak; ne çalıştığı görünsün diye).
Kullanım: python kaggle/k8_tel/olustur.py [--deneme]   (--deneme: 4 görüntü, zincir sınaması)
"""
import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[2]
INTRO = """# Aşama 6 — Tel bağlantıları: referans üretimi ve tahminler
GPU GEREKMEZ, internet açık olmalı (Zenodo). Girdiler: `kaggle-1-veri-hazirlama` (etiketler, bölme), `kaggle-3-egitim-1280` (YOLO).
Referans: CGHD maske + poligonlarından (cghd_ref.py, circuit-digitization, MIT). Doğrulama ve test çizerlerinin maskeli
görüntüleri. Puanlama ve ayar seçimi yerelde yapılır (doğrulamada seçilir, test bir kez ölçülür)."""
INSTALL = "!pip install -q ultralytics==8.4.226 2>&1 | tail -2"
RUN = """import os, subprocess, sys
ENV = dict(os.environ, WIRES_LIMIT="{limit}", PYTHONUNBUFFERED="1")
def run(step):
    \"\"\"Bir adımı ayrı süreçte çalıştırır, çıktısını gösterir, hata verirse durur.\"\"\"
    process = subprocess.Popen([sys.executable, "-u", "-m", "src.wires_eval", step], cwd="/kaggle/working", env=ENV,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in process.stdout:
        print(line, end="")
    if process.wait():
        raise RuntimeError(f"{{step}} adımı hata verdi")
"""
STEPS = ("hazirla", "referans", "yolo", "tahmin")
SRC_FILES = ("__init__.py", "ocr.py", "zenodo_zip.py", "ocr_eval.py", "preprocessing.py", "wires.py", "wires_eval.py")


def code_cells():
    """src/ ve third_party/circuit_digitization/ dosyaları için %%writefile hücreleri."""
    cells = []
    for name in SRC_FILES:
        code = (ROOT / "src" / name).read_text(encoding="utf-8-sig")
        cells.append(nbf.v4.new_code_cell(f"%%writefile /kaggle/working/src/{name}\n{code}"))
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
    nbf.write(nb, ROOT / "notebooks" / "kaggle_8_tel.ipynb")
    print("yazıldı", "(deneme)" if trial else "(tam)", len(cells), "hücre")


if __name__ == "__main__":
    main()
