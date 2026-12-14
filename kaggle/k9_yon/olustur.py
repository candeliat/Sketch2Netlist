"""notebooks/kaggle_9_yon.ipynb dosyasını üretir (Aşama 7: eleman yönü sınıflandırıcısı).

src/ dosyaları not defterine aynen gömülür (tek kaynak). Kullanım: python kaggle/k9_yon/olustur.py [--deneme]
--deneme: çizer başına 2 görüntü, 1 dönem (zincir sınaması).
"""
import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[2]
INTRO = """# Aşama 7 — Eleman yönü sınıflandırıcısı (diyot, kutuplu kondansatör, kaynak, transistör, op-amp)
GPU (T4) açık olmalı; internet açık (Ultralytics ön eğitimli ağırlıkları). Girdi: `kaggle-1-veri-hazirlama` (cghd_yolo.zip, meta.zip).
Etiket: CGHD XML `rotation` (0/90/180/270'e yuvarlanır). Eğitim: eğitim çizerleri (4 yöne döndürülerek çoğaltılır);
en iyi dönem doğrulamada seçilir; test bir kez ölçülür."""
INSTALL = "!pip install -q ultralytics==8.4.226 2>&1 | tail -2"
RUN = """import os, subprocess, sys
ENV = dict(os.environ, ORIENT_LIMIT="{limit}", ORIENT_EPOCHS="{epochs}", PYTHONUNBUFFERED="1")
def run(step):
    \"\"\"Bir adımı ayrı süreçte çalıştırır, çıktısını gösterir, hata verirse durur.\"\"\"
    process = subprocess.Popen([sys.executable, "-u", "-m", "src.orientation_train", step], cwd="/kaggle/working", env=ENV,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in process.stdout:
        print(line, end="")
    if process.wait():
        raise RuntimeError(f"{{step}} adımı hata verdi")
"""
STEPS = ("veri", "egit", "olc")
SRC_FILES = ("__init__.py", "orientation.py", "orientation_train.py")
# Çıktıda yalnız model ve tablolar kalsın: kırpıntı klasörü büyük ve indirilmesi gereksiz.
CLEAN = "!rm -rf /kaggle/working/yon/veri && du -sh /kaggle/working/yon"


def main():
    """Hücreleri birleştirip not defterini yazar."""
    trial = "--deneme" in sys.argv
    cells = [nbf.v4.new_markdown_cell(INTRO + ("\n\n**DENEME SÜRÜMÜ**" if trial else "")),
             nbf.v4.new_code_cell("!mkdir -p /kaggle/working/src")]
    for name in SRC_FILES:
        code = (ROOT / "src" / name).read_text(encoding="utf-8-sig")
        cells.append(nbf.v4.new_code_cell(f"%%writefile /kaggle/working/src/{name}\n{code}" if code.strip()
                                          else f"!touch /kaggle/working/src/{name}"))
    cells += [nbf.v4.new_code_cell(INSTALL), nbf.v4.new_code_cell(RUN.format(limit=2 if trial else 0, epochs=1 if trial else 30))]
    cells += [nbf.v4.new_code_cell(f'run("{step}")') for step in STEPS] + [nbf.v4.new_code_cell(CLEAN)]
    nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3",
                                                                    "language": "python"}})
    nbf.validate(nb)
    nbf.write(nb, ROOT / "notebooks" / "kaggle_9_yon.ipynb")
    print("yazıldı", "(deneme)" if trial else "(tam)", len(cells), "hücre")


if __name__ == "__main__":
    main()
