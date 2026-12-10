"""notebooks/kaggle_5_ocr.ipynb dosyasını üretir; src/ dosyaları not defterine aynen gömülür (tek kaynak kalsın diye)."""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[2]
INTRO = """# Aşama 5 — OCR okumaları
GPU (T4) ve internet açık olmalı. Girdiler: `kaggle-1-veri-hazirlama` (etiketler, bölme) ve `kaggle-3-egitim-1280` (model).
Bu not defteri yalnız ham okumaları üretir; kurallar ve son metrikler yerelde hesaplanır."""
# Neden iki ortam: paddlepaddle-gpu, PyTorch'un NCCL kitaplığını eski sürümle değiştirip PyTorch'u bozuyor (ilk denemede görüldü).
INSTALL = """!pip install -q ultralytics==8.4.226 easyocr==1.7.2 virtualenv 2>&1 | tail -2
!virtualenv -q /tmp/paddle_env
!/tmp/paddle_env/bin/pip install -q paddleocr==3.8.0 paddlex==3.8.0 pandas 2>&1 | tail -2
!/tmp/paddle_env/bin/pip install -q paddlepaddle-gpu==3.3.1 -i https://www.paddlepaddle.org.cn/packages/stable/cu126/ 2>&1 | tail -2"""
RUN = """import subprocess, sys
PADDLE_STEPS = ("ayar", "paddle", "dene_paddle")
def run(step):
    \"\"\"Bir adımı kendi ortamında ayrı süreçte çalıştırır, çıktısını gösterir, hata verirse durur.\"\"\"
    python = "/tmp/paddle_env/bin/python" if step in PADDLE_STEPS else sys.executable
    process = subprocess.Popen([python, "-u", "-m", "src.ocr_eval", step], cwd="/kaggle/working",
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in process.stdout:
        print(line, end="")
    if process.wait():
        raise RuntimeError(f"{step} adımı hata verdi")
"""
# Kurulum denemeleri en başta: ortam bozuksa veri indirilmeden anlaşılsın.
STEPS = ("dene_torch", "dene_paddle", "hazirla", "yolo", "ayar", "paddle", "easyocr")


def main():
    """Hücreleri birleştirip not defterini yazar."""
    cells = [nbf.v4.new_markdown_cell(INTRO), nbf.v4.new_code_cell("!mkdir -p /kaggle/working/src")]
    for name in ("__init__.py", "ocr.py", "zenodo_zip.py", "ocr_eval.py"):
        code = (ROOT / "src" / name).read_text(encoding="utf-8-sig")
        cells.append(nbf.v4.new_code_cell(f"%%writefile /kaggle/working/src/{name}\n{code}"))
    cells += [nbf.v4.new_code_cell(c) for c in (INSTALL, RUN)]
    cells += [nbf.v4.new_code_cell(f'run("{step}")') for step in STEPS]
    nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3",
                                                                    "language": "python"}})
    nbf.validate(nb)
    nbf.write(nb, ROOT / "notebooks" / "kaggle_5_ocr.ipynb")


if __name__ == "__main__":
    main()
