"""notebooks/kaggle_7_ocr_aday.ipynb dosyasını üretir (Aşama 5c: resmî ve ince ayarlı modelin aday okumaları).

src/ dosyaları not defterine aynen gömülür (tek kaynak kalsın diye). Kural ve seçimler yerelde, doğrulama çizerlerinde yapılır."""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[2]
INTRO = """# Aşama 5c — Aday okumalar (resmî ve ince ayarlı PaddleOCR)
GPU (T4) ve internet açık olmalı. Girdiler: `kaggle-1-veri-hazirlama`, `kaggle-3-egitim-1280` (YOLO), `kaggle-6-ocr-egitim` (ince ayarlı OCR).
Doğrulama ve test çizerlerinin bütün yazıları okunur; her okumanın adım başına en olası 5 karakteri saklanır.
Aday seçimi ve bağlama yöntemi yerelde DOĞRULAMA çizerlerinde seçilir; test bir kez ölçülür."""
# Neden iki ortam: paddlepaddle-gpu, PyTorch'un NCCL kitaplığını eski sürümle değiştirip PyTorch'u bozuyor (ilk denemede görüldü).
INSTALL = """!pip install -q ultralytics==8.4.226 virtualenv 2>&1 | tail -2
!virtualenv -q /tmp/paddle_env
!/tmp/paddle_env/bin/pip install -q paddleocr==3.8.0 paddlex==3.8.0 pandas 2>&1 | tail -2
!/tmp/paddle_env/bin/pip install -q paddlepaddle-gpu==3.3.1 -i https://www.paddlepaddle.org.cn/packages/stable/cu126/ 2>&1 | tail -2"""
RUN = """import os, subprocess, sys
PADDLE_STEPS = ("dene_paddle", "adaylar")
def run(step):
    \"\"\"Bir adımı kendi ortamında ayrı süreçte çalıştırır, çıktısını gösterir, hata verirse durur.\"\"\"
    python = "/tmp/paddle_env/bin/python" if step in PADDLE_STEPS else sys.executable
    env = dict(os.environ, OCR_VAL="1", OCR_TRAIN_N="0", OCR_OUT="/kaggle/working/asama5c")
    process = subprocess.Popen([python, "-u", "-m", "src.ocr_eval", step], cwd="/kaggle/working", env=env,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in process.stdout:
        print(line, end="")
    if process.wait():
        raise RuntimeError(f"{step} adımı hata verdi")
"""
# Kurulum denemeleri en başta: ortam bozuksa veri indirilmeden anlaşılsın.
STEPS = ("dene_paddle", "hazirla", "yolo", "adaylar")


def main():
    """Hücreleri birleştirip not defterini yazar."""
    cells = [nbf.v4.new_markdown_cell(INTRO), nbf.v4.new_code_cell("!mkdir -p /kaggle/working/src")]
    for name in ("__init__.py", "ocr.py", "ctc.py", "zenodo_zip.py", "ocr_eval.py"):
        code = (ROOT / "src" / name).read_text(encoding="utf-8-sig")
        cells.append(nbf.v4.new_code_cell(f"%%writefile /kaggle/working/src/{name}\n{code}"))
    cells += [nbf.v4.new_code_cell(c) for c in (INSTALL, RUN)]
    cells += [nbf.v4.new_code_cell(f'run("{step}")') for step in STEPS]
    nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3",
                                                                    "language": "python"}})
    nbf.validate(nb)
    nbf.write(nb, ROOT / "notebooks" / "kaggle_7_ocr_aday.ipynb")


if __name__ == "__main__":
    main()
