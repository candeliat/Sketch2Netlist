"""notebooks/kaggle_6_ocr_egitim.ipynb dosyasını üretir (PaddleOCR tanıma modelini el yazımızla ince ayar).

Kullanım: python kaggle/k6_ocr_egitim/olustur.py [--deneme]
--deneme: çizer başına 2 görüntü ve 1 dönem; kurulum ve eğitim zinciri tam veri indirilmeden sınanır.
src/ dosyaları not defterine aynen gömülür (tek kaynak kalsın diye).
"""
import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[2]
# Resmî PP-OCRv6 orta boy tanıma modelinin eğitim ağırlıkları (PaddleX ayar dosyasındaki adres).
PRETRAINED_URL = ("https://paddle-model-ecology.bj.bcebos.com/paddlex/official_pretrained_model/"
                  "PP-OCRv6_medium_rec_pretrained.pdparams")
FULL_EPOCHS = 20        # Neden 20: ~64 bin örnekle dönem başına ~1000 adım; ince ayar için yeterli, T4'te birkaç saat.
LEARNING_RATE = 0.0002  # Sıfırdan eğitimdeki 0.0005'ten düşük. Neden: önceden öğrenileni bozmadan uyarlamak.
BATCH_SIZE = 64         # Resmî ayardaki değer; T4 belleğine sığıyor.

INTRO = """# Aşama 5b — PaddleOCR tanıma modelini kendi el yazısı verimizle ince ayar
GPU (T4) ve internet açık olmalı. Girdi: `kaggle-1-veri-hazirlama` (etiketler, bölme).
Yalnız eğitim ve doğrulama çizerleri kullanılır; en iyi dönem doğrulama çizerlerinde seçilir. Test çizerlerine dokunulmaz."""
INSTALL = """!pip install -q virtualenv 2>&1 | tail -1
!virtualenv -q /tmp/paddle_env
!/tmp/paddle_env/bin/pip install -q paddleocr==3.8.0 paddlex==3.8.0 pandas 2>&1 | tail -2
!/tmp/paddle_env/bin/pip install -q paddlepaddle-gpu==3.3.1 -i https://www.paddlepaddle.org.cn/packages/stable/cu126/ 2>&1 | tail -2
!git clone -q --depth 1 https://github.com/PaddlePaddle/PaddleOCR.git /tmp/PaddleOCR && git -C /tmp/PaddleOCR log -1 --format='PaddleOCR %H %cd'
!/tmp/paddle_env/bin/pip install -q -r /tmp/PaddleOCR/requirements.txt 2>&1 | tail -2
!mkdir -p /tmp/pretrain && wget -q -O /tmp/pretrain/base.pdparams {url} && ls -la /tmp/pretrain"""
RUN = """import os, subprocess
ENV = dict(os.environ, OCR_TRAIN_IMAGE_LIMIT="{limit}", PYTHONUNBUFFERED="1")
def run(args, cwd="/kaggle/working"):
    \"\"\"Komutu Paddle ortamında ayrı süreçte çalıştırır, çıktısını gösterir, hata verirse durur.\"\"\"
    process = subprocess.Popen(["/tmp/paddle_env/bin/python", "-u", *args], cwd=cwd, env=ENV,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in process.stdout:
        print(line, end="")
    if process.wait():
        raise RuntimeError(f"{{args[:2]}} hata verdi")
CONFIG = "configs/rec/PP-OCRv6/PP-OCRv6_medium_rec.yml"
DATA = "/tmp/rec_data"
COMMON = ["-o", "Global.use_gpu=True", "Global.distributed=False", f"Global.character_dict_path=/tmp/PaddleOCR/ppocr/utils/dict/ppocrv6_dict.txt",
          f"Eval.dataset.data_dir={{DATA}}", f"Eval.dataset.label_file_list=['{{DATA}}/val_list.txt']", "Eval.loader.num_workers=2"]"""
# Temel ölçüm: ince ayardan önce resmî ağırlıkların doğrulama doğruluğu (aynı ölçüt, karşılaştırma için).
BASE_EVAL = """run(["tools/eval.py", "-c", CONFIG, *COMMON, "Global.pretrained_model=/tmp/pretrain/base"], cwd="/tmp/PaddleOCR")"""
TRAIN = """n_train = sum(1 for _ in open(f"{{DATA}}/train_list.txt"))
steps_per_epoch = max(1, n_train // {bs})
print("eğitim örneği", n_train, "dönem başına adım", steps_per_epoch)
run(["tools/train.py", "-c", CONFIG, *COMMON, "Global.pretrained_model=/tmp/pretrain/base", "Global.epoch_num={epochs}",
     "Global.save_model_dir=/tmp/rec_out", f"Global.eval_batch_step=[0,{{steps_per_epoch}}]", "Global.save_epoch_step={epochs}",
     "Global.print_batch_step=100", "Optimizer.lr.learning_rate={lr}", "Optimizer.lr.warmup_epoch=1",
     f"Train.dataset.data_dir={{DATA}}", f"Train.dataset.label_file_list=['{{DATA}}/train_list.txt']", "Train.dataset.ratio_list=[1.0]",
     "Train.loader.num_workers=4", "Train.sampler.first_bs={bs}"], cwd="/tmp/PaddleOCR")"""
EXPORT = """run(["tools/export_model.py", "-c", CONFIG, *COMMON, "Global.pretrained_model=/tmp/rec_out/best_accuracy",
     "Global.save_inference_dir=/kaggle/working/ocr_egitim/model"], cwd="/tmp/PaddleOCR")
!cp /tmp/rec_out/train.log /kaggle/working/ocr_egitim/ 2>/dev/null; ls -la /kaggle/working/ocr_egitim /kaggle/working/ocr_egitim/model"""


def main():
    """Hücreleri birleştirip not defterini yazar."""
    trial = "--deneme" in sys.argv
    epochs, limit = (1, 2) if trial else (FULL_EPOCHS, 0)
    cells = [nbf.v4.new_markdown_cell(INTRO + ("\n\n**DENEME SÜRÜMÜ** (az veri, 1 dönem)." if trial else "")),
             nbf.v4.new_code_cell("!mkdir -p /kaggle/working/src /kaggle/working/ocr_egitim")]
    for name in ("__init__.py", "ocr.py", "zenodo_zip.py", "ocr_eval.py", "ocr_train.py"):
        code = (ROOT / "src" / name).read_text(encoding="utf-8-sig")
        cells.append(nbf.v4.new_code_cell(f"%%writefile /kaggle/working/src/{name}\n{code}"))
    sources = [INSTALL.format(url=PRETRAINED_URL), RUN.format(limit=limit),
               'run(["-m", "src.ocr_eval", "dene_paddle"])', 'run(["-m", "src.ocr_train", "veri"])', BASE_EVAL,
               TRAIN.format(bs=BATCH_SIZE, epochs=epochs, lr=LEARNING_RATE), EXPORT, 'run(["-m", "src.ocr_train", "karsilastir"])']
    cells += [nbf.v4.new_code_cell(s) for s in sources]
    nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3",
                                                                    "language": "python"}})
    nbf.validate(nb)
    nbf.write(nb, ROOT / "notebooks" / "kaggle_6_ocr_egitim.ipynb")
    print("yazıldı", "(deneme)" if trial else "(tam)")


if __name__ == "__main__":
    main()
