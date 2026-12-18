"""notebooks/kaggle_16_akim_karsilastirma.ipynb dosyasını üretir: şu anki model (Kaggle 3) ile akım kaynağı sınıflarıyla
eğitilen model (Kaggle 15) devre bağlantısı F1'iyle karşılaştırılır.

Kaggle 14'ün düzeni aynen kullanılır (src/model_compare.py); yalnız MODELS ortam değişkeniyle modeller değişir.
Kaggle 14'ün sonuçları silinmesin diye ayrı not defteridir.
Kullanım: python kaggle/k16_akim_karsilastirma/olustur.py [--deneme]   (--deneme: 4 görüntü)
"""
import importlib.util
import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[2]
INTRO = """# Akım kaynağı modeli — devre bağlantısı ölçümü
Şu anki model (Kaggle 3) ile current.dc / current.ac sınıflarıyla eğitilen model (Kaggle 15) aynı zincirde karşılaştırılır.
Yalnız maskeli 55 doğrulama görüntüsü kullanılır; test seçime karışmaz. GPU gerekmez, internet açık olmalı."""
MODELS = "k3=kaggle-3-egitim-1280,k15=kaggle-15-akim"
STEPS = ("hazirla", "referans", "tespit", "netlist", "ngspice", "puanla")


def load_base():
    """Kaggle 10 üreticisini modül olarak yükler (kaggle/ klasörü paket değil)."""
    spec = importlib.util.spec_from_file_location("k10", ROOT / "kaggle" / "k10_netlist" / "olustur.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_cell(base, trial):
    """Adımları çalıştıran hücre: Kaggle 10'unkiyle aynı, ama model_compare'i iki modelle çağırır."""
    run = base.RUN.format(limit=4 if trial else 0).replace("src.netlist_eval", "src.model_compare")
    return run.replace("asama7", "model_secimi").replace('PYTHONUNBUFFERED="1"', f'PYTHONUNBUFFERED="1", MODELS="{MODELS}"')


def main():
    """Hücreleri birleştirip not defterini yazar."""
    base, trial = load_base(), "--deneme" in sys.argv
    base.SRC_FILES += ("model_compare.py",)
    cells = [nbf.v4.new_markdown_cell(INTRO), nbf.v4.new_code_cell("!mkdir -p /kaggle/working/src"), *base.code_cells(),
             nbf.v4.new_code_cell(base.INSTALL), nbf.v4.new_code_cell(run_cell(base, trial))]
    cells += [nbf.v4.new_code_cell(f'run("{step}")') for step in STEPS]
    nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3",
                                                                    "language": "python"}})
    nbf.validate(nb)
    nbf.write(nb, ROOT / "notebooks" / "kaggle_16_akim_karsilastirma.ipynb")
    print("yazıldı", "(deneme)" if trial else "(tam)", len(cells), "hücre")


if __name__ == "__main__":
    main()
