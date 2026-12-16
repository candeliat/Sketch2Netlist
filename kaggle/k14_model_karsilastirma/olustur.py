"""notebooks/kaggle_14_model_karsilastirma.ipynb dosyasını üretir (üç tespit modelinin bağlantı F1 karşılaştırması).

Gömme işi kaggle/k10_netlist/olustur.py ile aynı; oradaki işlevler kullanılır.
Kullanım: python kaggle/k14_model_karsilastirma/olustur.py [--deneme]   (--deneme: 4 görüntü)
"""
import importlib.util
import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[2]
INTRO = """# Tespit modeli seçimi — devre bağlantısı ölçümü
Şu anki model (Kaggle 3), ek veriyle (Kaggle 12) ve ek veri + sentetikle (Kaggle 13) eğitilen modeller aynı zincirde
karşılaştırılır. Yalnız maskeli 55 doğrulama görüntüsü kullanılır; test seçime karışmaz. GPU gerekmez, internet açık olmalı."""
STEPS = ("hazirla", "referans", "tespit", "netlist", "ngspice", "puanla")


def load_base():
    """Kaggle 10 üreticisini modül olarak yükler (kaggle/ klasörü paket değil)."""
    spec = importlib.util.spec_from_file_location("k10", ROOT / "kaggle" / "k10_netlist" / "olustur.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    """Hücreleri birleştirip not defterini yazar."""
    base, trial = load_base(), "--deneme" in sys.argv
    base.SRC_FILES += ("model_compare.py",)
    run = base.RUN.format(limit=4 if trial else 0).replace("src.netlist_eval", "src.model_compare").replace("asama7", "model_secimi")
    cells = [nbf.v4.new_markdown_cell(INTRO), nbf.v4.new_code_cell("!mkdir -p /kaggle/working/src"), *base.code_cells(),
             nbf.v4.new_code_cell(base.INSTALL), nbf.v4.new_code_cell(run)]
    cells += [nbf.v4.new_code_cell(f'run("{step}")') for step in STEPS]
    nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3",
                                                                    "language": "python"}})
    nbf.validate(nb)
    nbf.write(nb, ROOT / "notebooks" / "kaggle_14_model_karsilastirma.ipynb")
    print("yazıldı", "(deneme)" if trial else "(tam)", len(cells), "hücre")


if __name__ == "__main__":
    main()
