"""Tespit modellerinin devre bağlantısına etkisi (Kaggle'da: python -m src.model_compare <adım>).

Neden mAP yetmiyor: ek veriyle eğitilen modeller doğrulama mAP'inde önde, ama projenin çıktısı devredir. Burada aynı zincirin
(tel, yön, netlist, ngspice) yalnız tespit modeli değiştirilir ve bağlantı F1'i karşılaştırılır.
Yalnız doğrulama görüntüleri kullanılır: model bu ölçümle seçilecek, test seçime karışmamalı.
Sınır: OCR yazıları her modelde aynıdır (Kaggle 7, şu anki modelin yazı kutuları); ölçülen fark eleman kutularından gelir.
"""
import json
import os
import sys

import pandas as pd

from src import detection, netlist_eval, ocr_eval, orientation, roles, wires, wires_eval

# Karşılaştırılan modeller: {kısa ad: ağırlığı üreten Kaggle not defteri}. Varsayılan Kaggle 14'ün üçlüsüdür;
# MODELS ortam değişkeni ("ad=not_defteri,ad=not_defteri") başka bir karşılaştırma için bunu değiştirir (Kaggle 16).
DEFAULT_MODELS = "k3=kaggle-3-egitim-1280,k12=kaggle-12-ek-veri,k13=kaggle-13-sentetik"
MODELS = dict(pair.split("=") for pair in os.environ.get("MODELS", DEFAULT_MODELS).split(","))
WIRE_INPUT = "cizgi_temiz"  # Uygulamadaki tel girdisi.
DETECTIONS = "model_kutular.json"


def prepare():
    """Yalnız doğrulama görüntülerini indirir (goruntuler.csv)."""
    wires_eval.SPLITS = ("val",)
    wires_eval.prepare()


def find_weights(kernel):
    """Adı verilen not defterinin eğitilmiş modelini bulur. Birden çok ya da hiç yoksa durur: yanlış model ölçülmesin."""
    found = [p for p in netlist_eval.INPUT.rglob("best.pt") if "egitim_ciktilari" in str(p) and kernel in str(p)]
    if len(found) != 1:
        raise RuntimeError(f"{kernel}: 1 model beklenirken {len(found)} bulundu")
    return found[0]


def detect():
    """Her modelle, uygulamadaki tespit işleviyle kutular. Çıktı: model_kutular.json {model: {görüntü: tespitler}}."""
    ocr_eval.DATA, out = wires_eval.DATA, {}
    images = pd.read_csv(netlist_eval.OUT / "goruntuler.csv")
    for name, kernel in MODELS.items():
        weights = find_weights(kernel)
        model = detection.load_model(weights)
        out[name] = {r.yolo_name: detection.detect(model, ocr_eval.load_image(r))[0] for r in images.itertuples()}
        print(name, weights, "tespit:", sum(map(len, out[name].values())), flush=True)
    (netlist_eval.OUT / DETECTIONS).write_text(json.dumps(out), encoding="utf-8")


def build_image(image, dets, model, texts):
    """Tek görüntü × model için netlist (uygulamadaki ayarlarla). Çıktı: (kayıt, spice); hata olursa ({"hata"}, None)."""
    try:
        ink = wires.wire_input(image, WIRE_INPUT, dets)
        nets = wires.extract_nets(image, dets, prepared=ink, follow=True)
        angles = roles.element_angles(model, image, dets, nets, ink < 128)
        return netlist_eval.run_one(image, dets, ink, angles, nets, texts)
    except Exception as error:  # noqa: BLE001 — tek görüntünün hatası bütün ölçümü durdurmasın; kaydedilir
        return {"hata": repr(error)[:300]}, None


def build_all():
    """Bütün görüntü × model çiftleri için netlist. Çıktı: netlist.json ve cir/<görüntü>_<model>.cir."""
    out = netlist_eval.OUT
    images = pd.read_csv(out / "goruntuler.csv")
    detected = json.loads((out / DETECTIONS).read_text(encoding="utf-8"))
    model = orientation.load_model(next(netlist_eval.INPUT.rglob("yon/egitim/weights/best.pt")))
    texts = netlist_eval.texts_by_image(netlist_eval.k7_folder(), "yolo", set(images.yolo_name))
    ocr_eval.DATA, records = wires_eval.DATA, {}
    netlist_eval.CIR.mkdir(parents=True, exist_ok=True)
    for row in images.itertuples():
        image = ocr_eval.load_image(row)
        for name in MODELS:
            record, spice = build_image(image, detected[name][row.yolo_name], model, texts.get(row.yolo_name, []))
            records[f"{row.yolo_name}|{name}"] = record
            if spice:
                (netlist_eval.CIR / f"{row.yolo_name}_{name}.cir").write_text(spice, encoding="utf-8")
        print(row.yolo_name, "tamam", flush=True)
    (out / "netlist.json").write_text(json.dumps(records), encoding="utf-8")


def score():
    """Puanlama: bağlantı F1'i, tam devre ve ngspice oranları (netlist_ozet.csv, netlist_puanlar.csv)."""
    print(netlist_eval.score().to_string())


STEPS = {"hazirla": prepare, "referans": wires_eval.build_references, "tespit": detect, "netlist": build_all,
         "ngspice": netlist_eval.run_ngspice, "puanla": score}

if __name__ == "__main__":
    netlist_eval.OUT.mkdir(parents=True, exist_ok=True)
    STEPS[sys.argv[1]]()
