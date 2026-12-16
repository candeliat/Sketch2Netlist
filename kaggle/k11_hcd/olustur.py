"""notebooks/kaggle_11_hcd_inceleme.ipynb dosyasını üretir: Digitize-HCD veri setinin sınıfları, etiketleri ve örnekleri.

Neden: eğitime eklemeden önce sınıfların bizimkilerle eşleşip eşleşmediği, etiketsiz nesne (tel, birleşim) ve çizer bilgisi
olup olmadığı bilinmeli. Veri yerele inmez; yalnız özet tablo ve küçük örnek görseller indirilir.
Kullanım: python kaggle/k11_hcd/olustur.py
"""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[2]
INTRO = """# Digitize-HCD incelemesi
Kaynak: N. Ahmed vd., *Digitize-HCD*, Data in Brief 59 (2025) 111315, CC BY 4.0. GPU ve internet gerekmez."""
LISTING = '''import collections, json, os
from pathlib import Path
OUT = Path("/kaggle/working/hcd"); OUT.mkdir(exist_ok=True)
# Klasör başına dosya sayısı ve uzantılar; JSON dosyaları ayrıca toplanır.
counts, jsons = collections.Counter(), []
for folder, _, names in os.walk("/kaggle/input"):
    for name in names:
        counts[folder, Path(name).suffix.lower()] += 1
        if name.lower().endswith(".json"):
            jsons.append(Path(folder) / name)
lines = [f"{n:6d} {ext:6s} {folder}" for (folder, ext), n in sorted(counts.items())]
(OUT / "klasorler.txt").write_text("\\n".join(lines), encoding="utf-8")
print("\\n".join(lines))'''
SCHEMA = '''def outline(value, depth=0):
    """JSON yapısını (anahtarlar, ilk öğe) kısa metne çevirir."""
    if depth > 4:
        return "..."
    if isinstance(value, dict):
        return {k: outline(v, depth + 1) for k, v in list(value.items())[:12]}
    if isinstance(value, list):
        return [f"{len(value)} öğe"] + ([outline(value[0], depth + 1)] if value else [])
    return str(value)[:80]
loaded = {}
for path in jsons[:40]:
    loaded[path] = json.loads(path.read_text(encoding="utf-8-sig"))
    print(path, path.stat().st_size); print(json.dumps(outline(loaded[path]), ensure_ascii=False)[:1500], "\\n")'''
COCO = '''import pandas as pd
rows, coco = [], {}
for path, data in loaded.items():
    if not (isinstance(data, dict) and {"images", "annotations", "categories"} <= data.keys()):
        continue
    coco[path] = data
    names = {c["id"]: c["name"] for c in data["categories"]}
    number = collections.Counter(names.get(a["category_id"], "?") for a in data["annotations"])
    for name in names.values():
        rows.append({"dosya": str(path.relative_to("/kaggle/input")), "goruntu": len(data["images"]), "sinif": name, "etiket": number[name]})
table = pd.DataFrame(rows); table.to_csv(OUT / "siniflar.csv", index=False); print(table.to_string())
for data in coco.values():
    print(data["images"][0], data["annotations"][0]); print([i["file_name"] for i in data["images"][:15]])'''
SAMPLES = '''import cv2, numpy as np
PER_FILE, SIDE = 6, 1100   # örnek sayısı ve görselin en büyük kenarı (indirme küçük kalsın)
files = {p.name: p for p in Path("/kaggle/input").rglob("*") if p.suffix.lower() in (".jpg", ".png", ".jpeg")}
for k, data in enumerate(coco.values()):
    names = {c["id"]: c["name"] for c in data["categories"]}
    step = max(1, len(data["images"]) // PER_FILE)
    for info in data["images"][::step][:PER_FILE]:
        path = files.get(Path(info["file_name"]).name)
        if path is None:
            print("yok:", info["file_name"]); continue
        image = cv2.imread(str(path)); s = SIDE / max(image.shape[:2])
        canvas = cv2.resize(image, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        for a in data["annotations"]:
            if a["image_id"] == info["id"] and a.get("bbox"):
                x, y, w, h = (int(v * s) for v in a["bbox"])
                cv2.rectangle(canvas, (x, y), (x + w, y + h), (0, 0, 255), 1)
                cv2.putText(canvas, names[a["category_id"]][:14], (x, y - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 60, 0), 1)
        cv2.imwrite(str(OUT / f"ornek_{k}_{path.stem}.jpg"), canvas); print(path.name, image.shape)'''


def main():
    """Hücreleri birleştirip not defterini yazar."""
    cells = [nbf.v4.new_markdown_cell(INTRO)] + [nbf.v4.new_code_cell(c) for c in (LISTING, SCHEMA, COCO, SAMPLES)]
    nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
    nbf.validate(nb)
    nbf.write(nb, ROOT / "notebooks" / "kaggle_11_hcd_inceleme.ipynb")


if __name__ == "__main__":
    main()
