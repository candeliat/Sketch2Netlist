"""notebooks/kaggle_4_esikleme.ipynb dosyasını üretir. src/ dosyaları not defterine aynen gömülür.

Neden: Kaggle'a tek dosya gidiyor; kodu elle kopyalamak iki farklı sürüm doğururdu. src/ değişince yeniden çalıştırın.
"""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[2]

INTRO = """# Aşama 3 — Eşikleme yöntemlerinin karşılaştırılması
CPU yeterli, internet açık olmalı. Girdi: `kaggle-1-veri-hazirlama` çıktısı (`bolme_manifest.csv`).
Parametreler eğitim çizerlerinin maskelerinde seçilir, sonuç doğrulama ve test çizerlerinde raporlanır."""

DOWNLOAD = '''"""Yalnız maskesi olan görüntüleri ve maskelerini Zenodo zip'inden indirir (~500 MB; 5 GB'ın tamamı gerekmez)."""
import http.client, io, json, os, struct, sys, time, urllib.error, urllib.request, zipfile, zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pandas as pd

ZIP_URL = "https://zenodo.org/api/records/17469897/files/cghd-zenodo-16.zip/content"
ZIP_SIZE = 4876870577
DATA = Path("/tmp/maskeli")
OUT = Path("/kaggle/working/asama3")
MAX_TRIES = 8            # Neden: Zenodo yoğunken 429/5xx dönebiliyor.
DOWNLOAD_THREADS = 3     # Neden az: Zenodo'nun istek sınırını zorlamamak için.
LOCAL_HEADER = 30        # Zip yerel başlığının sabit kısmı (bayt).
HEADER_MARGIN = 1024     # Başlıktaki ad ve ek alanlar için pay.
OUT.mkdir(parents=True, exist_ok=True)

def get_range(start, end):
    """[start, end] bayt aralığını indirir; geçici hatada bekleyip yeniden dener."""
    for attempt in range(MAX_TRIES):
        try:
            req = urllib.request.Request(ZIP_URL, headers={"Range": f"bytes={start}-{end}", "User-Agent": "python"})
            with urllib.request.urlopen(req, timeout=120) as res:
                if res.status != 206:
                    raise RuntimeError(f"Sunucu aralık isteğini desteklemedi: {res.status}")
                data = res.read()
            if len(data) == end - start + 1:
                return data
        except (urllib.error.URLError, http.client.HTTPException, TimeoutError, ConnectionError) as e:  # HTTPException: yarıda kesilen indirme
            print("yeniden denenecek:", e)
        time.sleep(min(60, 2 ** attempt))
    raise RuntimeError(f"İndirilemedi: {start}-{end}")

class RemoteZip(io.RawIOBase):
    """zipfile dosya listesini okuyabilsin diye seek/read çağrılarını aralık isteğine çevirir."""
    pos = 0
    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos
    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: ZIP_SIZE + off}[whence]
        return self.pos
    def readinto(self, b):
        n = min(len(b), ZIP_SIZE - self.pos)
        if n <= 0: return 0
        b[:n] = get_range(self.pos, self.pos + n - 1)
        self.pos += n
        return n

def fetch(info):
    """Tek dosyayı tek istekle indirir, açar ve CRC ile doğrular."""
    path = DATA / info.filename
    if path.exists(): return
    end = min(info.header_offset + LOCAL_HEADER + HEADER_MARGIN + info.compress_size, ZIP_SIZE) - 1
    raw = get_range(info.header_offset, end)
    name_len, extra_len = struct.unpack("<HH", raw[26:30])
    begin = LOCAL_HEADER + name_len + extra_len
    data = raw[begin:begin + info.compress_size]
    if info.compress_type == zipfile.ZIP_DEFLATED:
        data = zlib.decompress(data, -15)
    if zlib.crc32(data) != info.CRC:
        raise RuntimeError(f"CRC uyuşmuyor: {info.filename}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)

found = sorted(Path("/kaggle/input").rglob("bolme_manifest.csv"))
if found:
    manifest = pd.read_csv(found[0])
else:  # Manifest yalnız meta.zip içinde de olabilir.
    meta = sorted(Path("/kaggle/input").rglob("meta.zip"))[0]
    manifest = pd.read_csv(io.BytesIO(zipfile.ZipFile(meta).read("bolme_manifest.csv")))
pairs = manifest[manifest.segmentation.notna()].copy()
print("maskeli görüntü:", pairs.split.value_counts().to_dict())
print("çizerler:", {s: sorted(g.drafter.unique().tolist()) for s, g in pairs.groupby("split")})
infos = {i.filename: i for i in zipfile.ZipFile(io.BufferedReader(RemoteZip(), 1 << 20)).infolist()}
wanted = [infos[n] for n in [*pairs.image, *pairs.segmentation]]
t0 = time.time()
with ThreadPoolExecutor(DOWNLOAD_THREADS) as pool:
    list(pool.map(fetch, wanted))
print(f"{len(wanted)} dosya, {sum(i.file_size for i in wanted)/1e6:.0f} MB, {(time.time()-t0)/60:.1f} dk")
pairs["image_path"] = [str(DATA / n) for n in pairs.image]
pairs["mask_path"] = [str(DATA / n) for n in pairs.segmentation]
rows = pairs[["drafter", "sample", "split", "image_path", "mask_path"]].to_dict("records")'''

TUNE = '''"""Parametre seçimi: YALNIZ eğitim çizerleri."""
sys.path.insert(0, "/kaggle/working")
from src import preprocessing as pp, threshold_eval as te
WORKERS = os.cpu_count()
t0 = time.time()
CONFIGS = te.refined_configs()  # İlk turdaki tam arama için: te.method_configs() (~90 dk)
raw, cleaned, trials = te.tune([r for r in rows if r["split"] == "train"], WORKERS, CONFIGS)
trials.round(4).to_csv(OUT / "parametre_denemeleri.csv", index=False, encoding="utf-8-sig")
print(f"{(time.time()-t0)/60:.1f} dk, {WORKERS} çekirdek")
for m in pp.METHODS:
    print(m, "|", raw[m][1:3], "| temizlik:", cleaned[m][3])
print("uyarılar:", te.edge_warnings(raw, CONFIGS))'''

REPORT = '''"""Seçilen ayarları bütün bölmelerde ölç. Kazanan yöntem eğitim F1'ine göre belirlenir, teste göre değil."""
configs = [raw[m] for m in pp.METHODS] + [cleaned[m] for m in pp.METHODS]
frame = te.evaluate(rows, configs, WORKERS)
skipped = frame[frame.ayar < 0]
print("hizalanamayan:", len(skipped), skipped["sample"].tolist())
print("yön:", frame[frame.ayar <= 0].yon.value_counts().to_dict())
table = te.summarize(frame, configs)
table.to_csv(OUT / "esikleme_karsilastirma.csv", index=False, encoding="utf-8-sig")
frame[frame.ayar >= 0].assign(yontem=lambda d: [configs[i][0] for i in d.ayar],
    temizlik=lambda d: ["yok" if configs[i][3] is None else "var" for i in d.ayar]).round(4).to_csv(
    OUT / "goruntu_basina.csv", index=False, encoding="utf-8-sig")
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
print(table.drop(columns="ayarlar").to_string())
train = table[table.split == "train"]
winner = train.loc[train.f1.idxmax()]
w = next(i for i, c in enumerate(configs) if c[0] == winner.yontem and ("yok" if c[3] is None else "var") == winner.temizlik)
print("KAZANAN (eğitim F1):", configs[w])
ink = frame[(frame.ayar == 0) & (frame.split == "test")].murekkep_orani
print(f"Bomboş beyaz sayfanın test piksel doğruluğu: {1 - ink.mean():.4f}")
json.dump({"yontem": configs[w][0], "clahe": configs[w][1], "parametre": configs[w][2], "temizlik": configs[w][3]},
          open(OUT / "kazanan.json", "w"), indent=2)'''

FIGURES = '''"""Testte kazanan yöntemin en iyi, ortanca ve en kötü örnekleri (elle seçilmez)."""
test = frame[(frame.split == "test") & (frame.ayar == w)].sort_values("f1", ascending=False).reset_index(drop=True)
lookup = {(r["drafter"], r["sample"]): r for r in rows}
n = len(test)
picks = {"en_iyi_1": 0, "en_iyi_2": 1, "ortanca_1": n // 2 - 1, "ortanca_2": n // 2, "en_kotu_2": n - 2, "en_kotu_1": n - 1}
for name, i in picks.items():
    r = test.loc[i]
    te.comparison_figure(lookup[(r.drafter, r["sample"])], [cleaned[m] for m in pp.METHODS], OUT / f"ornek_{name}.png")
    print(name, "drafter", r.drafter, r["sample"], "F1", round(r.f1, 3))
print("BİTTİ")'''


def main():
    """Hücreleri birleştirip not defterini yazar."""
    cells = [nbf.v4.new_markdown_cell(INTRO), nbf.v4.new_code_cell("!mkdir -p /kaggle/working/src")]
    for name in ("__init__.py", "preprocessing.py", "threshold_eval.py"):
        code = (ROOT / "src" / name).read_text(encoding="utf-8-sig")
        cells.append(nbf.v4.new_code_cell(f"%%writefile /kaggle/working/src/{name}\n{code}"))
    cells += [nbf.v4.new_code_cell(c) for c in (DOWNLOAD, TUNE, REPORT, FIGURES)]
    nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3",
                                                                    "language": "python"}})
    nbf.validate(nb)
    nbf.write(nb, ROOT / "notebooks" / "kaggle_4_esikleme.ipynb")


if __name__ == "__main__":
    main()
