"""Aşama 9 — Streamlit arayüzü: yüklenen fotoğrafın bütün adımlarını beş sekmede gösterir.

Başlatma (proje kökünden):  .venv\\Scripts\\python.exe -m streamlit run app.py
Burada yalnız gösterim var; hesaplar src/ altında, akış src/pipeline.py'de.
"""
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from src import detection, falstad, netlist, ocr, orientation, pipeline, preprocessing

ORIENTATION_PATH = detection.PROJECT_ROOT / "models" / "yon.pt"
CACHED_PHOTOS = 3        # Bellekte tutulan son fotoğraf sayısı. Neden 3: 12 MP fotoğrafın analizi ~100 MB tutuyor.
STEP_COLUMNS = 3         # Ön işleme adımları yan yana kaç sütunda gösterilir: 6 adım iki satıra sığıyor.
UPLOAD_TYPES = ["jpg", "jpeg", "png", "heic", "heif"]
# preprocess'in yazdığı ara çıktılar: (dosya adı, açıklama).
STEPS = [("01_gri.png", "1. Gri tonlama"), ("02_perspektif.png", "2. Perspektif düzeltme"),
         ("03_golge_duzeltme.png", "3. Gölge düzeltme: zemin ışığına bölme"), ("04_clahe.png", "4. CLAHE (yalnız karşılaştırma; eşiklemede kapalı)"),
         ("05_esikleme.png", "5. Adaptif Gauss eşikleme"), ("06_temiz.png", "6. Küçük lekeleri silme")]


@st.cache_resource(show_spinner="Modeller yükleniyor (ilk açılışta 1-2 dakika)...")
def load_models():
    """Üç modeli bir kez yükler: (tespit, yön ya da None, OCR). Sıra önemli: Windows'ta paddle, PyTorch'tan önce yüklenirse DLL hatası verir."""
    detector = detection.load_detector()
    direction = orientation.load_model(ORIENTATION_PATH) if ORIENTATION_PATH.exists() else None
    return detector, direction, ocr.load_paddle()


@st.cache_resource(max_entries=CACHED_PHOTOS, show_spinner="Ön işleme adımları hazırlanıyor...")
def preprocessing_steps(data):
    """Aşama 3 zincirinin ara görüntüleri: ([(açıklama, görüntü)], kâğıt bulundu mu). Girdi: dosya baytları.

    Neden geçici klasör: preprocess ara çıktıları dosyaya yazıyor; yüklenen fotoğraf proje klasöründe kalmasın.
    """
    image = detection.read_upload_image(data)
    with tempfile.TemporaryDirectory() as folder:
        preprocessing.preprocess(image, out_dir=folder)
        images = [cv2.imdecode(np.fromfile(str(Path(folder) / name), np.uint8), cv2.IMREAD_COLOR) for name, _ in STEPS]
    return [(title, img) for (_, title), img in zip(STEPS, images)], preprocessing.find_paper_corners(image) is not None


@st.cache_resource(max_entries=CACHED_PHOTOS, show_spinner="Devre çözümleniyor...")
def analyze_photo(data):
    """Bütün akış: (analiz, devre), bkz. pipeline. Önbellek: sekme ve düğme tıklamalarında hesap tekrarlanmasın."""
    detector, direction, reader = load_models()
    analysis = pipeline.analyze(detector, reader, detection.read_upload_image(data))
    return analysis, pipeline.build_circuit(analysis, direction)


def show_image(image_bgr, caption=None):
    """BGR ya da gri görüntüyü sütun genişliğinde gösterir."""
    if image_bgr.ndim == 2:
        st.image(image_bgr, caption=caption, width="stretch")
    else:
        st.image(image_bgr, caption=caption, channels="BGR", width="stretch")


def show_preprocessing(data, analysis):
    """1. sekme: ön işleme adımları yan yana ve tel çıkarmanın gerçekte kullandığı maske."""
    steps, paper_found = preprocessing_steps(data)
    for start in range(0, len(steps), STEP_COLUMNS):
        for column, (title, image) in zip(st.columns(STEP_COLUMNS), steps[start:start + STEP_COLUMNS]):
            with column:
                show_image(image, title)
    st.caption("Kâğıdın dört kenarı bulundu, kuşbakışı görünüme getirildi." if paper_found
               else "Kâğıdın kenarı bulunamadı, perspektif düzeltme atlandı.")
    st.subheader("Tel çıkarmada kullanılan maske")
    st.caption("Tespit ve tel çıkarma perspektifi düzeltilmemiş fotoğrafta çalışır. Eşikleme aynı yöntem, ama gri "
               "yerine en koyu renk kanalından yapılır (kırmızı kalem silinmesin); ardından kalem rengi ve defter çizgisi ayıklanır.")
    show_image(analysis["maske"])


def show_elements(analysis):
    """2. sekme: YOLO kutuları, sınıf sayıları ve tespit listesi."""
    left, right = st.columns([3, 2])
    with left:
        show_image(analysis["kutulu"])
    counts = detection.count_by_class(analysis["tespitler"])
    right.dataframe(pd.DataFrame(counts.items(), columns=["Sınıf", "Adet"]), hide_index=True)
    right.dataframe(pd.DataFrame([{"Sınıf": d["sinif"], "Güven": round(d["guven"], 2)} for d in analysis["tespitler"]]), hide_index=True)


def show_values(analysis):
    """3. sekme: OCR okumaları ve bağlandıkları elemanlar."""
    rows, unmatched = ocr.assign_values(analysis["yazilar"], analysis["tespitler"])
    left, right = st.columns([3, 2])
    with left:
        show_image(pipeline.draw_values(analysis["goruntu"], rows))
    table = [{"No": r["no"], "Sınıf": r["sinif"], "Ad": r["ad"] or "", "Değer": r["deger"] or "",
              "Okunan yazı": " | ".join(t["metin"] for t in r["yazilar"])} for r in rows]
    if table:
        right.dataframe(pd.DataFrame(table), hide_index=True)
    else:
        right.info("Bir elemana bağlanan yazı bulunamadı.")
    if unmatched:
        right.caption("Elemana bağlanmayan yazılar: " + ", ".join(unmatched))


def show_connections(circuit):
    """4. sekme: her düğüm ayrı renkte; yanında elemanların uçlarının hangi düğüme bağlı olduğu."""
    st.caption("Aynı renkteki teller ve uçlar aynı düğümdür. Kırmızı uç boştadır.")
    left, right = st.columns([3, 2])
    with left:
        show_image(circuit["baglanti_gorseli"])
    right.dataframe(pd.DataFrame([{"Ad": e["ad"], "Sınıf": e["sinif"], "Uçlar": ", ".join(f"{pin} → {node}" for pin, node in e["uclar"].items())}
                                  for e in circuit["netlist"]["elemanlar"]]), hide_index=True)


def show_downloads(circuit):
    """Netlist çıktılarının indirme düğmeleri ve Falstad bağlantısı."""
    parts = pd.DataFrame(netlist.count_parts(circuit["netlist"]))
    files = [("SPICE (.cir)", circuit["netlist"]["spice"], "devre.cir"), ("JSON", netlist.to_json(circuit["netlist"]), "devre.json"),
             ("Malzeme listesi (.csv)", parts.to_csv(index=False).encode("utf-8-sig"), "malzeme.csv")]  # utf-8-sig: Excel Türkçe için ister
    columns = st.columns(len(files) + 1)
    for column, (title, content, name) in zip(columns, files):
        column.download_button(title, content, file_name=name, on_click="ignore", width="stretch")
    if circuit["falstad"]:
        columns[-1].link_button("Falstad'da aç", falstad.link(circuit["falstad"]), width="stretch",
                                help="Devre, bağlantının içinde falstad.com'a gönderilir ve fotoğraftaki yerleşimle açılır.")


def show_netlist(circuit):
    """5. sekme: temiz şema, SPICE metni, malzeme listesi, uyarılar ve indirmeler."""
    show_downloads(circuit)
    left, right = st.columns(2)
    if circuit["sema"] is not None:
        left.image(circuit["sema"], caption="Temiz şema", width="stretch")
    right.code(circuit["netlist"]["spice"], language=None)
    right.dataframe(pd.DataFrame(netlist.count_parts(circuit["netlist"]), columns=["sinif", "deger", "adet", "adlar"]), hide_index=True,
                    column_config={"sinif": "Sınıf", "deger": "Değer", "adet": "Adet", "adlar": "Adlar"})
    for warning in circuit["uyarilar"]:
        st.warning(warning)


def main():
    """Sayfa: fotoğraf yükleme ve beş sekme."""
    st.set_page_config(page_title="Sketch2Netlist", layout="wide")
    st.title("El çizimi devre şemasından netlist")
    load_models()  # Neden burada: bekleme, fotoğraf yüklendikten sonra değil sayfa açılırken olsun.
    uploaded = st.file_uploader("Devre fotoğrafı", type=UPLOAD_TYPES)
    if uploaded is None:
        return
    data = uploaded.getvalue()
    try:
        analysis, circuit = analyze_photo(data)
    except OSError:  # PIL'in "görüntü okunamadı" hatası da OSError'dur
        st.error("Görüntü okunamadı. JPEG, PNG ya da HEIC dosyası seçin.")
        return
    tabs = st.tabs(["Ön işleme", "Elemanlar", "Değerler", "Bağlantılar", "Netlist"])
    with tabs[0]:
        show_preprocessing(data, analysis)
    with tabs[1]:
        show_elements(analysis)
    with tabs[2]:
        show_values(analysis)
    with tabs[3]:
        show_connections(circuit)
    with tabs[4]:
        show_netlist(circuit)


main()
