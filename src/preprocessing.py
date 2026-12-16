"""Aşama 3 — Klasik ön işleme (katman 1: bizim yazdığımız görüntü işleme).

Telefon fotoğrafını "mürekkep maskesi"ne çevirir. Bu dosyadaki tüm ikili görüntülerde mürekkep = 255, zemin = 0'dır
(OpenCV morfolojisi ve bağlantılı bileşen analizi beyazı nesne sayar). Kaydederken ters çevrilir: siyah çizgi, beyaz zemin.

Uzunluklar "uzun kenarın oranı" olarak verilir. Neden: fotoğraflar 488-5760 piksel arasında değişiyor; sabit piksel
değerleri farklı boyutlarda farklı davranır.
"""
import logging
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger(__name__)

# İşleme boyutu (uzun kenar). Neden: veri setinde uzun kenarın medyanı 2016 piksel; büyükler küçültülür, küçükler büyütülmez.
WORK_MAX_SIDE = 2000

# --- Perspektif düzeltme ---
# Kağıt kenarı bu boyutta aranır. Neden: küçük görüntüde kalem çizgileri silikleşir, kağıt kenarı baskın kalır.
PAPER_SEARCH_SIDE = 800
# Canny eşikleri. Neden: 1:3 oranı Canny'nin önerdiği aralıkta; alt değer açık renkli masada kağıt kenarını kaçırmamak için düşük.
CANNY_LOW, CANNY_HIGH = 40, 120
# Kontur sadeleştirme toleransı (çevrenin oranı). Neden: %2, hafif kıvrık kenarları düz sayar ama köşeleri korur.
APPROX_EPS_RATIO = 0.02
# Kağıt kadrajın en az bu kadarını kaplamalı. Neden: daha küçük dörtgenler büyük olasılıkla bir devre elemanıdır.
MIN_PAPER_AREA_RATIO = 0.20
# Dörtgenin hemen içi ile dışı arasındaki en küçük renk farkı (Lab uzaklığı). Neden: devrenin kendisi de büyük bir dörtgen
# çizebilir; onun içi ve dışı aynı kağıttır, gerçek kağıt kenarında ise renk değişir.
MIN_PAPER_COLOR_DIFF = 12.0
# İç/dış renk şeridinin kenara en yakın ve en uzak sınırı (PAPER_SEARCH_SIDE ölçeğinde piksel). Neden 10'dan başlıyor:
# kalınlaştırılmış kenar ve kalem çizgisi ~8 piksel yer kaplıyor; daha yakın şerit kağıdı değil çizgiyi ölçer.
PAPER_RING_NEAR_PX, PAPER_RING_FAR_PX = 10, 22
# Düzeltilen kağıdın her kenarından kırpılan oran. Neden: bulunan kenar birkaç piksel dışarıda kalıyor ve maskede
# kağıdı çevreleyen sahte bir çerçeve bırakıyor; bu çerçeve Aşama 6'da kablo sanılırdı.
PAPER_TRIM_RATIO = 0.01

# --- Gölge düzeltme, kontrast ---
# Zemin tahmini çekirdeği (uzun kenarın oranı). Neden: en kalın çizgiden büyük olmalı ki kapama mürekkebi silsin;
# 0.01 değeri (2000 pikselde 21) 252 eğitim maskesinde en yüksek F1'i verdi.
BACKGROUND_KERNEL_RATIO = 0.01
# CLAHE ayarları. Neden: OpenCV belgelerindeki yaygın başlangıç değerleri; düşük sınır gürültüyü fazla büyütmez.
CLAHE_CLIP, CLAHE_TILES = 2.0, 8

# --- Eşikleme ---
# Neden bu değerler: 252 eğitim maskesinde en yüksek ortalama F1 (outputs/kaggle4_esikleme). Sabit eşik, kendi en iyi sonucunu
# CLAHE açıkken verdi. Adaptif değerler gölge düzeltmeli yöntem içindir; tek başına adaptifte en iyisi 0.05 ve 20 çıktı.
FIXED_THRESHOLD = 100
ADAPTIVE_BLOCK_RATIO = 0.4
ADAPTIVE_C = 40
METHODS = ("sabit", "otsu", "adaptif", "golge_adaptif")
DEFAULT_METHOD = "golge_adaptif"

# --- Temizlik (WORK_MAX_SIDE ölçeğinde piksel; küçük görüntüde orantılı küçülür) ---
# Açma varsayılan olarak kapalı. Neden: ince kalem çizgileri 2-4 piksel, 3x3 açma onları silebilir; maskelerde de F1'i artırmadı.
OPEN_PX = 0
# Bundan küçük lekeler silinir (piksel alanı). Neden 100: eğitim maskelerinde en yüksek F1.
MIN_COMPONENT_AREA = 100
# Kapama çekirdeği: kalem kopukluklarını birleştirir. Neden 0: F1'i artırmadı (3 pikselde 0.737 → 0.735). F1 kopuklukları
# neredeyse hiç cezalandırmaz; kablo takibinde gerekirse Aşama 6'da ayrıca açılacak.
CLOSE_PX = 0

# --- Defter çizgisi silme (Aşama 6) ---
# Bu uzunluktan (kısa kenarın oranı) uzun düz çizgiler aday sayılır. Neden 0.35: defter çizgileri sayfa boyu uzanır; doğrulamadaki
# elle bakılan görüntülerde kısa tel parçaları bu sınırın altında kaldı.
RULING_MIN_LENGTH_RATIO = 0.35
# Hough'ta bir çizgi üstündeki boşluk sınırı (uzun kenarın oranı). Neden: defter çizgisi kalem telleriyle kesişip yer yer
# kopuyor; %1'lik boşluklar tek çizgi sayılır.
RULING_MAX_GAP_RATIO = 0.01
# Hough açı adımı (derece). Neden 0.25: fotoğraftaki hafif eğik çizgiler de tek parça bulunsun.
RULING_ANGLE_STEP_DEG = 0.25
# Bir çizgi, yarı kalınlığı kalem yarı kalınlığının bu oranından azsa defter çizgisidir. Neden 0.7: doğrulama maskelerinde
# defter çizgisi kalemin ~yarısı kalınlıkta (d23: 2.3 / 4.2, d26: 1.0 / 3.3 piksel); 0.7 iki grubun arasında kalıyor.
RULING_THIN_RATIO = 0.7
# Yerel yarı kalınlık için komşuluk (piksel). Neden 5: uzaklık dönüşümünün en büyüğü çizginin ortasında; 5x5 pencere
# kenardaki piksellere de ortadaki değeri verir.
RULING_WIDTH_WINDOW_PX = 5

# --- Kalem rengine göre ayıklama (Aşama 7b) ---
# Kağıt renginin tahmin edildiği pencere (uzun kenarın oranı). Neden: çizgilerden geniş, gölge geçişlerinden dar olmalı.
PAPER_COLOR_RATIO = 0.03
PAPER_COLOR_SCALE = 0.25  # Kağıt rengi bu ölçekte hesaplanır. Neden: yavaş değişiyor, tam boyutta bulanıklaştırmak gereksiz.
# Kalemin kağıttan renk farkı (Lab a-b düzleminde) bundan azsa kalem renksiz sayılır ve ayıklama yapılmaz. Neden 12: doğrulamada
# kırmızı ve mor kalemler 15-23; altında kalanlar siyah ya da soluk mavi.
MIN_PEN_CHROMA = 12.0
# Mürekkep, kalem renginin en az bu kadarını taşımalı. Neden 0,25: 0,4 ince kalemde teli koparıyordu (d9_C103).
PEN_COLOR_KEEP = 0.25
# --- Çizgili kağıt temizliği, kalemi elemanlardan öğrenerek (Aşama 7b) ---
# Şema dışında bırakılan pay (uzun kenarın oranı). Neden: masa ve örtü deseni mürekkep sanılıyor; teller elemanların çevresindedir.
SCHEMATIC_MARGIN = 0.04
MIN_PEN_PIXELS = 200      # Eleman kutularında bundan az mürekkep varsa kalem bütün maskeden öğrenilir.
# Defter çizgisi, kalem koyuluğundan kağıda doğru bu oranda açıktır. Neden 0,35: doğrulamada 0,25 ile aynı sonucu verdi.
RULING_LIGHTER_RATIO = 0.35
RULING_DARK_WINDOW_PX = 5  # Pikselin koyuluğu bu penceredeki en koyu değerdir. Neden: kalem çizgisinin kenarı da açık renkli.
# Kaleme benzemeyen en az bu kadar ayrı uzun çizgi varsa kağıt çizgili sayılır. Neden 4: doğrulamada düz kağıtta 0-1, çizgili ya da
# katlanmış kağıtta 4-31 bulundu. Düz kağıtta temizlik yapılmaz; soluk bir teli silmek çizgi bırakmaktan zararlı.
MIN_RULINGS = 4
RULING_MIN_GAP_RATIO = 0.01  # Bundan yakın (uzun kenarın oranı) paralel parçalar aynı çizginin parçalarıdır.
RULING_SAME_ANGLE = 0.35     # Aynı yönde sayılan en büyük açı farkı (radyan, ~20°).
PEN_COLOR_BLUR_PX = 5     # Renk ölçümü bu pencerede yumuşatılır. Neden: JPEG rengi 2x2 bloklarda saklıyor, tek piksel gürültülü.


def resize_to_work(image, max_side=WORK_MAX_SIDE):
    """Uzun kenarı max_side'ı aşan görüntüyü küçültür. Girdi/çıktı: görüntü. INTER_AREA ince çizgileri ortalayarak korur."""
    scale = max_side / max(image.shape[:2])
    if scale >= 1:
        return image
    return cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def odd_size(image, ratio):
    """Uzun kenarın oranını tek sayılı çekirdek boyutuna çevirir (OpenCV tek sayı ister, en az 3)."""
    return max(3, int(round(max(image.shape[:2]) * ratio)) | 1)


def scaled_px(image, px):
    """WORK_MAX_SIDE ölçeğindeki uzunluğu bu görüntünün ölçeğine çevirir."""
    return px * min(1.0, max(image.shape[:2]) / WORK_MAX_SIDE)


def morph_kernel(image, px):
    """Temizlik için tek boyutlu elips çekirdek üretir; ölçeklenince 3'ün altında kalırsa None (işlem atlanır).

    Neden tek sayı: çift boyutlu çekirdeğin merkezi yoktur, OpenCV'de açma/kapama maskeyi bir piksel kaydırır.
    """
    size = int(round(scaled_px(image, px))) | 1
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)) if size >= 3 else None


def to_gray(image_bgr):
    """BGR görüntüyü griye çevirir. Neden: eşikleme ve morfoloji tek kanalda çalışır."""
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)


def darkest_channel(image_bgr):
    """Her pikselde en koyu renk kanalı (tek kanal). Neden: kırmızı kalem gri tonlamada silik kalıp kopuyor, oysa mavi ve
    yeşil kanalda koyu; siyah kalemde sonuç griyle neredeyse aynı."""
    return image_bgr.min(axis=2)


def order_corners(points):
    """4 köşeyi sol-üst, sağ-üst, sağ-alt, sol-alt sırasına koyar (dönüşümde kağıt ters dönmesin diye)."""
    points = np.asarray(points, dtype=np.float32).reshape(4, 2)
    center = points.mean(axis=0)
    angles = np.arctan2(points[:, 1] - center[1], points[:, 0] - center[0])
    points = points[np.argsort(angles)]
    return np.roll(points, -int(np.argmin(points.sum(axis=1))), axis=0)


def border_color_diff(image_bgr, quad):
    """Dörtgenin hemen içindeki ve dışındaki şeritlerin medyan Lab renkleri arasındaki uzaklığı döndürür."""
    inside = np.zeros(image_bgr.shape[:2], np.uint8)
    cv2.fillConvexPoly(inside, quad.astype(np.int32), 255)
    near = np.ones((2 * PAPER_RING_NEAR_PX + 1,) * 2, np.uint8)
    far = np.ones((2 * PAPER_RING_FAR_PX + 1,) * 2, np.uint8)
    ring_in = (cv2.erode(inside, near) > 0) & (cv2.erode(inside, far) == 0)
    ring_out = (cv2.dilate(inside, far) > 0) & (cv2.dilate(inside, near) == 0)
    if not ring_in.any() or not ring_out.any():
        return 0.0
    lab = cv2.cvtColor(image_bgr.astype(np.float32) / 255, cv2.COLOR_BGR2Lab)
    return float(np.linalg.norm(np.median(lab[ring_in], axis=0) - np.median(lab[ring_out], axis=0)))


def find_paper_corners(image_bgr):
    """Kağıdın 4 köşesini bulur.

    Girdi: BGR görüntü. Çıktı: orijinal ölçekte 4x2 köşe dizisi, bulunamazsa None.
    Yöntem: Canny → kenarları kalınlaştır → konturlar → 4 köşeli dışbükey yaklaşım → iç/dış renk farkı kontrolü.
    """
    small = resize_to_work(image_bgr, PAPER_SEARCH_SIDE)
    edges = cv2.Canny(cv2.GaussianBlur(to_gray(small), (5, 5), 0), CANNY_LOW, CANNY_HIGH)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=2)
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    min_area = MIN_PAPER_AREA_RATIO * small.shape[0] * small.shape[1]
    for contour in sorted(contours, key=cv2.contourArea, reverse=True):
        if cv2.contourArea(contour) < min_area:
            break
        quad = cv2.approxPolyDP(contour, APPROX_EPS_RATIO * cv2.arcLength(contour, True), True)
        if len(quad) != 4 or not cv2.isContourConvex(quad):
            continue
        quad = order_corners(quad)
        if border_color_diff(small, quad) >= MIN_PAPER_COLOR_DIFF:
            return quad * (max(image_bgr.shape[:2]) / max(small.shape[:2]))
    return None


def correct_perspective(image_bgr):
    """Kağıdı kuşbakışı görünüme getirir.

    Girdi: BGR görüntü. Çıktı: (görüntü, uygulandı_mı). Kağıt bulunamazsa görüntü aynen döner ve loglanır.
    """
    corners = find_paper_corners(image_bgr)
    if corners is None:
        log.info("Kağıt kenarı bulunamadı, perspektif düzeltme atlandı.")
        return image_bgr, False
    tl, tr, br, bl = corners
    width = int(round(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))))
    height = int(round(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))))
    target = np.float32([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]])
    matrix = cv2.getPerspectiveTransform(corners.astype(np.float32), target)
    flat = cv2.warpPerspective(image_bgr, matrix, (width, height), borderMode=cv2.BORDER_REPLICATE)
    trim = int(round(max(width, height) * PAPER_TRIM_RATIO))
    return flat[trim:height - trim, trim:width - trim], True


def correct_shadow(gray, kernel_ratio=BACKGROUND_KERNEL_RATIO):
    """Gölgeyi giderir: zemin aydınlatmasını tahmin edip görüntüyü ona böler.

    Girdi: gri görüntü. Çıktı: zemini ~255 olan gri görüntü.
    Neden bölme: kameradaki parlaklık ≈ yüzey yansıması x ışık; ışığa bölünce geriye yansıma (mürekkep/kağıt) kalır.
    Neden kapama: parlak zeminde koyu ve ince yapıları (mürekkep) siler, geriye yalnız zemin kalır.
    """
    size = odd_size(gray, kernel_ratio)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (size, size))
    background = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
    background = cv2.GaussianBlur(background, (size, size), 0)  # Neden: kare çekirdeğin basamak izlerini yumuşatmak.
    return cv2.divide(gray, np.maximum(background, 1), scale=255)


def enhance_contrast(gray):
    """CLAHE ile yerel kontrastı artırır. Neden genel eşitleme değil: o, gölgeli bölgelerde zemini de aşırı açar/koyultur."""
    return cv2.createCLAHE(CLAHE_CLIP, (CLAHE_TILES, CLAHE_TILES)).apply(gray)


def threshold_fixed(gray, value=FIXED_THRESHOLD):
    """(a) Sabit eşik: value'dan koyu pikseller mürekkep. En basit yöntem, karşılaştırma tabanı."""
    return cv2.threshold(gray, value, 255, cv2.THRESH_BINARY_INV)[1]


def threshold_otsu(gray):
    """(b) Otsu: histogramı iki sınıfa en iyi ayıran tek eşiği kendisi bulur. Işık eşit değilse zorlanır."""
    return cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]


def threshold_adaptive(gray, block_ratio=ADAPTIVE_BLOCK_RATIO, c=ADAPTIVE_C):
    """(c) Adaptif Gauss: her piksel, komşuluğunun ağırlıklı ortalamasından c kadar koyuysa mürekkep sayılır."""
    return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV,
                                 odd_size(gray, block_ratio), c)


def binarize(gray, method=DEFAULT_METHOD, clahe=False, **params):
    """Seçilen yöntemle mürekkep maskesi üretir.

    Girdi: gri görüntü, METHODS'tan bir ad, CLAHE kullanılsın mı, yöntemin parametreleri. Çıktı: maske (mürekkep 255).
    Sıra: (gerekirse) gölge düzeltme → (istenirse) CLAHE → eşik.
    """
    params = dict(params)
    if method == "golge_adaptif":  # (d)
        gray = correct_shadow(gray, params.pop("kernel_ratio", BACKGROUND_KERNEL_RATIO))
    if clahe:
        gray = enhance_contrast(gray)
    functions = {"sabit": threshold_fixed, "otsu": threshold_otsu,
                 "adaptif": threshold_adaptive, "golge_adaptif": threshold_adaptive}
    return functions[method](gray, **params)


def remove_small_components(ink, min_area):
    """min_area'dan küçük bağlantılı bileşenleri siler. Neden: kağıt dokusu ve toz küçük, kopuk lekeler bırakır."""
    _, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    keep = stats[:, cv2.CC_STAT_AREA] >= min_area
    keep[0] = False  # 0 numaralı bileşen zemindir.
    return np.where(keep[labels], 255, 0).astype(np.uint8)


def clean_mask(ink, open_px=OPEN_PX, min_area=MIN_COMPONENT_AREA, close_px=CLOSE_PX):
    """Mürekkep maskesini temizler: açma → küçük leke silme → kapama.

    Girdi/çıktı: maske (mürekkep 255). Kapama neden sonda: önce yapılsaydı lekeleri birbirine ve çizgilere yapıştırırdı.
    """
    area_scale = scaled_px(ink, 1.0) ** 2  # Neden kare: alan, uzunluğun karesiyle ölçeklenir.
    open_kernel, close_kernel = morph_kernel(ink, open_px), morph_kernel(ink, close_px)
    if open_kernel is not None:
        ink = cv2.morphologyEx(ink, cv2.MORPH_OPEN, open_kernel)
    if min_area > 0:
        ink = remove_small_components(ink, min_area * area_scale)
    if close_kernel is not None:
        ink = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, close_kernel)
    return ink


def save_step(out_dir, name, image):
    """Ara çıktıyı kaydeder; out_dir None ise hiçbir şey yapmaz. imencode neden: Windows'ta Türkçe yollar imwrite'ı bozar."""
    if out_dir is None:
        return
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    cv2.imencode(".png", image)[1].tofile(str(Path(out_dir) / name))


def preprocess(image_bgr, out_dir=None, perspective=True, method=DEFAULT_METHOD, clahe=False, params=None, clean=None):
    """Bütün ön işleme zinciri.

    Girdi: BGR fotoğraf; out_dir verilirse ara çıktılar oraya yazılır. Çıktı: (düzeltilmiş BGR görüntü, mürekkep maskesi).
    Neden ikisi birden: YOLO renkli görüntüde, kablo çıkarma maskede çalışacak; koordinatları aynı olmalı.
    """
    save_step(out_dir, "01_gri.png", to_gray(image_bgr))
    if perspective:
        image_bgr, _ = correct_perspective(image_bgr)
    image_bgr = resize_to_work(image_bgr)
    gray = to_gray(image_bgr)
    save_step(out_dir, "02_perspektif.png", image_bgr)
    if out_dir is not None:
        shadow_free = correct_shadow(gray)
        save_step(out_dir, "03_golge_duzeltme.png", shadow_free)
        save_step(out_dir, "04_clahe.png", enhance_contrast(shadow_free))
    ink = binarize(gray, method, clahe, **(params or {}))
    save_step(out_dir, "05_esikleme.png", 255 - ink)
    ink = clean_mask(ink, **(clean or {}))
    save_step(out_dir, "06_temiz.png", 255 - ink)
    return image_bgr, ink


def local_half_width(ink):
    """Her mürekkep pikseli için yaklaşık yarı çizgi kalınlığı (uzaklık dönüşümünün yerel en büyüğü). Girdi: bool maske."""
    distance = cv2.distanceTransform(ink.astype(np.uint8), cv2.DIST_L2, 3)
    return cv2.dilate(distance, np.ones((RULING_WIDTH_WINDOW_PX,) * 2, np.uint8))


def long_segments(ink):
    """Olasılıksal Hough ile uzun düz çizgi parçaları [(x1, y1, x2, y2)]. Girdi: bool maske."""
    short_side = min(ink.shape)
    length = int(RULING_MIN_LENGTH_RATIO * short_side)
    segments = cv2.HoughLinesP(ink.astype(np.uint8) * 255, 1, np.deg2rad(RULING_ANGLE_STEP_DEG), threshold=length // 2,
                               minLineLength=length, maxLineGap=int(RULING_MAX_GAP_RATIO * max(ink.shape)))
    return [] if segments is None else [tuple(int(v) for v in s) for s in segments[:, 0]]


def segment_width(half, ink, segment):
    """Bir çizgi parçası boyunca mürekkep piksellerinin ortanca yarı kalınlığı (mürekkep yoksa 0)."""
    line = np.zeros(ink.shape, np.uint8)
    cv2.line(line, segment[:2], segment[2:], 1, 1)
    on_ink = (line > 0) & ink
    return float(np.median(half[on_ink])) if on_ink.any() else 0.0


def remove_rulings(ink):
    """Defter çizgilerini siler: kalemden belirgin ince, uzun düz çizgiler. Girdi/çıktı: maske (mürekkep 255).

    Neden kalınlık: çizgili kâğıtta defter çizgileri ikili görüntüde kalıyor ve tel sanılıyor (Aşama 6 doğrulamasında çizer 23
    ve 26'nın en kötü hatası). Uzun ve düz olmak tek başına yetmez, dış çevre telleri de öyle; ama kalemden incedirler.
    Silinirken yalnız ince pikseller silinir, böylece defter çizgisini kesen kalem telleri kopmaz.
    """
    mask = ink > 0
    half = local_half_width(mask)
    segments = long_segments(mask)
    near_lines = np.zeros(mask.shape, np.uint8)
    for segment in segments:
        cv2.line(near_lines, segment[:2], segment[2:], 1, 9)
    rest = mask & (near_lines == 0)
    if not segments or not rest.any():
        return ink
    thin = RULING_THIN_RATIO * float(np.median(half[rest]))  # kalem kalınlığı, uzun çizgilerden uzaktaki mürekkepten
    erase = np.zeros(mask.shape, np.uint8)
    for segment in segments:
        width = segment_width(half, mask, segment)
        if width < thin:
            cv2.line(erase, segment[:2], segment[2:], 1, int(2 * np.ceil(width) + 3))
    return np.where(mask & ~((erase > 0) & (half <= thin)), 255, 0).astype(np.uint8)


def paper_color_offset(image_bgr):
    """Her pikselin, çevresindeki kağıda göre renk farkı (Lab a-b, HxWx2). Neden fark: gölge ve sarı ışık kağıdın rengini kaydırıyor."""
    h, w = image_bgr.shape[:2]
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2Lab).astype(np.float32)[:, :, 1:]
    small = cv2.resize(lab, None, fx=PAPER_COLOR_SCALE, fy=PAPER_COLOR_SCALE, interpolation=cv2.INTER_AREA)
    size = odd_size(small, PAPER_COLOR_RATIO)
    return cv2.GaussianBlur(lab, (3, 3), 0) - cv2.resize(cv2.blur(small, (size, size)), (w, h))


def keep_pen_color(ink, image_bgr):
    """Kalem renkliyse kalemin renginde olmayan mürekkebi siler. Girdi/çıktı: maske (mürekkep 255); renksiz kalemde aynen döner.

    Neden: renkli kalemle çizgili kâğıda çizilen şemada gri defter çizgileri kalınlıkla her zaman ayrılamıyor, renkle ayrılıyor.
    Sınır: başka renkle yazılmış yazılar da silinir; bu maske yalnız tel bulmada kullanıldığı için sorun değil (OCR fotoğrafı okur).
    """
    mask = ink > 0
    if not mask.any():
        return ink
    offset, half = paper_color_offset(image_bgr), local_half_width(mask)
    pen = np.median(offset[mask & (half >= np.median(half[mask]))], axis=0)  # kalem rengi, kalın mürekkepten
    chroma = float(np.hypot(*pen))
    if chroma < MIN_PEN_CHROMA:
        return ink
    amount = cv2.GaussianBlur(offset @ (pen / chroma), (PEN_COLOR_BLUR_PX,) * 2, 0)
    return np.where(mask & (amount >= PEN_COLOR_KEEP * chroma), 255, 0).astype(np.uint8)


def boxes_mask(shape, boxes):
    """Kutuların içi True olan maske. Girdi: (boy, en), [(x1, y1, x2, y2)]."""
    mask = np.zeros(shape, bool)
    for box in boxes:
        x1, y1, x2, y2 = (max(0, int(v)) for v in box)
        mask[y1:y2 + 1, x1:x2 + 1] = True
    return mask


def pen_profile(ink, image_bgr, shadow_free, element_boxes):
    """Kalemi, tespit edilen elemanların içindeki mürekkepten öğrenir.

    Neden elemanlar: bütün maskede defter çizgisi ve masa örtüsü de var; elemanın içindeki kalın mürekkep kesin kalemdir.
    Çıktı: {"maske", "yari" (piksel başına yarı kalınlık), "kalem_yari", "koyu" (piksel koyuluğu), "koyu_esik", "renk" (kalem
    rengini taşıma miktarı), "renk_esik" (renksiz kalemde None)}.
    """
    mask = ink > 0
    inside = boxes_mask(ink.shape, element_boxes) & mask
    inside = inside if inside.sum() >= MIN_PEN_PIXELS else mask
    half, offset = local_half_width(mask), paper_color_offset(image_bgr)
    pen_half = float(np.median(half[inside]))
    thick = inside & (half >= pen_half)
    pen = np.median(offset[thick], axis=0)
    chroma = float(np.hypot(*pen))
    amount = cv2.GaussianBlur(offset @ (pen / max(chroma, 1e-6)), (PEN_COLOR_BLUR_PX,) * 2, 0)
    dark = cv2.erode(shadow_free, np.ones((RULING_DARK_WINDOW_PX,) * 2, np.uint8))
    pen_dark = float(np.median(dark[thick]))
    return {"maske": mask, "yari": half, "kalem_yari": pen_half, "koyu": dark,
            "koyu_esik": pen_dark + RULING_LIGHTER_RATIO * (255 - pen_dark), "renk": amount,
            "renk_esik": PEN_COLOR_KEEP * chroma if chroma >= MIN_PEN_CHROMA else None}


def ruling_segments(pen, boxes):
    """Kaleme benzemeyen (daha açık, başka renkte ya da belirgin ince) uzun düz çizgiler. boxes: bakılmayacak kutular (elemanlar, yazılar)."""
    free, out = pen["maske"] & ~boxes_mask(pen["maske"].shape, boxes), []
    for segment in long_segments(pen["maske"]):
        line = np.zeros(free.shape, np.uint8)
        cv2.line(line, segment[:2], segment[2:], 1, 1)
        on_ink = (line > 0) & free
        if not on_ink.any():
            continue
        lighter = np.median(pen["koyu"][on_ink]) > pen["koyu_esik"]
        other_color = pen["renk_esik"] is not None and np.median(pen["renk"][on_ink]) < pen["renk_esik"]
        if lighter or other_color or np.median(pen["yari"][on_ink]) < RULING_THIN_RATIO * pen["kalem_yari"]:
            out.append(segment)
    return out


def distinct_lines(segments, shape):
    """Aynı çizginin parçalarını bir sayarak ayrı çizgi sayısı. Yöntem: merkeze dik uzaklık ve açı (Hough'taki rho-theta)."""
    lines, gap = [], RULING_MIN_GAP_RATIO * max(shape)
    for x1, y1, x2, y2 in segments:
        angle = np.arctan2(y2 - y1, x2 - x1) % np.pi
        distance = (y1 - shape[0] / 2) * np.cos(angle) - (x1 - shape[1] / 2) * np.sin(angle)
        turn = [abs(angle - a) for _, a in lines]
        if all(abs(distance - d) > gap or min(t, np.pi - t) > RULING_SAME_ANGLE for (d, _), t in zip(lines, turn)):
            lines.append((distance, angle))
    return len(lines)


def clean_paper(ink, image_bgr, shadow_free, element_boxes, all_boxes):
    """Tel bulma için maskeyi temizler: şema dışını atar; kağıt çizgiliyse defter çizgilerini renk, koyuluk ve kalınlıkla siler.

    Girdi: maske, fotoğraf, gölgesi giderilmiş gri, sembol kutuları (kalem bunlardan öğrenilir), bütün tespit kutuları.
    """
    h, w = ink.shape
    corners, margin = np.array(all_boxes, float), SCHEMATIC_MARGIN * max(h, w)
    area = [*(corners[:, :2].min(axis=0) - margin), *(corners[:, 2:].max(axis=0) + margin)]
    ink = np.where(boxes_mask(ink.shape, [area]), ink, 0).astype(np.uint8)
    if not ink.any():
        return ink
    pen = pen_profile(ink, image_bgr, shadow_free, element_boxes)
    rulings = ruling_segments(pen, all_boxes)
    if distinct_lines(rulings, ink.shape) < MIN_RULINGS:
        return ink
    near = np.zeros(ink.shape, np.uint8)
    for segment in rulings:
        cv2.line(near, segment[:2], segment[2:], 1, int(2 * np.ceil(pen["kalem_yari"]) + 3))
    keep = pen["maske"] & ~((near > 0) & (pen["koyu"] > pen["koyu_esik"]))
    if pen["renk_esik"] is not None:
        keep &= pen["renk"] >= pen["renk_esik"]
    return remove_rulings(np.where(keep, 255, 0).astype(np.uint8))
