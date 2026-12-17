"""Transistörde emetör bacağını ok başından bulma (katman 1: klasik görüntü işleme).

Sıra: sembolü baz solda olacak biçimde döndür → baz çubuğunu bul → çubuktan çıkan üst ve alt bacağın çizgisini ara →
bacak boyunca çizgi kalınlığını aşan mürekkebi topla. Ok başı olan bacakta bu fazlalık büyüktür; o bacak emetördür.
Neden eski kural (merkezle uç arasındaki şerit) değişti: bacaklar merkezden değil çubuktan çıkıyor ve dirsek yapıyor; şerit
bacağın dışına düşüyordu. Gözle etiketlenen transistörlerde doğru emetör (17.12.2026): ayar 30/41 → 36/41, test 13/19 → 18/19.
Okun baktığı yön (NPN/PNP) aynı profilden denendi ve alınmadı: testte 10/19, "hepsi NPN" demekten (15/19) kötü.
"""
import math

import cv2
import numpy as np

SIDE = 120               # Sembolün uzun kenarı bu piksele getirilir; aşağıdaki piksel ölçüleri bu boya göredir.
INK_LEVEL = 100          # Boyutlandırmadan sonra mürekkep sayılan gri düzey (0-255). Neden yarıdan az: ince çizgi küçülünce soluyor.
BAR_RANGE = (0.10, 0.75) # Baz çubuğunun arandığı sütunlar (genişliğin oranı). Neden: sol uç baz teli, sağ uç çember ya da bacak dirseği.
START_RANGE = (0.2, 0.8) # Bacağın çubuktan çıkabileceği satırlar (yüksekliğin oranı).
START_STEP, ANGLE_STEP = 3, 5  # Arama adımları (piksel, derece).
ANGLE_RANGE = (10, 75)   # Bacağın baz eksenine göre açısı (derece); 0 baz telinin, 90 çubuğun kendisidir.
LEG_GAP, GAP_COST = 5, 3 # Bacak izlenirken toplam bu kadar boş piksele izin verilir; her boşluk uzunluktan GAP_COST düşürür.
LEG_MIN = 15             # Bundan kısa çizgi (piksel) bacak sayılmaz.
HALF_WIDTH = 8           # Bacağın iki yanında mürekkep sayılan uzaklık. Neden: daha genişi çember ve yakın yazıyı da sayıyor.
HEAD_LENGTH = 22         # Ok başının uzunluğu: fazla mürekkep bu uzunluktaki en dolu aralıkta toplanır.
BAR_SKIP = 0.08          # Bacağın çubuğa bitişik bu oranı atlanır. Neden: çubuğun kalınlığı fazla mürekkep gibi görünüyor.
HEAD_MIN = 30            # Ok başı sayılan en az fazla mürekkep (piksel). Ayar kümesinde 46 oktan 45'i 33 ve üstünde; ok yoksa karar verilmesin diye.
MIN_RATIO = 1.2          # İki bacağın puan oranı bundan küçükse karar verilmez (temel duruş varsayılır).


def upright_symbol(ink, box, angle):
    """Sembolü kırpar, bazı sola gelecek biçimde döndürür, uzun kenarını SIDE yapar. Çıktı: bool maske ya da None."""
    x1, y1, x2, y2 = (max(0, int(v)) for v in box)
    crop = np.rot90(ink[y1:y2 + 1, x1:x2 + 1].astype(np.uint8) * 255, -(angle // 90))
    if min(crop.shape) < 2:
        return None
    scale = SIDE / max(crop.shape)
    size = [max(1, round(v * scale)) for v in crop.shape[::-1]]
    return cv2.resize(np.ascontiguousarray(crop), size, interpolation=cv2.INTER_AREA) > INK_LEVEL


def base_bar(symbol):
    """Baz çubuğunun sütunu: en uzun kesintisiz dikey mürekkebin olduğu sütun."""
    width = symbol.shape[1]
    thick = cv2.dilate(symbol.astype(np.uint8), np.ones((1, 5)))  # hafif eğik çubuk tek sütunda kopmasın diye
    first, best, column = int(width * BAR_RANGE[0]), 0, int(width * BAR_RANGE[0])
    for x in range(first, int(width * BAR_RANGE[1])):
        edges = np.flatnonzero(np.diff(np.r_[0, thick[:, x], 0].astype(int)))
        run = max(edges[1::2] - edges[::2], default=0)
        if run > best:
            best, column = run, x
    return column


def find_leg(symbol, column, side):
    """Çubuktan üste (side = -1) ya da alta (1) giden en uzun mürekkepli doğru: ((x, y), (x, y)) ya da None."""
    height, width = symbol.shape
    thick, steps = cv2.dilate(symbol.astype(np.uint8), np.ones((3, 3))).astype(int), np.arange(SIDE)
    best, leg = 0, None
    for row in range(int(height * START_RANGE[0]), int(height * START_RANGE[1]), START_STEP):
        for degree in range(ANGLE_RANGE[0], ANGLE_RANGE[1] + 1, ANGLE_STEP):
            dx, dy = math.cos(math.radians(degree)), side * math.sin(math.radians(degree))
            xs, ys = column + steps * dx, row + steps * dy
            inside = (xs < width) & (ys >= 0) & (ys < height)
            if inside.sum() < LEG_MIN:
                continue
            gaps = np.cumsum(1 - thick[ys[inside].astype(int), xs[inside].astype(int)])
            length = int(np.searchsorted(gaps, LEG_GAP))
            score = length - GAP_COST * gaps[min(length, len(gaps) - 1)]
            if score > best:
                best, leg = score, ((column, row), (column + (length - 1) * dx, row + (length - 1) * dy))
    return leg


def head_score(symbol, leg):
    """Bacak boyunca, çizginin olağan kalınlığını (ortanca) aşan mürekkebin HEAD_LENGTH aralığındaki en büyük toplamı."""
    start, end = np.array(leg[0], float), np.array(leg[1], float)
    length = np.hypot(*(end - start))
    if length < 1:
        return 0.0
    along = (end - start) / length
    across, offsets = np.array([-along[1], along[0]]), np.arange(-HALF_WIDTH, HALF_WIDTH + 1)
    points = np.round(start + np.arange(0, length)[:, None, None] * along + offsets[None, :, None] * across).astype(int)
    xs, ys = points[..., 0], points[..., 1]
    inside = (xs >= 0) & (ys >= 0) & (xs < symbol.shape[1]) & (ys < symbol.shape[0])
    strip = np.zeros(inside.shape, bool)
    strip[inside] = symbol[ys[inside], xs[inside]]
    amount = strip.sum(axis=1)
    extra = np.maximum(amount - np.median(amount), 0)[int(len(amount) * BAR_SKIP):]
    return float(np.convolve(extra, np.ones(min(HEAD_LENGTH, len(extra))), "valid").max()) if len(extra) else 0.0


def emitter_side(ink, box, angle):
    """Emetör bacağı, baz soldayken üstte mi altta mı? Çıktı: -1 (üst), 1 (alt) ya da None (belirsiz)."""
    symbol = upright_symbol(ink, box, angle)
    if symbol is None:
        return None
    column = base_bar(symbol)
    legs = {side: find_leg(symbol, column, side) for side in (-1, 1)}
    if None in legs.values():
        return None
    scores = {side: head_score(symbol, leg) for side, leg in legs.items()}
    low, high = sorted(scores, key=scores.get)
    return high if scores[high] >= max(HEAD_MIN, MIN_RATIO * scores[low]) else None
