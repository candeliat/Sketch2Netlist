"""Aşama 5c — OCR çıktısını kendi algoritmamızla çözme (CTC). Katman: bizim yazdığımız algoritma; büyük dil modeli YOK.

PaddleOCR her zaman adımı (görüntünün dar bir dikey şeridi) için bütün karakterlerin olasılığını üretir; hazır sistem
yalnız her adımın en olası karakterini alıp birleştirir ("argmax"). Burada:
1. Her adımın en olası K karakteri saklanır (yer kazanmak için).
2. Işın araması ile en olası birkaç aday metin bulunur.
3. Düzeltme kurallarının önerdiği metinler de (ör. "802" → "80Ω") CTC ileri algoritmasıyla puanlanır; kural artık
   körü körüne uygulanmaz, görüntü o metni destekliyorsa seçilir.
4. Puanı en iyiye yeterince yakın adaylar arasından istenen koşula (geçerli değer, elemanın birimi) uyan seçilir.
"""
import numpy as np

TOP_K = 5             # Adım başına saklanan karakter sayısı. Neden 5: olasılığın neredeyse tamamı ilk birkaç karakterde.
BEAM_WIDTH = 10       # Işın aramasında tutulan aday sayısı.
MIN_PROB = 1e-8       # Saklanmayan karakterlere verilen en düşük olasılık (log(0) olmasın).
TRAILING_BLANK = 0.999  # Sondaki bu kadar emin "boş" adımlar atılır (toplu okumadaki dolgu; olabilirliği değiştirmez).
BLANK = 0             # PaddleOCR karakter listesinde 0. sıra "blank".


def compress(probabilities, k=TOP_K):
    """(T, C) olasılık tablosunu adım başına en olası k karaktere indirir. Çıktı: (ids int32 (T, k), probs float16 (T, k))."""
    ids = np.argsort(-probabilities, axis=1)[:, :k]
    probs = np.take_along_axis(probabilities, ids, axis=1)
    keep = len(ids)
    while keep > 1 and ids[keep - 1, 0] == BLANK and probs[keep - 1, 0] > TRAILING_BLANK:
        keep -= 1
    return ids[:keep].astype(np.int32), probs[:keep].astype(np.float16)


def emission_table(ids, probs):
    """Adım başına {karakter: log olasılık} ve saklanmayanlar için taban log olasılığı. Çıktı: (sözlük listesi, taban dizisi)."""
    probs = probs.astype(np.float64)
    rest = np.clip(1 - probs.sum(axis=1), MIN_PROB, None)
    floor = np.log(np.maximum(rest / 1000, MIN_PROB))  # Kalan olasılık binlerce karaktere paylaşılır; kaba ama tutarlı.
    return [dict(zip(row_ids.tolist(), np.log(np.maximum(row_p, MIN_PROB)).tolist())) for row_ids, row_p in zip(ids, probs)], floor


def log_likelihood(label, ids, probs):
    """CTC ileri algoritması: label (karakter sırası numaraları) metninin bu görüntüden çıkma log olasılığı.

    Neden: kuralların önerdiği bir düzeltmenin görüntüyle ne kadar uyuştuğunu ölçmek için. Standart CTC: etiketin arasına
    ve iki ucuna "boş" eklenir; her adımda aynı yerde kalınır, bir ilerlenir ya da (farklı karakterler arasında) boş atlanır.
    """
    table, floor = emission_table(ids, probs)
    ext = [BLANK]
    for c in label:
        ext += [c, BLANK]
    emit = lambda t, c: table[t].get(c, floor[t])  # noqa: E731 — kısa yardımcı
    alpha = np.full(len(ext), -np.inf)
    alpha[0] = emit(0, BLANK)
    if len(ext) > 1:
        alpha[1] = emit(0, ext[1])
    for t in range(1, len(table)):
        previous = alpha.copy()
        for s in range(len(ext)):
            terms = [previous[s]] + ([previous[s - 1]] if s >= 1 else [])
            if s >= 2 and ext[s] != BLANK and ext[s] != ext[s - 2]:
                terms.append(previous[s - 2])
            alpha[s] = np.logaddexp.reduce(terms) + emit(t, ext[s])
    return float(np.logaddexp(alpha[-1], alpha[-2]) if len(ext) > 1 else alpha[-1])


def beam_search(ids, probs, width=BEAM_WIDTH):
    """CTC önek ışın araması (yalnız saklanan K karakter üzerinde). Çıktı: [(karakter sırası numaraları, log olasılık)].

    Her önek için iki olasılık tutulur: boşla biten (pb) ve karakterle biten (pnb). Neden ikisi: CTC'de art arda aynı
    karakter tek sayılır; "ll" yazmak için araya boş girmesi gerekir.
    """
    table, _ = emission_table(ids, probs)
    beams = {(): (0.0, -np.inf)}
    for step in table:
        nxt = {}
        add = lambda key, pb, pnb: nxt.__setitem__(key, (np.logaddexp(nxt.get(key, (-np.inf, -np.inf))[0], pb),  # noqa: E731
                                                          np.logaddexp(nxt.get(key, (-np.inf, -np.inf))[1], pnb)))
        for prefix, (pb, pnb) in beams.items():
            total = np.logaddexp(pb, pnb)
            for c, lp in step.items():
                if c == BLANK:
                    add(prefix, total + lp, -np.inf)
                elif prefix and prefix[-1] == c:
                    add(prefix, -np.inf, pnb + lp)             # aynı karakter sürüyor
                    add(prefix + (c,), -np.inf, pb + lp)        # boştan sonra yeni karakter
                else:
                    add(prefix + (c,), -np.inf, total + lp)
        beams = dict(sorted(nxt.items(), key=lambda kv: -np.logaddexp(*kv[1]))[:width])
    return [(list(k), float(np.logaddexp(*v))) for k, v in beams.items()]


def candidates(ids, probs, characters, variants):
    """Aday metinler ve log olasılıkları: ışın araması + her ışın adayının kural düzeltmeleri (CTC ile yeniden puanlanır).

    Girdi: characters = modelin karakter listesi, variants(metin) → düzeltilmiş metinler. Çıktı: {metin: log olasılık}.
    """
    index = {c: i for i, c in enumerate(characters)}
    result = {}
    for label, score in beam_search(ids, probs):
        text = "".join(characters[i] for i in label)
        result[text] = max(score, result.get(text, -np.inf))
        for variant in variants(text):
            if variant not in result and all(c in index for c in variant):
                result[variant] = log_likelihood([index[c] for c in variant], ids, probs)
    return result


def choose(scored, accept, margin):
    """En olası metni ya da ona `margin` (log olasılık) kadar yakın olup accept(metin) koşulunu sağlayan en iyi adayı seçer.

    Neden pay: koşula uyan aday görüntüyle de uyuşmalı; çok düşük puanlı bir adayı yalnız biçimi doğru diye seçmeyiz.
    """
    best = max(scored, key=scored.get)
    fitting = [t for t, s in scored.items() if accept(t) and s >= scored[best] - margin]
    return max(fitting, key=scored.get) if fitting else best
