"""Transkripti, konunun değiştiği yerlerden bölümlere ayırma."""
import numpy as np

WINDOW = 3


def boundary_similarities(vectors: np.ndarray) -> list[float]:
    """Her kesit sınırının iki yanındaki metinlerin anlamca benzerliğini hesaplar.

    i. değer, i. ve (i+1). kesit arasındaki sınıra aittir. Düşük değer konu değişimidir.
    """
    similarities = []
    for i in range(1, len(vectors)):
        before = vectors[max(0, i - WINDOW) : i].mean(axis=0)
        after = vectors[i : i + WINDOW].mean(axis=0)
        norm = np.linalg.norm(before) * np.linalg.norm(after)
        similarities.append(float(before @ after / norm))
    return similarities


def split_into_chapters(
    segments: list[dict], vectors: list[list[float]]
) -> list[list[dict]]:
    """max_s'den uzun her bölümü, içindeki en belirgin konu değişiminden ikiye ayırır.

    Süre sınırları videoya göre ayarlanır: kısa videoda en fazla 1, uzun videoda 7 dakika.
    """
    if not segments:
        return []
    duration = segments[-1]["end"] - segments[0]["start"]
    max_s = min(max(duration / 8, 60.0), 420.0)
    min_s = max_s / 3
    similarities = boundary_similarities(np.asarray(vectors))

    chapters = []
    pending = [(0, len(segments))]
    while pending:
        first, last = pending.pop()
        start, end = segments[first]["start"], segments[last - 1]["end"]
        cuts = [
            cut
            for cut in range(first + 1, last)
            if segments[cut - 1]["end"] - start >= min_s
            and end - segments[cut]["start"] >= min_s
        ]
        if end - start <= max_s or not cuts:
            chapters.append(segments[first:last])
            continue
        best = min(cuts, key=lambda cut: similarities[cut - 1])
        # Önce sol yarı işlensin diye sağ yarı alta konur, sıra korunur.
        pending += [(best, last), (first, best)]
    return chapters
