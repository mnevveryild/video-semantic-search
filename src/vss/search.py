"""Soruya en yakın video anlarını bulma."""
from vss.embedding import Embedder
from vss.store import ChunkStore

# Bir sonucun alakalı sayılması için iki koşul (calibrate_threshold.py ile ayarlanır):
MIN_SCORE = 0.45  # Skor tek başına yeterli olmalı. Konu hiçbir videoda yoksa hepsi elenir.
MIN_RATIO = 0.88  # En iyi sonuca yakın olmalı. Listenin sonundaki zayıf sonuçlar elenir.


def mark_relevant(
    results: list[dict], min_score: float = MIN_SCORE, min_ratio: float = MIN_RATIO
) -> list[dict]:
    """Skora göre sıralı sonuçlara 'relevant' alanını ekler."""
    if not results:
        return []
    limit = max(min_score, results[0]["score"] * min_ratio)
    return [{**result, "relevant": result["score"] >= limit} for result in results]


def drop_overlapping(results: list[dict]) -> list[dict]:
    """Aynı videoda zamanı çakışan sonuçlardan yalnızca en üst sıradakini tutar."""
    kept = []
    for result in results:
        overlaps = any(
            result["video"] == other["video"]
            and result["start"] < other["end"]
            and other["start"] < result["end"]
            for other in kept
        )
        if not overlaps:
            kept.append(result)
    return kept


def search_chunks(
    query: str,
    embedder: Embedder,
    store: ChunkStore,
    limit: int = 5,
    video: str | None = None,
) -> list[dict]:
    """Soruya en yakın, çakışmayan en fazla limit kadar parçayı alaka bilgisiyle döndürür."""
    vector = embedder.encode([query])[0]
    # Ayıklama sonuçları azaltacağı için gerekenden fazla aday istiyoruz.
    candidates = store.search(vector, limit=limit * 3, video=video)
    return mark_relevant(drop_overlapping(candidates)[:limit])
