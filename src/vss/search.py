"""Soruya en yakın video anlarını bulma."""
from vss.embedding import Embedder
from vss.store import ChunkStore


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
    """Soruya en yakın, birbiriyle çakışmayan en fazla limit kadar parçayı döndürür."""
    vector = embedder.encode([query])[0]
    # Ayıklama sonuçları azaltacağı için gerekenden fazla aday istiyoruz.
    candidates = store.search(vector, limit=limit * 3, video=video)
    return drop_overlapping(candidates)[:limit]
