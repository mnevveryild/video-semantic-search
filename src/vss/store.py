"""Parça vektörlerini Qdrant'ta saklama ve arama (yerel mod, sunucu gerekmez)."""
import uuid
from pathlib import Path

from qdrant_client import QdrantClient, models

COLLECTION = "chunks"


def _only_video(video: str) -> models.Filter:
    return models.Filter(
        must=[models.FieldCondition(key="video", match=models.MatchValue(value=video))]
    )


class ChunkStore:
    """Parçaları vektörleriyle birlikte diskte tutar."""

    def __init__(self, path: Path = Path("data/qdrant")):
        # API ve arka plan işçisi farklı thread'lerden erişir, sırayı çağıran kilitle sağlar.
        self._client = QdrantClient(
            path=str(path), force_disable_check_same_thread=True
        )

    def replace_video(
        self, video: str, chunks: list[dict], vectors: list[list[float]]
    ) -> None:
        """Videonun eski parçalarını siler, yenilerini yazar."""
        if not chunks:
            raise ValueError(f"{video}: kaydedilecek parça yok")
        if not self._client.collection_exists(COLLECTION):
            self._client.create_collection(
                COLLECTION,
                vectors_config=models.VectorParams(
                    size=len(vectors[0]), distance=models.Distance.COSINE
                ),
            )
        self._client.delete(
            COLLECTION,
            points_selector=_only_video(video),
        )
        self._client.upsert(
            COLLECTION,
            points=[
                models.PointStruct(
                    id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{video}#{chunk['id']}")),
                    vector=vector,
                    payload={
                        "video": video,
                        "start": chunk["start"],
                        "end": chunk["end"],
                        "language": chunk["language"],
                        "text": chunk["text"],
                    },
                )
                for chunk, vector in zip(chunks, vectors, strict=True)
            ],
        )

    def search(
        self, vector: list[float], limit: int = 5, video: str | None = None
    ) -> list[dict]:
        """En yakın parçaları, skoru yüksek olandan başlayarak döndürür.

        video verilirse yalnızca o videoda arar.
        """
        if not self._client.collection_exists(COLLECTION):
            return []
        points = self._client.query_points(
            COLLECTION,
            query=vector,
            limit=limit,
            query_filter=_only_video(video) if video else None,
        ).points
        return [{**point.payload, "score": point.score} for point in points]

    def count(self) -> int:
        """Kayıtlı toplam parça sayısı."""
        if not self._client.collection_exists(COLLECTION):
            return 0
        return self._client.count(COLLECTION).count

    def close(self) -> None:
        self._client.close()
