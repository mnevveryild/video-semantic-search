"""bge-reranker-v2-m3 ile arama sonuçlarını yeniden sıralama."""
import torch
from sentence_transformers import CrossEncoder


class Reranker:
    """Soru ve parçayı birlikte okuyarak daha isabetli bir skor verir."""

    def __init__(
        self, model_name: str = "BAAI/bge-reranker-v2-m3", device: str = "cuda:0"
    ):
        self._model = CrossEncoder(
            model_name, device=device, model_kwargs={"dtype": torch.float16}
        )

    def rerank(self, query: str, results: list[dict]) -> list[dict]:
        """Sonuçları yeni skorlarıyla, en iyiden başlayarak döndürür."""
        if not results:
            return []
        scores = self._model.predict([(query, result["text"]) for result in results])
        rescored = [
            {**result, "score": float(score)}
            for result, score in zip(results, scores, strict=True)
        ]
        return sorted(rescored, key=lambda result: result["score"], reverse=True)
