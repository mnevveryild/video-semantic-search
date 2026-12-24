"""bge-m3 ile metinleri anlam vektörlerine çevirme."""
import torch
from sentence_transformers import SentenceTransformer


class Embedder:
    """Modeli bir kez yükler, metinleri 1 uzunluğunda vektörlere çevirir."""

    def __init__(self, model_name: str = "BAAI/bge-m3", device: str = "cuda:0"):
        self._model = SentenceTransformer(
            model_name, device=device, model_kwargs={"dtype": torch.float16}
        )

    def encode(self, texts: list[str]) -> list[list[float]]:
        """Her metin için bir vektör döndürür."""
        return self._model.encode(texts, normalize_embeddings=True).tolist()
