"""Qwen3-ASR ile bölüm bölüm transkripsiyon."""
import torch
from qwen_asr import Qwen3ASRModel

from vss.audio.wav import SAMPLE_RATE


class QwenTranscriber:
    """Modeli bir kez yükler, istenen kadar bölümü transkribe eder."""

    def __init__(
        self, model_name: str = "Qwen/Qwen3-ASR-0.6B", max_new_tokens: int = 512
    ):
        self.model_name = model_name
        self._model = Qwen3ASRModel.from_pretrained(
            model_name,
            dtype=torch.bfloat16,
            device_map="cuda:0",
            max_inference_batch_size=1,
            max_new_tokens=max_new_tokens,
        )

    def transcribe_chunks(self, wav: torch.Tensor, chunks: list[dict]) -> list[dict]:
        """Her bölümü ayrı transkribe eder, dil ve metinle genişletilmiş bölümleri döndürür."""
        results = []
        for chunk in chunks:
            first = int(chunk["start"] * SAMPLE_RATE)
            last = int(chunk["end"] * SAMPLE_RATE)
            audio = (wav[first:last].numpy(), SAMPLE_RATE)
            result = self._model.transcribe(audio=audio, language=None)[0]
            results.append({**chunk, "language": result.language, "text": result.text})
        return results