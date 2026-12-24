"""Whisper large-v3-turbo ile bölüm bölüm transkripsiyon (Hugging Face Transformers)."""
import torch
from transformers import pipeline

from vss.audio.wav import SAMPLE_RATE


class WhisperTranscriber:
    """Modeli bir kez yükler, istenen kadar bölümü transkribe eder.

    language verilmezse her bölümün dili otomatik algılanır.
    """

    def __init__(
        self,
        model_name: str = "openai/whisper-large-v3-turbo",
        language: str | None = None,
    ):
        self.model_name = model_name
        self._language = language
        self._pipe = pipeline(
            "automatic-speech-recognition",
            model=model_name,
            dtype=torch.float16,
            device="cuda:0",
        )

    def _detect_language(self, samples) -> str:
        """Bölümün dil kodunu ('tr', 'en', ...) döndürür."""
        features = self._pipe.feature_extractor(
            samples, sampling_rate=SAMPLE_RATE, return_tensors="pt"
        ).input_features
        model = self._pipe.model
        token_ids = model.detect_language(
            input_features=features.to(model.device, model.dtype)
        )
        # Dil token'ı "<|tr|>" biçimindedir.
        return self._pipe.tokenizer.decode(token_ids[0]).strip("<|>")

    def transcribe_chunks(self, wav: torch.Tensor, chunks: list[dict]) -> list[dict]:
        """Her bölümü ayrı transkribe eder, dil ve metinle genişletilmiş bölümleri döndürür."""
        results = []
        for chunk in chunks:
            first = int(chunk["start"] * SAMPLE_RATE)
            last = int(chunk["end"] * SAMPLE_RATE)
            samples = wav[first:last].numpy()
            language = self._language or self._detect_language(samples)
            output = self._pipe(
                {"raw": samples, "sampling_rate": SAMPLE_RATE},
                generate_kwargs={"task": "transcribe", "language": language},
            )
            results.append(
                {**chunk, "language": language, "text": output["text"].strip()}
            )
        return results
