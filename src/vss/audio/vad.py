"""Silero VAD ile konuşma parçalarını bulma."""
import torch
from silero_vad import get_speech_timestamps, load_silero_vad

from vss.audio.wav import SAMPLE_RATE


def detect_speech(wav: torch.Tensor) -> list[dict]:
    """Konuşma parçalarını saniye cinsinden [{'start': .., 'end': ..}, ...] döndürür."""
    model = load_silero_vad()
    return get_speech_timestamps(
        wav, model, sampling_rate=SAMPLE_RATE, return_seconds=True
    )