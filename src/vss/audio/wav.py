import wave

import torch

SAMPLE_RATE = 16000


def load_wav(path: str) -> torch.Tensor:
    """16 kHz mono 16 bit WAV dosyasını -1..+1 aralığında float32 tensöre çevirir."""
    with wave.open(path, "rb") as wav:
        if (
            wav.getframerate() != SAMPLE_RATE
            or wav.getnchannels() != 1
            or wav.getsampwidth() != 2
        ):
            raise ValueError("Ses 16 kHz, mono ve 16 bit olmalı.")
        raw = wav.readframes(wav.getnframes())
    samples = torch.frombuffer(bytearray(raw), dtype=torch.int16)
    return samples.float() / 32768.0