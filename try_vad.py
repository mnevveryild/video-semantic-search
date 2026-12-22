import sys
import wave
from vss.audio.segmenting import merge_segments
import torch
from silero_vad import get_speech_timestamps, load_silero_vad

DEFAULT_AUDIO = "data/audio/christmas.wav"
SAMPLE_RATE = 16000


def load_wav(path: str) -> torch.Tensor:
    """16 bit mono WAV dosyasını -1..+1 aralığında float32 tensöre çevirir."""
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


def main() -> None:
    audio_path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_AUDIO
    wav = load_wav(audio_path)
    duration = wav.numel() / SAMPLE_RATE

    model = load_silero_vad()
    segments = get_speech_timestamps(
        wav, model, sampling_rate=SAMPLE_RATE, return_seconds=True
    )

    speech_total = 0.0
    for i, seg in enumerate(segments, start=1):
        length = seg["end"] - seg["start"]
        speech_total += length
        print(f"{i:>3}. {seg['start']:7.2f} - {seg['end']:7.2f}  ({length:5.2f} sn)")

    print("-" * 40)
    print(f"Parça sayısı   : {len(segments)}")
    print(f"Toplam konuşma : {speech_total:.1f} sn / {duration:.1f} sn")
    print(f"Konuşma oranı  : {speech_total / duration:.0%}")
    max_chunk_s = 15.0
    chunks = merge_segments(segments, max_chunk_s=max_chunk_s)

    print()
    print(f"Birleştirilmiş bölümler (en fazla {max_chunk_s:.0f} sn):")
    for i, chunk in enumerate(chunks, start=1):
        length = chunk["end"] - chunk["start"]
        print(f"{i:>3}. {chunk['start']:7.2f} - {chunk['end']:7.2f}  ({length:5.2f} sn)")

    longest = max(c["end"] - c["start"] for c in chunks)
    print("-" * 40)
    print(f"Bölüm sayısı  : {len(chunks)}")
    print(f"En uzun bölüm : {longest:.1f} sn")


if __name__ == "__main__":
    main()