"""Deney betiği: VAD, birleştirme ve bölüm bölüm ASR."""
import sys
import time

import torch
from qwen_asr import Qwen3ASRModel
from silero_vad import get_speech_timestamps, load_silero_vad

from vss.audio.segmenting import merge_segments
from vss.audio.wav import SAMPLE_RATE, load_wav

DEFAULT_AUDIO = "data/audio/christmas.wav"
MAX_CHUNK_S = 25.0
GB = 1024 ** 3


def format_time(seconds: float) -> str:
    minutes, secs = divmod(seconds, 60)
    return f"{int(minutes):02d}:{secs:04.1f}"


def main() -> None:
    audio_path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_AUDIO
    wav = load_wav(audio_path)
    duration = wav.numel() / SAMPLE_RATE

    vad_model = load_silero_vad()
    segments = get_speech_timestamps(
        wav, vad_model, sampling_rate=SAMPLE_RATE, return_seconds=True
    )
    chunks = merge_segments(segments, max_chunk_s=MAX_CHUNK_S)
    print(f"{len(segments)} VAD parçası -> {len(chunks)} ASR bölümü\n")

    torch.cuda.reset_peak_memory_stats()
    asr_model = Qwen3ASRModel.from_pretrained(
        "Qwen/Qwen3-ASR-0.6B",
        dtype=torch.bfloat16,
        device_map="cuda:0",
        max_inference_batch_size=1,
        max_new_tokens=512,
    )

    start = time.perf_counter()
    for chunk in chunks:
        first = int(chunk["start"] * SAMPLE_RATE)
        last = int(chunk["end"] * SAMPLE_RATE)
        audio = (wav[first:last].numpy(), SAMPLE_RATE)
        result = asr_model.transcribe(audio=audio, language=None)[0]
        print(
            f"[{format_time(chunk['start'])} - {format_time(chunk['end'])}] "
            f"({result.language}) {result.text}"
        )
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start

    print("-" * 40)
    print(f"Transkripsiyon : {elapsed:.1f} sn")
    print(f"RTF            : {elapsed / duration:.3f}")
    print(f"Tepe VRAM      : {torch.cuda.max_memory_allocated() / GB:.2f} GB")


if __name__ == "__main__":
    main()