"""Qwen3-ASR ile Whisper'ı aynı kayıtta karşılaştırır: süre, VRAM ve (referans varsa) WER/CER.

Kullanım:
    python compare_asr.py <video_veya_ses> [referans.txt] [whisper_dili]
Örnek:
    python compare_asr.py data/raw/turkce.mp3 data/eval/turkce_ref.txt turkish
"""
import gc
import json
import re
import sys
import time
from pathlib import Path

import jiwer
import torch

from vss.asr.qwen import QwenTranscriber
from vss.asr.whisper import WhisperTranscriber
from vss.pipeline import transcribe_video

OUT_ROOT = Path("data/transcripts/compare")


def normalize(text: str) -> str:
    """Türkçe'ye uygun küçük harfe çevirir, noktalamayı atar, boşlukları sadeleştirir."""
    text = text.replace("I", "ı").replace("İ", "i").lower()
    text = re.sub(r"[^\w\s]", " ", text)
    return " ".join(text.split())


def run(name, make_transcriber, video_path: Path, out_dir: Path, reference):
    """Bir modeli yükler, videoyu işler, süre/VRAM/hata oranını yazdırır, modeli bellekten atar."""
    torch.cuda.reset_peak_memory_stats()

    start = time.perf_counter()
    transcriber = make_transcriber()
    load_s = time.perf_counter() - start

    start = time.perf_counter()
    output_path = transcribe_video(video_path, transcriber, transcript_dir=out_dir)
    run_s = time.perf_counter() - start
    peak_gb = torch.cuda.max_memory_allocated() / 1024**3

    del transcriber
    gc.collect()
    torch.cuda.empty_cache()

    data = json.loads(output_path.read_text(encoding="utf-8"))
    hypothesis = normalize(" ".join(seg["text"] for seg in data["segments"]))

    line = (
        f"{name}: yükleme {load_s:.1f} sn, hat {run_s:.1f} sn, "
        f"RTF {run_s / data['duration_s']:.3f}, tepe VRAM {peak_gb:.2f} GB"
    )
    if reference:
        line += (
            f", WER {jiwer.wer(reference, hypothesis):.3f}"
            f", CER {jiwer.cer(reference, hypothesis):.3f}"
        )
    print(line)
    print(f"  çıktı: {output_path}")


def main() -> int:
    if len(sys.argv) < 2:
        print("Kullanım: python compare_asr.py <video_veya_ses> [referans.txt] [whisper_dili]")
        return 1
    video_path = Path(sys.argv[1])
    reference = None
    if len(sys.argv) > 2:
        reference = normalize(Path(sys.argv[2]).read_text(encoding="utf-8"))
    language = sys.argv[3] if len(sys.argv) > 3 else None

    run("Qwen3-ASR-0.6B", QwenTranscriber, video_path, OUT_ROOT / "qwen", reference)
    run(
        "Whisper-large-v3-turbo",
        lambda: WhisperTranscriber(language=language),
        video_path,
        OUT_ROOT / "whisper",
        reference,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
