"""Komut satırından kullanım: python scripts/transcribe.py <video_yolu>"""
import sys
from pathlib import Path

from vss.asr.qwen import QwenTranscriber
from vss.pipeline import transcribe_video


def main() -> int:
    if len(sys.argv) < 2:
        print("Kullanım: python scripts/transcribe.py <video_yolu>")
        return 1
    video_path = Path(sys.argv[1])
    transcriber = QwenTranscriber()
    output_path = transcribe_video(video_path, transcriber)
    print(f"Transkript yazıldı: {output_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())