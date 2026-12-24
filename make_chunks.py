"""Komut satırından kullanım: python make_chunks.py <transcript.json>"""
import json
import sys
from pathlib import Path

from vss.chunking import build_chunks

CHUNK_DIR = Path("data/chunks")


def main() -> int:
    if len(sys.argv) != 2:
        print("Kullanım: python make_chunks.py <transcript.json>")
        return 1
    transcript_path = Path(sys.argv[1])
    transcript = json.loads(transcript_path.read_text(encoding="utf-8"))
    chunks = build_chunks(transcript["segments"])

    CHUNK_DIR.mkdir(parents=True, exist_ok=True)
    output_path = CHUNK_DIR / transcript_path.name
    output_path.write_text(
        json.dumps(
            {"video": transcript["video"], "chunks": chunks},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    for chunk in chunks:
        print(f"[{chunk['start']:6.2f} - {chunk['end']:6.2f}] {chunk['text']}")
    print(f"{len(transcript['segments'])} kesit -> {len(chunks)} parça: {output_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
