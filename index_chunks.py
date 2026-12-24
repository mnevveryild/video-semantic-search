"""Komut satırından kullanım: python index_chunks.py <chunks.json> [<chunks.json> ...]"""
import json
import sys
from pathlib import Path

from vss.embedding import Embedder
from vss.store import ChunkStore


def main() -> int:
    if len(sys.argv) < 2:
        print("Kullanım: python index_chunks.py <chunks.json> [<chunks.json> ...]")
        return 1
    embedder = Embedder()
    store = ChunkStore()
    try:
        for path in sys.argv[1:]:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            vectors = embedder.encode([chunk["text"] for chunk in data["chunks"]])
            store.replace_video(data["video"], data["chunks"], vectors)
            print(f"{data['video']}: {len(data['chunks'])} parça kaydedildi")
        print(f"Toplam: {store.count()} parça")
    finally:
        store.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
