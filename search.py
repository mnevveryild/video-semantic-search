"""Komut satırından kullanım: python search.py "<soru>" """
import sys

from vss.embedding import Embedder
from vss.search import search_chunks
from vss.store import ChunkStore


def main() -> int:
    if len(sys.argv) != 2:
        print('Kullanım: python search.py "<soru>"')
        return 1
    store = ChunkStore()
    try:
        results = search_chunks(sys.argv[1], Embedder(), store)
    finally:
        store.close()
    if not results:
        print("Kayıtlı parça yok. Önce index_chunks.py çalıştır.")
        return 1
    for result in results:
        minutes, seconds = divmod(int(result["start"]), 60)
        print(f"{result['score']:.3f}  {result['video']} {minutes:02d}:{seconds:02d}  {result['text']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
