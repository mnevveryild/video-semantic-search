"""Aramanın isabetini eval/queries.json üzerinde ölçer.

Kullanım: python evaluate_search.py [--rerank | --unique]
"""
import json
import sys
import time
from pathlib import Path

import torch

from vss.embedding import Embedder
from vss.rerank import Reranker
from vss.search import search_chunks
from vss.store import ChunkStore

QUERIES_PATH = Path("eval/queries.json")
LIMIT = 10
CANDIDATES = 20


def is_relevant(result: dict, item: dict) -> bool:
    """Sonuç doğru videodaysa ve doğru aralıklardan birinin ortasını içeriyorsa isabettir."""
    if result["video"] != item["video"]:
        return False
    return any(
        result["start"] <= (start + end) / 2 <= result["end"]
        for start, end in item["ranges"]
    )


def first_hit(results: list[dict], item: dict) -> int | None:
    """İlk doğru sonucun sırasını (1'den başlar) döndürür, yoksa None."""
    for rank, result in enumerate(results, start=1):
        if is_relevant(result, item):
            return rank
    return None


def main() -> int:
    use_reranker = "--rerank" in sys.argv[1:]
    unique = "--unique" in sys.argv[1:]
    if use_reranker and unique:
        print("--rerank ve --unique birlikte kullanılamaz")
        return 1
    items = json.loads(QUERIES_PATH.read_text(encoding="utf-8"))
    embedder = Embedder()
    reranker = Reranker() if use_reranker else None
    store = ChunkStore()
    ranks = []
    started = time.perf_counter()
    try:
        for item in items:
            if unique:
                results = search_chunks(item["query"], embedder, store, limit=LIMIT)
            else:
                vector = embedder.encode([item["query"]])[0]
                results = store.search(vector, limit=CANDIDATES if reranker else LIMIT)
                if reranker:
                    results = reranker.rerank(item["query"], results)[:LIMIT]
            ranks.append(first_hit(results, item))
    finally:
        store.close()
    elapsed_ms = (time.perf_counter() - started) * 1000 / len(items)

    for item, rank in zip(items, ranks, strict=True):
        print(f"{rank or '-':>3}  {item['query']}")
    total = len(items)
    for k in (1, 3, 5):
        hits = sum(1 for rank in ranks if rank and rank <= k)
        print(f"Hit@{k}: {hits}/{total}")
    print(f"MRR@{LIMIT}: {sum(1 / rank for rank in ranks if rank) / total:.3f}")
    mode = "reranker" if reranker else "çakışmasız" if unique else "temel"
    print(f"Mod: {mode}, soru başına {elapsed_ms:.0f} ms")
    print(f"Tepe VRAM: {torch.cuda.max_memory_allocated() / 1024**3:.2f} GB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
