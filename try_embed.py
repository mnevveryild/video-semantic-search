"""bge-m3 denemesi: soruları parçalarla karşılaştırıp en yakın 3 parçayı yazdırır.

Kullanım: python try_embed.py <chunks.json> [<chunks.json> ...]
"""
import json
import sys
import time
from pathlib import Path

import torch
from sentence_transformers import SentenceTransformer

QUERIES = [
    "çocuğun parası var mıydı",
    "balon neden ağaçta kaldı",
    "pencereye asılan çorap",
    "why was the tree cut down",
    "a child climbing a tree to get balloons",
    "araba motoru nasıl tamir edilir",
]


def main() -> int:
    if len(sys.argv) < 2:
        print("Kullanım: python try_embed.py <chunks.json> [<chunks.json> ...]")
        return 1
    chunks = []
    for path in sys.argv[1:]:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        chunks += [{**chunk, "video": data["video"]} for chunk in data["chunks"]]

    model = SentenceTransformer(
        "BAAI/bge-m3", device="cuda:0", model_kwargs={"dtype": torch.float16}
    )
    started = time.perf_counter()
    chunk_vectors = model.encode(
        [chunk["text"] for chunk in chunks],
        normalize_embeddings=True,
        convert_to_tensor=True,
    )
    elapsed = time.perf_counter() - started
    query_vectors = model.encode(
        QUERIES, normalize_embeddings=True, convert_to_tensor=True
    )

    # Vektörler 1 uzunluğunda olduğu için iç çarpım = kosinüs benzerliği.
    scores = query_vectors @ chunk_vectors.T
    for query, row in zip(QUERIES, scores):
        print(f"\nSORU: {query}")
        top = row.topk(min(3, len(chunks)))
        for score, index in zip(top.values.tolist(), top.indices.tolist()):
            chunk = chunks[index]
            print(
                f"  {score:.3f}  {chunk['video']} [{chunk['start']:6.2f}] {chunk['text'][:90]}"
            )

    print(f"\n{len(chunks)} parça, vektör boyutu {chunk_vectors.shape[1]}, {elapsed:.2f} sn")
    print(f"Tepe VRAM {torch.cuda.max_memory_allocated() / 1024**3:.2f} GB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
