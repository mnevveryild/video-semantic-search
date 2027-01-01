"""Alaka eşiğini ölçer: doğru sonuçları koruyup alakasızları eleyen ayarı aratır.

Kullanım (API açıkken): python calibrate_threshold.py
"""
import json
import sys
from pathlib import Path

import httpx

from evaluate_search import QUERIES_PATH, is_relevant
from vss.search import MIN_RATIO, MIN_SCORE, mark_relevant

NEGATIVES_PATH = Path("eval/negatives.json")
SEARCH_URL = "http://127.0.0.1:8000/api/search"


def fetch(query: str) -> list[dict]:
    response = httpx.get(SEARCH_URL, params={"q": query}, timeout=30)
    response.raise_for_status()
    return response.json()


def main() -> int:
    items = json.loads(QUERIES_PATH.read_text(encoding="utf-8"))
    negatives = json.loads(NEGATIVES_PATH.read_text(encoding="utf-8"))
    try:
        answers = [(item, fetch(item["query"])) for item in items]
        unrelated = [(query, fetch(query)) for query in negatives]
    except httpx.HTTPError as error:
        print(f"API'ye ulaşılamadı: {error}")
        return 1

    print("Cevabı olan sorular (* = doğru an)")
    for item, results in answers:
        scores = " ".join(
            f"{result['score']:.3f}{'*' if is_relevant(result, item) else ' '}"
            for result in results
        )
        print(f"  {scores}  {item['query']}")
    print("Cevabı olmayan sorular")
    for query, results in unrelated:
        print(f"  {' '.join(f'{r['score']:.3f} ' for r in results)}  {query}")

    print("\n skor  oran  doğru korunan  ort. sonuç  alakasızda boş")
    for min_score in (0.40, 0.45, 0.50):
        for min_ratio in (0.80, 0.85, 0.88, 0.90, 0.95):
            kept = [
                (item, [r for r in mark_relevant(results, min_score, min_ratio) if r["relevant"]])
                for item, results in answers
            ]
            hits = sum(any(is_relevant(r, item) for r in results) for item, results in kept)
            average = sum(len(results) for _, results in kept) / len(kept)
            empty = sum(
                not any(r["relevant"] for r in mark_relevant(results, min_score, min_ratio))
                for _, results in unrelated
            )
            current = "  <- şimdiki" if (min_score, min_ratio) == (MIN_SCORE, MIN_RATIO) else ""
            print(
                f"  {min_score:.2f}  {min_ratio:.2f}  {hits:>6}/{len(items)}"
                f"  {average:>10.1f}  {empty:>10}/{len(negatives)}{current}"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
