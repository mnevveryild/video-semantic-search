"""Yerel LLM'leri aynı transkriptlerde karşılaştırır.

Kullanım: python compare_llm.py <transcript.json> [<transcript.json> ...]
"""
import json
import sys
from pathlib import Path

import httpx
from pydantic import ValidationError

from vss.metadata import (
    OLLAMA_URL,
    VIDEO_PROMPT,
    VideoMetadata,
    ask,
    join_text,
    main_language,
)

MODELS = ["qwen3:4b-instruct", "gemma4:e4b"]


def gpu_share(model: str) -> str:
    """Modelin ne kadarının GPU'da olduğunu söyler."""
    loaded = httpx.get(f"{OLLAMA_URL}/api/ps", timeout=10).json()["models"]
    for item in loaded:
        if item["name"] == model:
            return f"{item['size'] / 1024**3:.1f} GB, %{100 * item['size_vram'] / item['size']:.0f} GPU'da"
    return "bilinmiyor"


def main() -> int:
    if len(sys.argv) < 2:
        print("Kullanım: python compare_llm.py <transcript.json> [<transcript.json> ...]")
        return 1
    for model in MODELS:
        print(f"\n===== {model} =====")
        for path in sys.argv[1:]:
            transcript = json.loads(Path(path).read_text(encoding="utf-8"))
            print(f"\n--- {transcript['video']} ---")
            try:
                metadata, stats = ask(
                    VIDEO_PROMPT,
                    join_text(transcript["segments"]),
                    main_language(transcript["segments"]),
                    VideoMetadata,
                    model,
                )
            except ValidationError as error:
                print(f"GEÇERSİZ ÇIKTI: {error}")
                continue
            for event in metadata.events:
                print(f"  - {event}")
            print(f"Özet    : {metadata.summary}")
            print(f"Etiket  : {', '.join(metadata.tags)}")
            print(f"Konular : {', '.join(metadata.topics)}")
            work_s = (stats["total_duration"] - stats["load_duration"]) / 1e9
            speed = stats["eval_count"] / (stats["eval_duration"] / 1e9)
            print(f"Süre    : {work_s:.1f} sn, {speed:.0f} token/sn, girdi {stats['prompt_eval_count']} token")
        print(f"\nBellek  : {gpu_share(model)}")
        # Sıradaki modele yer açmak için bu modeli bellekten çıkar.
        httpx.post(f"{OLLAMA_URL}/api/generate", json={"model": model, "keep_alive": 0}, timeout=60)
    return 0


if __name__ == "__main__":
    sys.exit(main())
