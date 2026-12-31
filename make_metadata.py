"""Komut satırından kullanım: python make_metadata.py <transcript.json> [ollama_modeli]"""
import json
import multiprocessing
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from vss.metadata import DEFAULT_MODEL, build_metadata

METADATA_DIR = Path("data/metadata")


def embed(texts: list[str]) -> list[list[float]]:
    # PyTorch yalnızca alt işlemde yüklensin diye import burada.
    from vss.embedding import Embedder

    return Embedder().encode(texts)


def embed_in_subprocess(texts: list[str]) -> list[list[float]]:
    """Alt işlem kapanınca PyTorch'un RAM'i ve VRAM'i LLM'e tamamen boşalır."""
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=1, mp_context=context) as executor:
        return executor.submit(embed, texts).result()


def main() -> int:
    if len(sys.argv) not in (2, 3):
        print("Kullanım: python make_metadata.py <transcript.json> [ollama_modeli]")
        return 1
    transcript_path = Path(sys.argv[1])
    transcript = json.loads(transcript_path.read_text(encoding="utf-8"))

    vectors = embed_in_subprocess([segment["text"] for segment in transcript["segments"]])
    model = sys.argv[2] if len(sys.argv) == 3 else DEFAULT_MODEL
    started = time.perf_counter()
    metadata = build_metadata(transcript, vectors, model)
    elapsed = time.perf_counter() - started
    METADATA_DIR.mkdir(parents=True, exist_ok=True)
    output_path = METADATA_DIR / transcript_path.name
    output_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"Özet    : {metadata['summary']}")
    print(f"Etiket  : {', '.join(metadata['tags'])}")
    print(f"Konular : {', '.join(metadata['topics'])}")
    for chapter in metadata["chapters"]:
        minutes, seconds = divmod(int(chapter["start"]), 60)
        print(f"  {minutes:02d}:{seconds:02d}  {chapter['title']} - {chapter['description']}")
    print(f"Model   : {model}, LLM süresi {elapsed:.0f} sn")
    print(f"Yazıldı: {output_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
