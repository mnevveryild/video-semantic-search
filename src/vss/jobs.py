"""Yüklenen videoları arka planda, sırayla işleme."""
import json
import logging
import multiprocessing
import threading
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

from vss.chunking import build_chunks
from vss.embedding import Embedder
from vss.store import ChunkStore

logger = logging.getLogger(__name__)


def _transcribe(video_path: Path, data_dir: Path) -> Path:
    # Whisper yalnızca alt işlemde yüklensin diye import burada.
    from vss.asr.whisper import WhisperTranscriber
    from vss.pipeline import transcribe_video

    return transcribe_video(
        video_path, WhisperTranscriber(), data_dir / "audio", data_dir / "transcripts"
    )


def transcribe_in_subprocess(video_path: Path, data_dir: Path) -> Path:
    """Alt işlem kapanınca Whisper'ın RAM'i ve VRAM'i tamamen boşalır."""
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=1, mp_context=context) as executor:
        return executor.submit(_transcribe, video_path, data_dir).result()


class JobRunner:
    """Tek GPU olduğu için aynı anda tek video işler, diğerleri sırada bekler."""

    def __init__(
        self,
        data_dir: Path,
        embedder: Embedder,
        store: ChunkStore,
        lock: threading.Lock,
        transcribe: Callable[[Path, Path], Path],
        describe: Callable[[dict, list[list[float]]], dict],
    ):
        self._data_dir = data_dir
        self._embedder = embedder
        self._store = store
        self._lock = lock
        self._transcribe = transcribe
        self._describe = describe
        self._jobs: dict[str, dict] = {}
        self._executor = ThreadPoolExecutor(max_workers=1)

    def is_active(self, video_id: str) -> bool:
        job = self._jobs.get(video_id)
        return job is not None and job["status"] not in ("done", "failed")

    def list(self) -> list[dict]:
        return [dict(job) for job in self._jobs.values()]

    def submit(self, video_path: Path) -> dict:
        job = {"video_id": video_path.stem, "status": "queued", "error": None}
        self._jobs[video_path.stem] = job
        self._executor.submit(self._run, video_path, job)
        return dict(job)

    def close(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)

    def _run(self, video_path: Path, job: dict) -> None:
        try:
            self._process(video_path, job)
            job["status"] = "done"
        except Exception as error:
            logger.exception("%s işlenemedi", video_path.name)
            job["error"] = str(error) or type(error).__name__
            job["status"] = "failed"

    def _process(self, video_path: Path, job: dict) -> None:
        job["status"] = "transcribing"
        transcript_path = self._transcribe(video_path, self._data_dir)
        transcript = json.loads(transcript_path.read_text(encoding="utf-8"))
        segments = transcript["segments"]
        if not segments:
            raise ValueError("Videoda konuşma bulunamadı")
        chunks = build_chunks(segments)
        with self._lock:
            segment_vectors = self._embedder.encode([s["text"] for s in segments])
            chunk_vectors = self._embedder.encode([c["text"] for c in chunks])

        job["status"] = "describing"
        metadata = self._describe(transcript, segment_vectors)

        # En sona bırakıldı: önceki adımlar başarısızsa yarım video görünmez.
        with self._lock:
            self._store.replace_video(video_path.name, chunks, chunk_vectors)
        output_path = self._data_dir / "metadata" / f"{video_path.stem}.json"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
        )
