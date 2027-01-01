"""Arama ve metadata için HTTP API.

Çalıştırma: python -m uvicorn vss.api:create_app --factory
"""
import asyncio
import json
import re
import threading
import unicodedata
from collections.abc import Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel

from vss.embedding import Embedder
from vss.jobs import JobRunner, transcribe_in_subprocess
from vss.metadata import build_metadata
from vss.search import search_chunks
from vss.store import ChunkStore

ALLOWED_EXTENSIONS = {".mp4", ".mkv", ".mov", ".webm", ".mp3", ".wav", ".m4a"}
MAX_UPLOAD_BYTES = 2 * 1024**3
COPY_BYTES = 1024**2


class Chapter(BaseModel):
    start: float
    end: float
    title: str
    description: str


class VideoSummary(BaseModel):
    id: str
    video: str
    duration_s: float
    language: str
    summary: str
    tags: list[str]


class VideoDetail(VideoSummary):
    topics: list[str]
    chapters: list[Chapter]


class SearchResult(BaseModel):
    video_id: str
    video: str
    start: float
    end: float
    text: str
    score: float
    relevant: bool


class Job(BaseModel):
    video_id: str
    status: Literal["queued", "transcribing", "describing", "done", "failed"]
    error: str | None


def make_video_id(filename: str) -> str:
    """Dosya adından güvenli bir kimlik üretir: yalnızca harf, rakam ve tire kalır."""
    name = unicodedata.normalize("NFC", re.split(r"[/\\]", filename)[-1])
    stem = Path(name).stem.replace("İ", "i").lower()
    return re.sub(r"[\W_]+", "-", stem).strip("-")[:80] or "video"


def ignore_client_disconnects(loop: asyncio.AbstractEventLoop, context: dict) -> None:
    """Videoda ileri sarınca tarayıcı eski bağlantıyı keser. Windows bunu hata sayar."""
    if not isinstance(context.get("exception"), ConnectionResetError):
        loop.default_exception_handler(context)


def create_app(
    data_dir: Path = Path("data"),
    embedder: Embedder | None = None,
    transcribe: Callable[[Path, Path], Path] = transcribe_in_subprocess,
    describe: Callable[[dict, list[list[float]]], dict] = build_metadata,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # Model ve veritabanı sunucu açılırken bir kez yüklenir, her istekte kullanılır.
        asyncio.get_running_loop().set_exception_handler(ignore_client_disconnects)
        app.state.embedder = embedder or Embedder()
        app.state.store = ChunkStore(data_dir / "qdrant")
        app.state.lock = threading.Lock()
        app.state.jobs = JobRunner(
            data_dir,
            app.state.embedder,
            app.state.store,
            app.state.lock,
            transcribe,
            describe,
        )
        yield
        app.state.jobs.close()
        app.state.store.close()

    app = FastAPI(title="Video Semantic Search", lifespan=lifespan)

    def load_videos() -> dict[str, dict]:
        """Metadata'sı olan videoları kimlikleriyle (dosya adı, uzantısız) döndürür."""
        return {
            path.stem: json.loads(path.read_text(encoding="utf-8"))
            for path in sorted((data_dir / "metadata").glob("*.json"))
        }

    def find_video(video_id: str) -> dict:
        # Kimlikten dosya yolu kurmuyoruz, yalnızca bilinen videolar arasında arıyoruz.
        # Böylece "../" gibi kimliklerle data klasörünün dışına çıkılamaz.
        video = load_videos().get(video_id)
        if video is None:
            raise HTTPException(404, "Video bulunamadı")
        return video

    @app.get("/api/videos")
    def list_videos() -> list[VideoSummary]:
        return [VideoSummary(id=key, **video) for key, video in load_videos().items()]

    @app.post("/api/videos", status_code=202)
    def upload_video(file: UploadFile) -> Job:
        filename = file.filename or ""
        extension = Path(filename).suffix.lower()
        if extension not in ALLOWED_EXTENSIONS:
            allowed = ", ".join(sorted(ALLOWED_EXTENSIONS))
            raise HTTPException(415, f"Desteklenmeyen dosya türü. Desteklenenler: {allowed}")
        video_id = make_video_id(filename)
        if video_id in load_videos() or app.state.jobs.is_active(video_id):
            raise HTTPException(409, f"'{video_id}' adlı bir video zaten var")

        path = data_dir / "raw" / f"{video_id}{extension}"
        path.parent.mkdir(parents=True, exist_ok=True)
        size = 0
        with path.open("wb") as target:
            while block := file.file.read(COPY_BYTES):
                size += len(block)
                if size > MAX_UPLOAD_BYTES:
                    break
                target.write(block)
        if size == 0 or size > MAX_UPLOAD_BYTES:
            path.unlink()
            raise HTTPException(413 if size else 422, "Dosya boş veya 2 GB'tan büyük")
        return Job(**app.state.jobs.submit(path))

    @app.get("/api/jobs")
    def list_jobs() -> list[Job]:
        return [Job(**job) for job in app.state.jobs.list()]

    @app.get("/api/videos/{video_id}")
    def get_video(video_id: str) -> VideoDetail:
        return VideoDetail(id=video_id, **find_video(video_id))

    @app.get("/api/videos/{video_id}/media")
    def get_media(video_id: str) -> FileResponse:
        path = data_dir / "raw" / find_video(video_id)["video"]
        if not path.is_file():
            raise HTTPException(404, "Video dosyası bulunamadı")
        return FileResponse(path)

    @app.get("/api/search")
    def search(
        q: Annotated[str, Query(min_length=2, max_length=300)],
        video_id: str | None = None,
        limit: Annotated[int, Query(ge=1, le=20)] = 5,
    ) -> list[SearchResult]:
        video = find_video(video_id)["video"] if video_id else None
        # GPU'daki modeli aynı anda tek istek kullansın.
        with app.state.lock:
            results = search_chunks(
                q, app.state.embedder, app.state.store, limit=limit, video=video
            )
        return [
            SearchResult(video_id=Path(result["video"]).stem, **result)
            for result in results
        ]

    return app
