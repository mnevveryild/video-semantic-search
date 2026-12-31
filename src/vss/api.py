"""Arama ve metadata için HTTP API.

Çalıştırma: python -m uvicorn vss.api:create_app --factory
"""
import json
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel

from vss.embedding import Embedder
from vss.search import search_chunks
from vss.store import ChunkStore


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


def create_app(data_dir: Path = Path("data"), embedder: Embedder | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # Model ve veritabanı sunucu açılırken bir kez yüklenir, her istekte kullanılır.
        app.state.embedder = embedder or Embedder()
        app.state.store = ChunkStore(data_dir / "qdrant")
        app.state.lock = threading.Lock()
        yield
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
