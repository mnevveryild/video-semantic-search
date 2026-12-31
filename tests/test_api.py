import json

import pytest
from fastapi.testclient import TestClient

from vss.api import create_app
from vss.store import ChunkStore


class KeywordEmbedder:
    """Testlerde GPU modeli yerine geçer: 'çorap' bir yöne, diğer her şey öbür yöne."""

    def encode(self, texts):
        return [[1.0, 0.0] if "çorap" in text else [0.0, 1.0] for text in texts]


def chunk(i, text):
    return {"id": i, "start": i * 20.0, "end": i * 20.0 + 10, "language": "tr", "text": text}


@pytest.fixture
def client(tmp_path):
    embedder = KeywordEmbedder()
    store = ChunkStore(tmp_path / "qdrant")
    for name, texts in {"a.mp4": ["çorap", "ağaç"], "b.mp4": ["balon"]}.items():
        chunks = [chunk(i, text) for i, text in enumerate(texts)]
        store.replace_video(name, chunks, embedder.encode(texts))
    store.close()

    for folder in ("metadata", "raw"):
        (tmp_path / folder).mkdir()
    for name in ("a.mp4", "b.mp4"):
        metadata = {
            "video": name,
            "duration_s": 60.0,
            "language": "tr",
            "model": "m",
            "summary": "özet",
            "tags": ["x"],
            "topics": ["y"],
            "chapters": [{"start": 0.0, "end": 60.0, "title": "t", "description": "d"}],
        }
        path = tmp_path / "metadata" / f"{name[0]}.json"
        path.write_text(json.dumps(metadata), encoding="utf-8")
    (tmp_path / "raw" / "a.mp4").write_bytes(b"0123456789")
    (tmp_path / "gizli.json").write_text("{}", encoding="utf-8")

    with TestClient(create_app(tmp_path, embedder)) as client:
        yield client


def test_videos_are_listed(client):
    assert [video["id"] for video in client.get("/api/videos").json()] == ["a", "b"]


def test_video_detail_contains_chapters(client):
    assert client.get("/api/videos/a").json()["chapters"][0]["title"] == "t"


@pytest.mark.parametrize("video_id", ["yok", "..%2Fgizli", "..%5Cgizli"])
def test_unknown_or_malicious_id_gives_404(client, video_id):
    assert client.get(f"/api/videos/{video_id}").status_code == 404


def test_search_returns_best_moment_first(client):
    best = client.get("/api/search", params={"q": "çorap"}).json()[0]
    assert (best["video_id"], best["start"], best["text"]) == ("a", 0.0, "çorap")


def test_search_can_be_limited_to_one_video(client):
    results = client.get("/api/search", params={"q": "çorap", "video_id": "b"}).json()
    assert {result["video_id"] for result in results} == {"b"}


def test_empty_query_is_rejected(client):
    assert client.get("/api/search", params={"q": ""}).status_code == 422


def test_media_supports_seeking(client):
    response = client.get("/api/videos/a/media", headers={"Range": "bytes=2-4"})
    assert (response.status_code, response.content) == (206, b"234")


def test_missing_media_gives_404(client):
    assert client.get("/api/videos/b/media").status_code == 404
