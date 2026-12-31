import json
import time

import pytest
from fastapi.testclient import TestClient

from vss.api import create_app, make_video_id
from vss.store import ChunkStore


class KeywordEmbedder:
    """Testlerde GPU modeli yerine geçer: 'çorap' bir yöne, diğer her şey öbür yöne."""

    def encode(self, texts):
        return [[1.0, 0.0] if "çorap" in text else [0.0, 1.0] for text in texts]


def chunk(i, text):
    return {"id": i, "start": i * 20.0, "end": i * 20.0 + 10, "language": "tr", "text": text}


def fake_transcribe(video_path, data_dir):
    if video_path.read_bytes() == b"bozuk":
        raise RuntimeError("ses okunamadı")
    path = data_dir / f"{video_path.stem}-transcript.json"
    segment = {"id": 0, "start": 5.0, "end": 9.0, "language": "tr", "text": "çorap"}
    transcript = {"video": video_path.name, "duration_s": 9.0, "segments": [segment]}
    path.write_text(json.dumps(transcript), encoding="utf-8")
    return path


def fake_describe(transcript, vectors):
    return {
        "video": transcript["video"],
        "duration_s": transcript["duration_s"],
        "language": "tr",
        "summary": "özet",
        "tags": [],
        "topics": [],
        "chapters": [],
    }


def upload(client, name, content=b"veri"):
    return client.post("/api/videos", files={"file": (name, content)})


def wait_for_job(client, video_id):
    for _ in range(100):
        job = next(j for j in client.get("/api/jobs").json() if j["video_id"] == video_id)
        if job["status"] in ("done", "failed"):
            return job
        time.sleep(0.05)
    raise TimeoutError(video_id)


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

    with TestClient(create_app(tmp_path, embedder, fake_transcribe, fake_describe)) as client:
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


def test_uploaded_video_becomes_searchable(client):
    response = upload(client, "Yeni Video.mp4")
    assert (response.status_code, response.json()["video_id"]) == (202, "yeni-video")
    assert wait_for_job(client, "yeni-video")["status"] == "done"
    results = client.get("/api/search", params={"q": "çorap", "video_id": "yeni-video"})
    assert results.json()[0]["start"] == 5.0


def test_failed_job_reports_error_and_can_be_retried(client):
    upload(client, "c.mp4", b"bozuk")
    job = wait_for_job(client, "c")
    assert (job["status"], job["error"]) == ("failed", "ses okunamadı")
    assert client.get("/api/videos/c").status_code == 404
    assert upload(client, "c.mp4").status_code == 202


def test_bad_uploads_are_rejected(client):
    assert upload(client, "virus.exe").status_code == 415
    assert upload(client, "a.mp4").status_code == 409
    assert upload(client, "bos.mp4", b"").status_code == 422


@pytest.mark.parametrize(
    ("filename", "expected"),
    [
        ("İstanbul Işık.mp4", "istanbul-işık"),
        ("../../gizli.mp4", "gizli"),
        ("C:\\x\\ders_1.mp4", "ders-1"),
        ("???.mp4", "video"),
    ],
)
def test_video_id_is_safe(filename, expected):
    assert make_video_id(filename) == expected
