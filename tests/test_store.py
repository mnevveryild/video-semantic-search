import pytest

from vss.store import ChunkStore


def chunk(i, text):
    return {"id": i, "start": i * 10.0, "end": i * 10.0 + 9, "language": "tr", "text": text}


@pytest.fixture
def store(tmp_path):
    store = ChunkStore(tmp_path / "qdrant")
    yield store
    store.close()


def test_search_on_empty_store_returns_nothing(store):
    assert store.search([1.0, 0.0]) == []
    assert store.count() == 0


def test_search_returns_closest_first_with_payload(store):
    store.replace_video("v.mp4", [chunk(0, "a"), chunk(1, "b")], [[1.0, 0.0], [0.0, 1.0]])
    results = store.search([0.1, 0.9])
    assert [r["text"] for r in results] == ["b", "a"]
    assert (results[0]["video"], results[0]["start"]) == ("v.mp4", 10.0)


def test_reindexing_removes_old_chunks_of_that_video_only(store):
    store.replace_video("v.mp4", [chunk(0, "a"), chunk(1, "b")], [[1.0, 0.0], [0.0, 1.0]])
    store.replace_video("w.mp4", [chunk(0, "w")], [[1.0, 0.0]])
    store.replace_video("v.mp4", [chunk(0, "yeni")], [[1.0, 0.0]])
    assert sorted(r["text"] for r in store.search([1.0, 0.0])) == ["w", "yeni"]


def test_search_can_be_limited_to_one_video(store):
    store.replace_video("v.mp4", [chunk(0, "a")], [[1.0, 0.0]])
    store.replace_video("w.mp4", [chunk(0, "w")], [[0.5, 0.5]])
    assert [r["text"] for r in store.search([1.0, 0.0], video="w.mp4")] == ["w"]


def test_data_survives_reopening(tmp_path):
    first = ChunkStore(tmp_path / "qdrant")
    first.replace_video("v.mp4", [chunk(0, "a")], [[1.0, 0.0]])
    first.close()
    second = ChunkStore(tmp_path / "qdrant")
    assert second.count() == 1
    second.close()
