from vss.chunking import build_chunks


def seg(start, end, text):
    return {"id": 0, "start": start, "end": end, "language": "tr", "text": text}


def test_empty_input_gives_no_chunks():
    assert build_chunks([]) == []


def test_short_segments_become_one_chunk():
    chunks = build_chunks([seg(0, 5, "a"), seg(5, 10, "b")], max_s=15)
    assert chunks == [
        {"id": 0, "start": 0, "end": 10, "language": "tr", "text": "a b"}
    ]


def test_consecutive_chunks_share_one_segment():
    segments = [seg(0, 5, "a"), seg(5, 10, "b"), seg(10, 15, "c"), seg(15, 20, "d")]
    chunks = build_chunks(segments, max_s=15)
    assert [c["text"] for c in chunks] == ["a b c", "c d"]
    assert (chunks[1]["start"], chunks[1]["end"]) == (10, 20)


def test_overlap_is_dropped_when_it_does_not_fit():
    chunks = build_chunks([seg(0, 10, "a"), seg(10, 20, "b")], max_s=15)
    assert [c["text"] for c in chunks] == ["a", "b"]


def test_single_long_segment_is_kept_whole():
    chunks = build_chunks([seg(0, 5, "a"), seg(5, 40, "uzun"), seg(40, 45, "b")], max_s=15)
    assert [c["text"] for c in chunks] == ["a", "uzun", "b"]
