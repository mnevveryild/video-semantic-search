from vss.audio.segmenting import merge_segments


def seg(start, end):
    return {"start": start, "end": end}


def test_empty_input_returns_empty_list():
    assert merge_segments([]) == []


def test_close_segments_are_merged():
    segments = [seg(0.0, 2.0), seg(2.5, 5.0), seg(5.4, 8.0)]
    assert merge_segments(segments) == [seg(0.0, 8.0)]


def test_large_gap_starts_new_chunk():
    segments = [seg(0.0, 2.0), seg(10.0, 12.0)]
    assert merge_segments(segments, max_gap_s=2.0) == [seg(0.0, 2.0), seg(10.0, 12.0)]


def test_max_chunk_length_is_respected():
    segments = [seg(0.0, 10.0), seg(10.5, 20.0), seg(20.5, 30.0)]
    assert merge_segments(segments, max_chunk_s=25.0) == [seg(0.0, 20.0), seg(20.5, 30.0)]


def test_single_long_segment_is_kept():
    assert merge_segments([seg(0.0, 40.0)], max_chunk_s=25.0) == [seg(0.0, 40.0)]


def test_input_is_not_modified():
    segments = [seg(0.0, 2.0), seg(2.5, 5.0)]
    merge_segments(segments)
    assert segments == [seg(0.0, 2.0), seg(2.5, 5.0)]