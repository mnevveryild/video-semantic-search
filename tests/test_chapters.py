from vss.chapters import split_into_chapters

A, B = [1.0, 0.0], [0.0, 1.0]


def segments(count, length=10.0):
    return [{"start": i * length, "end": (i + 1) * length} for i in range(count)]


def test_empty_transcript_has_no_chapters():
    assert split_into_chapters([], []) == []


def test_short_video_is_one_chapter():
    video = segments(5)
    assert split_into_chapters(video, [A, A, B, B, B]) == [video]


def test_cut_is_placed_where_topic_changes():
    video = segments(10)
    chapters = split_into_chapters(video, [A] * 4 + [B] * 6)
    assert [len(chapter) for chapter in chapters] == [4, 6]


def test_chapters_cover_everything_in_order_within_limits():
    video = segments(360)
    vectors = [A if (i // 25) % 2 else B for i in range(360)]
    chapters = split_into_chapters(video, vectors)
    assert [s for chapter in chapters for s in chapter] == video
    lengths = [chapter[-1]["end"] - chapter[0]["start"] for chapter in chapters]
    assert max(lengths) <= 420 and min(lengths) >= 140


def test_single_long_segment_cannot_be_split():
    video = [{"start": 0.0, "end": 200.0}]
    assert split_into_chapters(video, [A]) == [video]
