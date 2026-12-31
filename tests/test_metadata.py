import pytest

from vss.metadata import (
    CHAPTER_PROMPT,
    MAX_TEXT_CHARS,
    ChapterText,
    ask,
    build_metadata,
    main_language,
)


def seg(start, end, language):
    return {"start": start, "end": end, "language": language, "text": "metin"}


def test_main_language_is_decided_by_duration_not_count():
    segments = [seg(0, 2, "en"), seg(2, 4, "en"), seg(4, 20, "tr")]
    assert main_language(segments) == "tr"


def test_empty_transcript_is_rejected():
    with pytest.raises(ValueError, match="konuşma yok"):
        build_metadata({"video": "v", "duration_s": 5, "segments": []}, [])


def test_too_long_text_is_rejected():
    with pytest.raises(ValueError, match="çok uzun"):
        ask(CHAPTER_PROMPT, "a" * (MAX_TEXT_CHARS + 1), "tr", ChapterText, "model")
