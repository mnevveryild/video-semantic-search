def merge_segments(
    segments: list[dict], max_chunk_s: float = 25.0, max_gap_s: float = 2.0
) -> list[dict]:
    """Birbirine yakın konuşma parçalarını en fazla max_chunk_s uzunlukta bölümlere birleştirir.

    Boşluk max_gap_s'den büyükse veya birleşince bölüm max_chunk_s'i aşacaksa
    yeni bölüm başlar. Girdi listesi değiştirilmez.
    """
    chunks: list[dict] = []
    for seg in segments:
        if chunks:
            current = chunks[-1]
            gap = seg["start"] - current["end"]
            new_length = seg["end"] - current["start"]
            if gap <= max_gap_s and new_length <= max_chunk_s:
                current["end"] = seg["end"]
                continue
        chunks.append({"start": seg["start"], "end": seg["end"]})
    return chunks