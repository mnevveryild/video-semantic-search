"""Transkript kesitlerini arama için örtüşmeli parçalara birleştirme."""


def build_chunks(segments: list[dict], max_s: float = 15.0) -> list[dict]:
    """Art arda gelen kesitleri en fazla max_s saniyelik parçalara birleştirir.

    Her parça, süreye sığıyorsa bir öncekinin son kesitiyle başlar (örtüşme).
    Tek başına max_s'den uzun bir kesit bölünmez, kendi parçası olur.
    """
    groups = []
    current = []
    for segment in segments:
        if current and segment["end"] - current[0]["start"] > max_s:
            groups.append(current)
            current = current[-1:]
            if segment["end"] - current[0]["start"] > max_s:
                current = []
        current.append(segment)
    if current:
        groups.append(current)

    return [
        {
            "id": i,
            "start": group[0]["start"],
            "end": group[-1]["end"],
            "language": group[0]["language"],
            "text": " ".join(segment["text"] for segment in group),
        }
        for i, group in enumerate(groups)
    ]
