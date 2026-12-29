from vss.search import drop_overlapping


def result(video, start, end):
    return {"video": video, "start": start, "end": end}


def test_empty_list_stays_empty():
    assert drop_overlapping([]) == []


def test_lower_ranked_overlapping_result_is_dropped():
    best, duplicate = result("v", 36.0, 50.0), result("v", 42.0, 54.0)
    assert drop_overlapping([best, duplicate]) == [best]


def test_touching_results_are_both_kept():
    results = [result("v", 0.0, 10.0), result("v", 10.0, 20.0)]
    assert drop_overlapping(results) == results


def test_same_time_in_different_videos_is_kept():
    results = [result("v", 0.0, 10.0), result("w", 0.0, 10.0)]
    assert drop_overlapping(results) == results


def test_order_is_preserved():
    results = [result("v", 40.0, 50.0), result("v", 0.0, 10.0)]
    assert drop_overlapping(results) == results
