from vss.search import drop_overlapping, mark_relevant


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


def relevance(*scores):
    results = [{"score": score} for score in scores]
    return [r["relevant"] for r in mark_relevant(results, min_score=0.45, min_ratio=0.9)]


def test_results_far_from_the_best_are_not_relevant():
    assert relevance(0.70, 0.65, 0.50) == [True, True, False]


def test_nothing_is_relevant_when_the_best_score_is_low():
    assert relevance(0.38, 0.37) == [False, False]


def test_no_results_stay_empty():
    assert mark_relevant([]) == []
