import numpy as np

from ivf.compare_encoders import paired_interval, per_query


def test_per_query_scores_and_skips_unlabelled_queries():
    found = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
    rec, rr = per_query(found, [{2}, {9, 4}, set()], k=3)
    assert rec.tolist() == [1.0, 0.5] and rr.tolist() == [0.5, 1.0]


def test_paired_interval_contains_the_true_difference():
    rng = np.random.default_rng(0)
    a = rng.random(400)
    mean, lo, hi = paired_interval(a, a + 0.1, resamples=500)
    assert abs(mean - 0.1) < 1e-9 and lo <= mean <= hi
    mean, lo, hi = paired_interval(a, a, resamples=500)
    assert mean == lo == hi == 0.0
