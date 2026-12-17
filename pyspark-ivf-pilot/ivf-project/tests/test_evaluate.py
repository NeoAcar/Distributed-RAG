import numpy as np

from ivf import evaluate


def test_recall_mrr_overlap():
    found = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
    relevant = [{2}, {4, 99}, set()]
    assert evaluate.recall_at_k(found, relevant, 3) == (1.0 + 0.5) / 2  # queries without labels are skipped
    assert evaluate.mrr_at_k(found, relevant, 3) == (1 / 2 + 1.0) / 2
    exact = np.array([[3, 2, 1], [6, 5, 4], [10, 11, 12]])
    assert evaluate.overlap_at_k(found, exact, 3) == (1.0 + 1.0 + 0.0) / 3


def test_recall_counts_only_the_first_k():
    found = np.array([[1, 2, 3, 4]])
    assert evaluate.recall_at_k(found, [{4}], 3) == 0.0
    assert evaluate.recall_at_k(found, [{4}], 4) == 1.0


def test_qrels_and_known_filter(tmp_path):
    p = tmp_path / "dev.tsv"
    p.write_text("query-id\tcorpus-id\tscore\n1\t10\t1\n1\t11\t1\n2\t12\t0\n", encoding="utf-8")
    q = evaluate.read_qrels(str(p))
    assert q == {"1": {"10", "11"}}
    assert evaluate.relevant_lists(["1", "2"], q, {"10"}) == [{10}, set()]
