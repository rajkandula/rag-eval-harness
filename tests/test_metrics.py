import math

from rageval.metrics import mrr_at_k, ndcg_at_k, paired_bootstrap, recall_at_k

RELEVANT = {"a": 1, "c": 1}


def test_recall_counts_hits_within_cutoff():
    assert recall_at_k(["a", "b", "c"], RELEVANT, 2) == 0.5
    assert recall_at_k(["a", "b", "c"], RELEVANT, 3) == 1.0


def test_mrr_uses_first_relevant_rank():
    assert mrr_at_k(["b", "c", "a"], RELEVANT, 10) == 0.5
    assert mrr_at_k(["b", "d"], RELEVANT, 10) == 0.0


def test_ndcg_perfect_and_partial_ranking():
    assert ndcg_at_k(["a", "c", "b"], RELEVANT, 10) == 1.0
    # Hits at ranks 1 and 3 vs ideal hits at ranks 1 and 2.
    expected = (1 + 1 / math.log2(4)) / (1 + 1 / math.log2(3))
    assert math.isclose(ndcg_at_k(["a", "b", "c"], RELEVANT, 10), expected)


def test_ndcg_rewards_putting_higher_grades_first():
    graded = {"x": 2, "y": 1}
    expected = (1 + 2 / math.log2(3)) / (2 + 1 / math.log2(3))
    assert math.isclose(ndcg_at_k(["y", "x"], graded, 10), expected)


def test_bootstrap_interval_excludes_zero_for_consistent_gain():
    mean, lo, hi = paired_bootstrap([0.2] * 50, [0.3] * 50)
    assert math.isclose(mean, 0.1)
    assert lo > 0 and hi > 0


def test_bootstrap_interval_spans_zero_for_noise():
    mean, lo, hi = paired_bootstrap([0.0, 1.0] * 25, [1.0, 0.0] * 25)
    assert lo < 0 < hi
