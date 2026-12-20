"""Tests for the benchmark metrics."""

import math

import pytest

from benchmark.metrics import (
    balanced_accuracy,
    mrr_at_k,
    ndcg_at_k,
    paired_bootstrap,
    percentile,
    recall_at_k,
    roc_auc,
    threshold_precision_recall,
    usd_per_1k,
)
from benchmark.rerank import complete_ranking


def test_balanced_accuracy() -> None:
    # 4 positives (3 right), 2 negatives (1 right): (0.75 + 0.5) / 2
    labels = [True, True, True, True, False, False]
    preds = [True, True, True, False, False, True]
    assert balanced_accuracy(labels, preds) == pytest.approx(0.625)


def test_roc_auc_from_probabilities() -> None:
    assert roc_auc([True, True, False, False], [0.9, 0.8, 0.3, 0.1]) == 1.0
    assert roc_auc([True, True, False, False], [0.1, 0.2, 0.8, 0.9]) == 0.0
    # ties count half
    assert roc_auc([True, False], [0.5, 0.5]) == 0.5
    assert roc_auc([True, False, True, False], [0.9, 0.8, 0.75, 0.7]) == pytest.approx(0.75)
    assert math.isnan(roc_auc([True, True], [0.1, 0.2]))


def test_usd_per_1k_from_usage() -> None:
    # 1000 decisions, each 2000 input and 100 output tokens at $2 / $10 per 1M
    usages = [(2000, 100)] * 4
    got = usd_per_1k(usages, input_per_m=2.0, output_per_m=10.0)
    assert got == pytest.approx((4 * 2000 * 2.0 + 4 * 100 * 10.0) / 1e6 / 4 * 1000)


def test_percentiles() -> None:
    values = list(range(1, 101))
    assert percentile(values, 50) == pytest.approx(50.5)
    assert percentile(values, 95) == pytest.approx(95.05)
    assert percentile([7.0], 95) == 7.0


def test_ndcg_at_k_graded_and_ideal_from_all_qrels() -> None:
    qrels = {"a": 2, "b": 1}
    assert ndcg_at_k(["a", "b", "c"], qrels) == pytest.approx(1.0)
    # b first, a second: (1/log2(2) + 2/log2(3)) / (2/log2(2) + 1/log2(3))
    want = (1 + 2 / math.log2(3)) / (2 + 1 / math.log2(3))
    assert ndcg_at_k(["b", "a"], qrels) == pytest.approx(want)
    # a relevant doc the first stage never retrieved still counts in the ideal
    assert ndcg_at_k(["a"], {"a": 1, "z": 1}) == pytest.approx(1 / (1 + 1 / math.log2(3)))
    # cut at k
    assert ndcg_at_k(["x", "a"], {"a": 1}, k=1) == 0.0
    assert ndcg_at_k(["x"], {}) == 0.0


def test_recall_and_mrr_at_k() -> None:
    qrels = {"a": 1, "b": 1, "c": 1, "d": 1}
    assert recall_at_k(["x", "a", "b"], qrels, k=2) == pytest.approx(0.25)
    assert mrr_at_k(["x", "y", "b"], qrels) == pytest.approx(1 / 3)
    assert mrr_at_k(["x", "y", "b"], qrels, k=2) == 0.0


def test_paired_bootstrap_interval() -> None:
    diff, lo, hi = paired_bootstrap([1.0] * 50, [0.0] * 50, resamples=200)
    assert (diff, lo, hi) == (1.0, 1.0, 1.0)
    a = [1.0, 0.0] * 50
    b = [0.0] * 100
    diff, lo, hi = paired_bootstrap(a, b, resamples=2000, seed=1)
    assert diff == pytest.approx(0.5)
    assert 0.35 < lo < 0.5 < hi < 0.65


def test_threshold_precision_recall() -> None:
    scored = [(0.9, True), (0.6, False), (0.4, True), (0.1, False)]
    assert threshold_precision_recall(scored, 0.5) == (0.5, 0.5, 2)
    precision, recall, kept = threshold_precision_recall(scored, 0.95)
    assert math.isnan(precision)
    assert (recall, kept) == (0.0, 0)


def test_complete_ranking_puts_unpicked_after_picked_in_candidate_order() -> None:
    candidates = ["a", "b", "c", "d"]
    assert complete_ranking(["c", "a", "c", "zz"], candidates) == ["c", "a", "b", "d"]
    assert complete_ranking([], candidates) == candidates
