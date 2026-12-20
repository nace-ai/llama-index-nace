"""Metrics for the benchmark: accuracy, ROC-AUC, ranking, cost per 1,000 decisions, percentiles."""

from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence


def accuracy(labels: Sequence[object], preds: Sequence[object]) -> float:
    """Fraction of predictions equal to their labels."""
    return sum(a == b for a, b in zip(labels, preds, strict=True)) / len(labels)


def balanced_accuracy(labels: Sequence[bool], preds: Sequence[bool]) -> float:
    """Mean of recall on positives and recall on negatives."""
    pos = [p for label, p in zip(labels, preds, strict=True) if label]
    neg = [not p for label, p in zip(labels, preds, strict=True) if not label]
    if not pos or not neg:
        return math.nan
    return (sum(pos) / len(pos) + sum(neg) / len(neg)) / 2


def roc_auc(labels: Sequence[bool], scores: Sequence[float]) -> float:
    """Area under the ROC curve (Mann-Whitney U, ties count half); NaN with one class."""
    pos = [s for label, s in zip(labels, scores, strict=True) if label]
    neg = [s for label, s in zip(labels, scores, strict=True) if not label]
    if not pos or not neg:
        return math.nan
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def usd_per_1k(
    usages: Sequence[tuple[int, int]], *, input_per_m: float, output_per_m: float
) -> float:
    """Dollars per 1,000 decisions from (input_tokens, output_tokens) per decision."""
    total = sum(i * input_per_m + o * output_per_m for i, o in usages) / 1e6
    return total / len(usages) * 1000


def percentile(values: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile, `q` in 0..100."""
    ordered = sorted(values)
    k = (len(ordered) - 1) * q / 100
    lo, hi = math.floor(k), math.ceil(k)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (k - lo)


def ndcg_at_k(ranked: Sequence[str], qrels: Mapping[str, int], k: int = 10) -> float:
    """nDCG@k with linear gains (the grade) and log2 discounts, as BEIR/pytrec_eval compute it.

    The ideal ranking is built from every judged relevant document in `qrels`, including ones
    the first stage never retrieved, so a reranker's ceiling is set by first-stage recall.
    """
    dcg = sum(qrels.get(d, 0) / math.log2(i + 2) for i, d in enumerate(ranked[:k]))
    ideal = sorted((g for g in qrels.values() if g > 0), reverse=True)[:k]
    idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal))
    return dcg / idcg if idcg else 0.0


def recall_at_k(ranked: Sequence[str], qrels: Mapping[str, int], k: int = 10) -> float:
    """Fraction of all judged relevant documents (grade > 0) that appear in the top k."""
    relevant = {d for d, g in qrels.items() if g > 0}
    if not relevant:
        return 0.0
    return len(relevant.intersection(ranked[:k])) / len(relevant)


def mrr_at_k(ranked: Sequence[str], qrels: Mapping[str, int], k: int = 10) -> float:
    """Reciprocal rank of the first relevant document in the top k, else 0."""
    for i, d in enumerate(ranked[:k]):
        if qrels.get(d, 0) > 0:
            return 1 / (i + 1)
    return 0.0


def paired_bootstrap(
    a: Sequence[float], b: Sequence[float], *, resamples: int = 10_000, seed: int = 0
) -> tuple[float, float, float]:
    """Mean of `a - b` over paired items and its 95% percentile bootstrap interval."""
    diffs = [x - y for x, y in zip(a, b, strict=True)]
    n = len(diffs)
    rng = random.Random(seed)
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(resamples))
    return sum(diffs) / n, percentile(means, 2.5), percentile(means, 97.5)


def threshold_precision_recall(
    scored: Sequence[tuple[float, bool]], threshold: float
) -> tuple[float, float, int]:
    """(precision, recall, kept) of "score >= threshold means relevant" over (score, label)."""
    kept = [label for score, label in scored if score >= threshold]
    positives = sum(label for _, label in scored)
    precision = sum(kept) / len(kept) if kept else math.nan
    recall = sum(kept) / positives if positives else math.nan
    return precision, recall, len(kept)
