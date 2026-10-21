"""Ranking metrics over one query. `ranked` is doc ids best-first; `relevant` maps doc id -> graded relevance.

nDCG uses linear gain (rel / log2(rank + 1)), matching trec_eval and the BEIR leaderboard.
"""

from __future__ import annotations

import math

import numpy as np


def recall_at_k(ranked: list[str], relevant: dict[str, int], k: int) -> float:
    n_relevant = sum(1 for r in relevant.values() if r > 0)
    hits = sum(1 for d in ranked[:k] if relevant.get(d, 0) > 0)
    return hits / n_relevant if n_relevant else 0.0


def mrr_at_k(ranked: list[str], relevant: dict[str, int], k: int) -> float:
    for rank, d in enumerate(ranked[:k], start=1):
        if relevant.get(d, 0) > 0:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(ranked: list[str], relevant: dict[str, int], k: int) -> float:
    dcg = sum(relevant.get(d, 0) / math.log2(rank + 1) for rank, d in enumerate(ranked[:k], start=1))
    ideal = sorted(relevant.values(), reverse=True)[:k]
    idcg = sum(r / math.log2(rank + 1) for rank, r in enumerate(ideal, start=1))
    return dcg / idcg if idcg else 0.0


def paired_bootstrap(
    baseline: list[float], candidate: list[float], n_resamples: int = 10_000, seed: int = 0
) -> tuple[float, float, float]:
    """Mean per-query difference (candidate - baseline) with a 95% bootstrap confidence interval.

    If the interval excludes 0, the gain is unlikely to be noise from which queries happen to be in the test set.
    """
    diff = np.asarray(candidate) - np.asarray(baseline)
    rng = np.random.default_rng(seed)
    resampled = diff[rng.integers(0, len(diff), size=(n_resamples, len(diff)))].mean(axis=1)
    lo, hi = np.percentile(resampled, [2.5, 97.5])
    return float(diff.mean()), float(lo), float(hi)
