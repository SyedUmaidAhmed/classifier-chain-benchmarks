"""Multi-label evaluation metrics used in Section 6.5 of the manuscript.

All functions take (y_true, y_pred) as dense numpy 0/1 arrays, except those
suffixed _scores which take real-valued scores instead of hard predictions.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    f1_score,
    hamming_loss,
    coverage_error,
    label_ranking_loss,
)


def to_dense(y):
    """Coerce sparse or list-of-lists to a dense numpy 2D array."""
    try:
        return y.toarray() if hasattr(y, "toarray") else np.asarray(y)
    except Exception:
        return np.asarray(y)


def hamming(y_true, y_pred):
    return float(hamming_loss(to_dense(y_true), to_dense(y_pred)))


def subset_accuracy(y_true, y_pred):
    yt, yp = to_dense(y_true), to_dense(y_pred)
    return float(np.mean(np.all(yt == yp, axis=1)))


def micro_f1(y_true, y_pred):
    return float(f1_score(to_dense(y_true), to_dense(y_pred),
                          average="micro", zero_division=0))


def macro_f1(y_true, y_pred):
    return float(f1_score(to_dense(y_true), to_dense(y_pred),
                          average="macro", zero_division=0))


def example_f1(y_true, y_pred):
    """Per-instance F1 averaged over instances (a.k.a. sample/example F1)."""
    yt, yp = to_dense(y_true), to_dense(y_pred)
    inter = (yt & yp).sum(axis=1)
    sums = yt.sum(axis=1) + yp.sum(axis=1)
    f1s = np.where(sums > 0, 2 * inter / np.maximum(sums, 1), 0.0)
    # Empty true and empty pred → score 1.0 (perfect)
    both_empty = (yt.sum(axis=1) == 0) & (yp.sum(axis=1) == 0)
    f1s = np.where(both_empty, 1.0, f1s)
    return float(np.mean(f1s))


def ranking_loss(y_true, y_scores):
    yt = to_dense(y_true)
    ys = to_dense(y_scores)
    # sklearn requires at least one positive and one negative per row
    valid = (yt.sum(axis=1) > 0) & (yt.sum(axis=1) < yt.shape[1])
    if valid.sum() == 0:
        return float("nan")
    return float(label_ranking_loss(yt[valid], ys[valid]))


def one_error(y_true, y_scores):
    """Fraction of instances whose top-1 ranked label is not in the true set."""
    yt, ys = to_dense(y_true), to_dense(y_scores)
    top = np.argmax(ys, axis=1)
    return float(np.mean(yt[np.arange(len(yt)), top] == 0))


def coverage(y_true, y_scores):
    """Average position (1-indexed) needed to cover all true labels."""
    yt, ys = to_dense(y_true), to_dense(y_scores)
    valid = yt.sum(axis=1) > 0
    if valid.sum() == 0:
        return float("nan")
    # sklearn's coverage_error returns 1-indexed coverage; subtract 1 for the
    # standard MLC convention (Tsoumakas, Zhang) where coverage is 0-indexed
    # over the per-instance ranked list. We report sklearn's value directly
    # for consistency with most modern CC papers.
    return float(coverage_error(yt[valid], ys[valid]))


METRIC_FNS = {
    "hamming_loss": hamming,
    "subset_accuracy": subset_accuracy,
    "micro_f1": micro_f1,
    "macro_f1": macro_f1,
    "example_f1": example_f1,
}

# Score-based metrics (need real-valued y_scores rather than hard predictions)
SCORE_METRIC_FNS = {
    "ranking_loss": ranking_loss,
    "one_error": one_error,
    "coverage": coverage,
}


def all_metrics(y_true, y_pred, y_scores=None):
    """Compute all metrics. Score-based metrics require y_scores; otherwise NaN."""
    out = {name: fn(y_true, y_pred) for name, fn in METRIC_FNS.items()}
    if y_scores is None:
        for name in SCORE_METRIC_FNS:
            out[name] = float("nan")
    else:
        for name, fn in SCORE_METRIC_FNS.items():
            try:
                out[name] = fn(y_true, y_scores)
            except Exception as e:  # pragma: no cover -- defensive
                out[name] = float("nan")
    return out
