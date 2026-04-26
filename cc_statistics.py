"""Friedman + post-hoc Nemenyi statistical tests + critical-difference diagram.

Reads results/raw.csv and produces:
  - results/friedman.csv     : per-metric Friedman test statistics + p-values
  - results/nemenyi_<metric>.csv : pairwise Nemenyi p-values per metric
  - results/cd_<metric>.png  : critical-difference diagram per metric

Implements the standard Demšar (2006) protocol.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import scikit_posthocs as sp
from scipy.stats import friedmanchisquare
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"

METRICS_LOWER_BETTER = ["hamming_loss", "ranking_loss", "one_error", "coverage"]
METRICS_HIGHER_BETTER = ["subset_accuracy", "micro_f1", "macro_f1", "example_f1"]


def per_dataset_means(raw: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Return a DataFrame with index=dataset, columns=method, values=mean over (seed, fold)."""
    return raw.groupby(["dataset", "method"])[metric].mean().unstack("method")


def ranks_for_metric(means: pd.DataFrame, lower_is_better: bool) -> pd.DataFrame:
    """Per-dataset ranks (1=best).

    Strategy: prefer keeping all methods. Datasets where a majority of
    methods have no data are dropped first; remaining NaN cells are then
    handled by dropping the smallest set of methods needed to leave a
    complete matrix.
    """
    min_method_coverage = 0.7
    keep_rows = means.notna().mean(axis=1) >= min_method_coverage
    common = means.loc[keep_rows].copy()
    while common.isna().any().any():
        worst_method = common.isna().sum().idxmax()
        if common.isna().sum()[worst_method] == 0:
            break
        common = common.drop(columns=[worst_method])
    if lower_is_better:
        ranks = common.rank(axis=1, method="average")
    else:
        ranks = (-common).rank(axis=1, method="average")
    return ranks


def cd_diagram(method_ranks: pd.Series, n_datasets: int, alpha: float = 0.05,
               title: str = "Critical-difference diagram", out_path: Path | None = None):
    """Demšar-style CD diagram. method_ranks: average rank per method."""
    methods = method_ranks.index.tolist()
    avg_ranks = method_ranks.values
    k = len(methods)
    # Critical Difference (Nemenyi):  q_alpha * sqrt( k(k+1)/(6N) )
    q_table = {(0.05, 2): 1.960, (0.05, 3): 2.343, (0.05, 4): 2.569,
               (0.05, 5): 2.728, (0.05, 6): 2.850, (0.05, 7): 2.949,
               (0.05, 8): 3.031, (0.05, 9): 3.102, (0.05, 10): 3.164,
               (0.05, 11): 3.219, (0.05, 12): 3.268, (0.05, 13): 3.313,
               (0.05, 14): 3.354}
    q = q_table.get((alpha, k), 3.354)
    cd = q * np.sqrt(k * (k + 1) / (6.0 * n_datasets))

    order = np.argsort(avg_ranks)
    methods_sorted = [methods[i] for i in order]
    ranks_sorted = avg_ranks[order]

    width = 8
    height = 1.6 + 0.25 * k
    fig, ax = plt.subplots(figsize=(width, height))
    ax.set_xlim(1, k)
    ax.set_ylim(0, k + 1)
    ax.set_yticks([])
    ax.set_xticks(np.arange(1, k + 1))
    ax.set_xlabel(f"Average rank (lower is better)  |  CD = {cd:.3f} at α={alpha}")
    ax.set_title(title)
    # CD bar at top
    ax.plot([1, 1 + cd], [k + 0.7, k + 0.7], "k-", lw=2)
    ax.plot([1, 1], [k + 0.6, k + 0.8], "k-", lw=2)
    ax.plot([1 + cd, 1 + cd], [k + 0.6, k + 0.8], "k-", lw=2)
    ax.text((1 + (1 + cd)) / 2.0, k + 0.85, f"CD={cd:.2f}", ha="center", fontsize=8)

    for i, (m, r) in enumerate(zip(methods_sorted, ranks_sorted)):
        y = k - i
        ax.plot(r, y, "ko", markersize=5)
        # Place name to side closest to plot edge
        if r <= (1 + k) / 2:
            ax.plot([r, 1.0], [y, y], "k-", lw=0.7)
            ax.text(0.95, y, f"{m}", ha="right", va="center", fontsize=9)
        else:
            ax.plot([r, k * 1.0], [y, y], "k-", lw=0.7)
            ax.text(k + 0.05, y, f"{m}", ha="left", va="center", fontsize=9)

    if out_path is not None:
        fig.tight_layout()
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
    return fig


def main():
    # Load merged data (created by aggregate.py)
    combined = RESULTS / "raw_combined.csv"
    raw = pd.read_csv(combined if combined.exists() else (RESULTS / "raw.csv"))
    metrics = [m for m in (METRICS_LOWER_BETTER + METRICS_HIGHER_BETTER)
               if m in raw.columns]

    rows = []
    for metric in metrics:
        means = per_dataset_means(raw, metric)
        # Drop datasets where most methods have no data (e.g., partial bibtex run)
        keep_rows = means.notna().mean(axis=1) >= 0.7
        means = means.loc[keep_rows]
        # Then drop the methods with the most missing values until full
        while means.isna().any().any():
            worst = means.isna().sum().idxmax()
            if means.isna().sum()[worst] == 0:
                break
            means = means.drop(columns=[worst])
        if means.shape[1] < 2 or means.shape[0] < 2:
            continue
        # Friedman test on the per-dataset method means
        chi2, p = friedmanchisquare(*[means[col].values for col in means.columns])
        rows.append({
            "metric": metric,
            "chi2": chi2,
            "p_value": p,
            "n_datasets": means.shape[0],
            "n_methods": means.shape[1],
        })
        # Nemenyi pairwise
        nemenyi = sp.posthoc_nemenyi_friedman(means.values)
        nemenyi.index = means.columns
        nemenyi.columns = means.columns
        nemenyi.to_csv(RESULTS / f"nemenyi_{metric}.csv")
        # Critical-difference diagram
        lower = metric in METRICS_LOWER_BETTER
        ranks = ranks_for_metric(means, lower)
        avg = ranks.mean(axis=0).sort_values()
        cd_diagram(avg, ranks.shape[0],
                   title=f"CD diagram — {metric} ({'lower' if lower else 'higher'} is better)",
                   out_path=RESULTS / f"cd_{metric}.png")
        print(f"{metric}: chi2={chi2:.2f} p={p:.4g} N={means.shape[0]} k={means.shape[1]}; "
              f"avg ranks: {dict(avg.round(2))}")

    pd.DataFrame(rows).to_csv(RESULTS / "friedman.csv", index=False)
    print(f"\nwrote {RESULTS / 'friedman.csv'} with {len(rows)} metric tests")


if __name__ == "__main__":
    main()
