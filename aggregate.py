"""Aggregate raw fold-level benchmark results into mean ± std summary tables.

Reads results/raw.csv and emits two products:
  - results/aggregated.csv   : (dataset, method, metric, mean, std, n_obs)
  - results/summary_<metric>.csv : pivot tables one per metric, datasets as cols
"""
from __future__ import annotations

import sys
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"

METRICS_LOWER_BETTER = {"hamming_loss", "ranking_loss", "one_error", "coverage"}
METRICS_HIGHER_BETTER = {"subset_accuracy", "micro_f1", "macro_f1", "example_f1"}
ALL_METRICS = METRICS_LOWER_BETTER | METRICS_HIGHER_BETTER


def _load_all_raw():
    """Load and concatenate every results/raw*.csv (parallel runs split per file).
    Excludes raw_combined.csv since that's our own merged output."""
    csvs = sorted(p for p in RESULTS.glob("raw*.csv") if p.name != "raw_combined.csv")
    if not csvs:
        raise FileNotFoundError("No raw*.csv files in results/")
    dfs = []
    for c in csvs:
        try:
            df = pd.read_csv(c)
            if len(df) > 0:
                dfs.append(df)
                print(f"  loaded {c.name}: {len(df)} rows")
        except Exception as e:
            print(f"  WARN: failed to load {c.name}: {e}")
    out = pd.concat(dfs, ignore_index=True)
    # de-duplicate on (dataset, method, seed, fold) keeping last
    out = out.drop_duplicates(subset=["dataset", "method", "seed", "fold"], keep="last")
    return out


def main():
    raw = _load_all_raw()
    raw.to_csv(RESULTS / "raw_combined.csv", index=False)
    print(f"raw_combined has {len(raw)} rows; "
          f"{raw['dataset'].nunique()} datasets, "
          f"{raw['method'].nunique()} methods, "
          f"{raw['seed'].nunique()} seeds, "
          f"{raw['fold'].nunique()} folds")

    # Drop rows where every metric is NaN (failed cells)
    metric_cols = [m for m in ALL_METRICS if m in raw.columns]
    raw = raw.dropna(subset=metric_cols, how="all")

    # Aggregate
    agg_rows = []
    for (dataset, method), grp in raw.groupby(["dataset", "method"]):
        for m in metric_cols:
            vals = grp[m].dropna().values
            if len(vals) == 0:
                continue
            agg_rows.append({
                "dataset": dataset,
                "method": method,
                "metric": m,
                "mean": np.mean(vals),
                "std": np.std(vals, ddof=1) if len(vals) > 1 else 0.0,
                "n_obs": len(vals),
            })
    agg = pd.DataFrame(agg_rows)
    agg.to_csv(RESULTS / "aggregated.csv", index=False)
    print(f"wrote {RESULTS / 'aggregated.csv'} ({len(agg)} rows)")

    # Per-metric pivot tables (rows: methods, columns: datasets)
    for m in metric_cols:
        sub = agg[agg["metric"] == m]
        if sub.empty:
            continue
        pivot = sub.pivot(index="method", columns="dataset", values="mean")
        std = sub.pivot(index="method", columns="dataset", values="std")
        # Save mean and std together
        out = pivot.copy()
        for col in pivot.columns:
            out[col] = [f"{m_:.4f}±{s_:.4f}" for m_, s_ in zip(pivot[col], std[col])]
        out.to_csv(RESULTS / f"summary_{m}.csv")
        print(f"  -> summary_{m}.csv  (rows={len(out)}, cols={list(out.columns)})")

    # Per-method timing summary
    if "fit_time_s" in raw.columns:
        timing = raw.groupby(["dataset", "method"])[["fit_time_s", "predict_time_s"]].mean().reset_index()
        timing.to_csv(RESULTS / "timing.csv", index=False)
        print(f"wrote {RESULTS / 'timing.csv'}")


if __name__ == "__main__":
    main()
