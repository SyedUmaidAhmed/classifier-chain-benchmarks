"""DMKD v2 reproducible-experiments runner.

For each (method, dataset, seed, fold) cell:
    1. fit on training fold
    2. predict on validation fold
    3. compute metrics (cc_metrics.all_metrics)
    4. append a row to results/raw.csv

Usage:
    python run_benchmarks.py --datasets emotions scene yeast \\
                             --methods BR CC ECC \\
                             --seeds 0 1 2 \\
                             --folds 5
"""
from __future__ import annotations

import argparse
import csv
import time
import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import KFold

import cc_datasets as ds
import cc_methods as mt
import cc_metrics as me

RESULTS_DIR = Path(__file__).resolve().parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--datasets", nargs="+", default=ds.SMALL,
                   choices=ds.list_available())
    p.add_argument("--methods", nargs="+", default=list(mt.ALL_METHODS),
                   choices=list(mt.ALL_METHODS))
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--folds", type=int, default=5,
                   help="K-fold CV (default 5; manuscript reports 10)")
    p.add_argument("--out", default=str(RESULTS_DIR / "raw.csv"))
    p.add_argument("--smoke", action="store_true",
                   help="Smoke run: 1 seed, 2 folds, smallest dataset only")
    p.add_argument("--append", action="store_true",
                   help="Append to existing CSV instead of overwriting")
    p.add_argument("--skip-existing", action="store_true",
                   help="Skip (method, dataset, seed, fold) cells already in CSV")
    return p.parse_args()


def existing_cells(csv_path: Path) -> set[tuple]:
    if not csv_path.exists():
        return set()
    out = set()
    with csv_path.open() as f:
        r = csv.DictReader(f)
        for row in r:
            out.add((row["method"], row["dataset"], int(row["seed"]), int(row["fold"])))
    return out


def main():
    args = parse_args()
    if args.smoke:
        args.datasets = ["emotions"]
        args.methods = ["BR", "CC"]
        args.seeds = [0]
        args.folds = 2

    out_path = Path(args.out)
    seen = existing_cells(out_path) if args.skip_existing else set()
    write_header = not (out_path.exists() and (args.append or args.skip_existing))

    fieldnames = [
        "dataset", "method", "seed", "fold",
        "n", "d", "L",
        "fit_time_s", "predict_time_s",
        "hamming_loss", "subset_accuracy",
        "micro_f1", "macro_f1", "example_f1",
        "ranking_loss", "one_error", "coverage",
    ]

    mode = "a" if (args.append or args.skip_existing) and out_path.exists() else "w"
    with out_path.open(mode, newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
            f.flush()

        for dataset_name in args.datasets:
            print(f"\n=== {dataset_name} ===", flush=True)
            X, Y, _, meta = ds.load(dataset_name)
            n, d = X.shape
            L = Y.shape[1]
            print(f"  n={n} d={d} L={L}", flush=True)

            for seed in args.seeds:
                kf = KFold(n_splits=args.folds, shuffle=True, random_state=seed)
                folds = list(kf.split(X))
                for fold_idx, (tr, va) in enumerate(folds):
                    Xtr, Ytr = X[tr], Y[tr]
                    Xva, Yva = X[va], Y[va]
                    for method_name in args.methods:
                        if (method_name, dataset_name, seed, fold_idx) in seen:
                            continue
                        try:
                            ctor = mt.ALL_METHODS[method_name]
                            model = ctor(seed)
                            t0 = time.perf_counter()
                            model.fit(Xtr, Ytr)
                            t1 = time.perf_counter()
                            Y_pred = model.predict(Xva)
                            try:
                                Y_score = model.predict_proba(Xva)
                            except Exception:
                                Y_score = None
                            t2 = time.perf_counter()
                            mvals = me.all_metrics(Yva, Y_pred, Y_score)
                            row = dict(
                                dataset=dataset_name, method=method_name,
                                seed=seed, fold=fold_idx,
                                n=n, d=d, L=L,
                                fit_time_s=round(t1 - t0, 4),
                                predict_time_s=round(t2 - t1, 4),
                                **{k: round(v, 6) if isinstance(v, float) and not np.isnan(v) else (v if not (isinstance(v, float) and np.isnan(v)) else "")
                                   for k, v in mvals.items()},
                            )
                            writer.writerow(row)
                            f.flush()
                            print(f"  {method_name:10s} seed={seed} fold={fold_idx}: "
                                  f"HL={mvals['hamming_loss']:.4f} SA={mvals['subset_accuracy']:.3f} "
                                  f"miF1={mvals['micro_f1']:.3f} maF1={mvals['macro_f1']:.3f} "
                                  f"({t1-t0:.1f}s+{t2-t1:.1f}s)",
                                  flush=True)
                        except Exception as e:
                            print(f"  {method_name:10s} seed={seed} fold={fold_idx}: ERR {type(e).__name__}: {str(e)[:80]}",
                                  flush=True)


if __name__ == "__main__":
    main()
