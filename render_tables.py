"""Render LaTeX tables for §6.5 from aggregated benchmark results.

Produces:
  - results/tex/tab_unified_repro.tex   : main 2-metric (HL/SA) comparison
  - results/tex/tab_full_metrics.tex    : all 8 metrics, all methods, datasets pivoted
  - results/tex/tab_timing.tex          : training/inference wall-clock per (dataset, method)
  - results/tex/tab_friedman.tex        : Friedman omnibus + average ranks per metric

Each table is structured for direct \input{} into main.tex.
"""
from __future__ import annotations

from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
TEX_DIR = RESULTS / "tex"
TEX_DIR.mkdir(exist_ok=True)

METRIC_LOWER = {"hamming_loss", "ranking_loss", "one_error", "coverage"}
METRIC_HIGHER = {"subset_accuracy", "micro_f1", "macro_f1", "example_f1"}
METRIC_LABEL = {
    "hamming_loss":     ("HL",   r"$\downarrow$"),
    "subset_accuracy":  ("SA",   r"$\uparrow$"),
    "micro_f1":         ("miF1", r"$\uparrow$"),
    "macro_f1":         ("maF1", r"$\uparrow$"),
    "example_f1":       ("exF1", r"$\uparrow$"),
    "ranking_loss":     ("RL",   r"$\downarrow$"),
    "one_error":        ("OE",   r"$\downarrow$"),
    "coverage":         ("Cov",  r"$\downarrow$"),
}

METHOD_ORDER = [
    "BR", "CC", "ECC", "PCC-beam", "MCC", "BCC",
    "NS-CC", "DCC", "maxSTCC", "ML-kNN", "RAkEL",
]

DATASET_ORDER = [
    "emotions", "scene", "yeast", "birds", "genbase",
    "medical", "enron", "CAL500", "bibtex", "mediamill", "delicious",
]


def _ordered(items, ordering):
    rank = {x: i for i, x in enumerate(ordering)}
    return sorted(items, key=lambda x: rank.get(x, len(ordering)))


def _bold_best(values, lower_is_better):
    """Return list of LaTeX-formatted strings, bolding the best (NaN-safe)."""
    arr = np.array([np.nan if pd.isna(v) else v for v in values], dtype=float)
    finite = ~np.isnan(arr)
    if not finite.any():
        return ["--" for _ in values]
    if lower_is_better:
        best = np.nanmin(arr)
    else:
        best = np.nanmax(arr)
    return [
        ("--" if pd.isna(v) else (f"\\textbf{{{v:.3f}}}" if abs(v - best) < 1e-9 else f"{v:.3f}"))
        for v in arr
    ]


def render_unified(raw: pd.DataFrame, datasets, methods):
    """Two-metric (HL, SA) compact table — direct replacement for Table 8."""
    grouped = raw.groupby(["dataset", "method"])[["hamming_loss", "subset_accuracy"]].mean()
    grouped = grouped.unstack("method")
    rows = []
    for d in datasets:
        if d not in grouped.index:
            continue
        for metric, lower in [("hamming_loss", True), ("subset_accuracy", False)]:
            row_vals = [grouped.loc[d, (metric, m)] if (metric, m) in grouped.columns else np.nan for m in methods]
            cells = _bold_best(row_vals, lower)
            label = METRIC_LABEL[metric][0]
            rows.append([d if metric == "hamming_loss" else "", label] + cells)

    header = ["Dataset", "Metric"] + methods
    align = "ll" + "c" * len(methods)
    out = ["\\begin{tabular}{" + align + "}", "\\toprule"]
    out.append(" & ".join(header) + " \\\\")
    out.append("\\midrule")
    for r in rows:
        out.append(" & ".join(str(c) for c in r) + " \\\\")
    out.append("\\bottomrule")
    out.append("\\end{tabular}")
    return "\n".join(out)


def render_full_metrics(raw: pd.DataFrame, datasets, methods):
    """All eight metrics, one row per (dataset, metric), one column per method."""
    metric_cols = [m for m in (list(METRIC_LOWER) + list(METRIC_HIGHER)) if m in raw.columns]
    grouped = raw.groupby(["dataset", "method"])[metric_cols].mean()
    rows = []
    for d in datasets:
        if d not in grouped.index.get_level_values(0):
            continue
        for m in metric_cols:
            try:
                vals = [grouped.loc[(d, mt), m] if (d, mt) in grouped.index else np.nan
                        for mt in methods]
            except KeyError:
                continue
            cells = _bold_best(vals, m in METRIC_LOWER)
            rows.append([d, METRIC_LABEL[m][0] + " " + METRIC_LABEL[m][1]] + cells)
    header = ["Dataset", "Metric"] + methods
    align = "ll" + "c" * len(methods)
    out = ["\\begin{tabular}{" + align + "}", "\\toprule"]
    out.append(" & ".join(header) + " \\\\")
    out.append("\\midrule")
    cur_ds = None
    for r in rows:
        if r[0] != cur_ds:
            if cur_ds is not None:
                out.append("\\midrule")
            cur_ds = r[0]
        out.append(" & ".join(str(c) for c in r) + " \\\\")
    out.append("\\bottomrule")
    out.append("\\end{tabular}")
    return "\n".join(out)


def render_timing(raw: pd.DataFrame, datasets, methods):
    grp = raw.groupby(["dataset", "method"])[["fit_time_s", "predict_time_s"]].mean()
    out = ["\\begin{tabular}{ll" + "c" * len(methods) + "}", "\\toprule"]
    out.append("Dataset & Phase & " + " & ".join(methods) + " \\\\")
    out.append("\\midrule")
    for d in datasets:
        if d not in grp.index.get_level_values(0):
            continue
        for phase in ["fit_time_s", "predict_time_s"]:
            cells = []
            for m in methods:
                v = grp.loc[(d, m), phase] if (d, m) in grp.index else np.nan
                cells.append("--" if pd.isna(v) else f"{v:.2f}")
            out.append(f"{d if phase == 'fit_time_s' else ''} & {'fit' if phase == 'fit_time_s' else 'pred'} & " + " & ".join(cells) + " \\\\")
    out.append("\\bottomrule")
    out.append("\\end{tabular}")
    return "\n".join(out)


def render_friedman(friedman_csv: Path, methods):
    """Render Friedman test omnibus results."""
    if not friedman_csv.exists():
        return "% Friedman not yet computed."
    fr = pd.read_csv(friedman_csv)
    out = ["\\begin{tabular}{lcccc}", "\\toprule",
           "Metric & $\\chi^2$ & $p$-value & N (datasets) & k (methods) \\\\",
           "\\midrule"]
    for _, row in fr.iterrows():
        out.append(f"{row['metric'].replace('_',' ')} & {row['chi2']:.2f} & "
                   f"{row['p_value']:.3g} & {int(row['n_datasets'])} & {int(row['n_methods'])} \\\\")
    out.append("\\bottomrule")
    out.append("\\end{tabular}")
    return "\n".join(out)


def main():
    combined = RESULTS / "raw_combined.csv"
    raw = pd.read_csv(combined if combined.exists() else (RESULTS / "raw.csv"))
    datasets = _ordered(raw["dataset"].unique(), DATASET_ORDER)
    methods = _ordered(raw["method"].unique(), METHOD_ORDER)

    (TEX_DIR / "tab_unified_repro.tex").write_text(render_unified(raw, datasets, methods))
    (TEX_DIR / "tab_full_metrics.tex").write_text(render_full_metrics(raw, datasets, methods))
    (TEX_DIR / "tab_timing.tex").write_text(render_timing(raw, datasets, methods))
    (TEX_DIR / "tab_friedman.tex").write_text(render_friedman(RESULTS / "friedman.csv", methods))
    print(f"wrote LaTeX tables to {TEX_DIR}")
    for p in TEX_DIR.glob("*.tex"):
        print("  ", p.name, p.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
