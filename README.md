# Classifier Chains Benchmark

Reproducible empirical evaluation of classifier-chain (CC) variants for
multi-label classification. Companion code to:

> Syed Umaid Ahmed, Muhammad Atif Tahir, Muhammad Waqas.
> *Classifier Chains for Multi-Label Learning: A Systematic Review and
> Taxonomy.* Submitted to *Data Mining and Knowledge Discovery*
> (Springer), 2026.

This repository contains the code, raw fold-level CSVs, statistical
analyses (Friedman + Nemenyi), and critical-difference diagrams that
underlie Section 6.5 of the paper.

## Contents

```
.
├── cc_datasets.py        # OpenML and MULAN dataset loaders
├── cc_methods.py         # 11 method classes
├── cc_metrics.py         # 8 multi-label metrics
├── cc_statistics.py      # Friedman + Nemenyi + critical-difference diagrams
├── aggregate.py          # merge raw CSVs → mean ± std summary tables
├── render_tables.py      # auto-generate LaTeX tables for the manuscript
├── run_benchmarks.py     # main runner (method × dataset × seed × fold)
├── run_pipeline.sh       # one-shot end-to-end driver
├── requirements.txt      # Python dependencies
├── results/              # raw CSVs, aggregated tables, CD diagrams
│   ├── raw_combined.csv          # 4,435 fold-level observations
│   ├── aggregated.csv            # mean ± std per (dataset, method, metric)
│   ├── summary_<metric>.csv      # per-metric pivot tables
│   ├── friedman.csv              # Friedman omnibus per metric
│   ├── nemenyi_<metric>.csv      # post-hoc pairwise Nemenyi
│   ├── cd_<metric>.png           # critical-difference diagrams
│   ├── timing.csv                # mean fit/predict wall-clock per cell
│   └── tex/                      # LaTeX tables (\input from main.tex)
└── README.md
```

## Methods evaluated

11 multi-label methods, all with a uniform Logistic-Regression base
classifier (`liblinear`, max_iter=500) where applicable:

| Method | Reference | Notes |
|--------|-----------|-------|
| `BR` | Read et al. 2009 | Binary Relevance baseline |
| `CC` | Read et al. 2011 | Classifier Chain, random order |
| `ECC` | Read et al. 2011 | Ensemble of Classifier Chains, M=10 |
| `PCC-beam` | Kumar et al. 2013 | Beam-search PCC inference, b=10 |
| `MCC` | Read et al. 2014 | Monte-Carlo CC, M=100 samples |
| `BCC` | Zaragoza et al. 2011 | MWST over MI → tree-restricted chain |
| `NS-CC` | Senge et al. 2019 | Nested-stacking, 5-fold inner CV |
| `DCC` | Loza & Mencía 2022 (variant) | Per-instance order by BR confidence |
| `maxSTCC` | Zhao et al. 2023 | Pearson-MST DAG-derived order |
| `ML-kNN` | Zhang & Zhou 2007 | Native NumPy reimplementation |
| `RAkEL` | Tsoumakas et al. 2010 | Disjoint k=3 random labelsets |

## Datasets

Nine multi-label datasets covering small ($L=6$) to medium ($L=174$)
label spaces, plus bibtex ($L=159$) under a reduced protocol:

| Name | Source | $n$ | $d$ | $L$ | Cardinality | Density |
|------|--------|----:|----:|----:|------------:|--------:|
| emotions  | OpenML 40589 | 593   |   72 |   6 | 1.87  | 0.311 |
| scene     | OpenML 40595 | 2407  |  294 |   6 | 1.07  | 0.179 |
| yeast     | OpenML 40597 | 2417  |  103 |  14 | 4.24  | 0.303 |
| birds     | OpenML 40588 | 645   |  260 |  19 | 1.01  | 0.053 |
| genbase   | OpenML 40591 | 662   | 1185 |  27 | 1.25  | 0.046 |
| medical   | MULAN .rar   | 978   | 1449 |  45 | 1.25  | 0.028 |
| enron     | OpenML 40590 | 1702  | 1001 |  53 | 3.38  | 0.064 |
| CAL500    | MULAN .rar   | 502   |   68 | 174 | 26.04 | 0.150 |
| bibtex    | MULAN .rar   | 7395  | 1836 | 159 | 2.40  | 0.015 |

OpenML datasets are auto-downloaded by `cc_datasets.py`; MULAN datasets
must be downloaded as `.rar` archives from
<https://sourceforge.net/projects/mulan/files/datasets/> and extracted
under `data/mulan/<dataset>/` (macOS users: `unar` from Homebrew handles
.rar natively).

## Reproducing

```bash
git clone https://github.com/SyedUmaidAhmed/classifier-chain-benchmarks.git
cd classifier-chain-benchmarks
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# (Optional) pre-fetch and cache datasets
python cc_datasets.py emotions scene yeast birds genbase enron medical CAL500

# Smoke run (a few seconds)
python run_benchmarks.py --smoke

# Full run (~few hours on a modern laptop, 4 cores)
python run_benchmarks.py \
    --datasets emotions scene yeast birds genbase enron medical CAL500 \
    --methods BR CC ECC PCC-beam MCC BCC NS-CC DCC maxSTCC ML-kNN RAkEL \
    --seeds 0 1 2 3 4 \
    --folds 10

# Aggregate, statistics, LaTeX tables
./run_pipeline.sh
```

The full run produces 4,435 fold-level observations (8 datasets × 11
methods × 5 seeds × 10 folds + the reduced bibtex protocol).

## Headline findings

Friedman omnibus tests (across 9 datasets, 9 methods) reject the null of
equal method ranks at $\alpha = 0.05$ on every metric. The leading
mean ranks are:

| Metric | Best | Cluster |
|---|---|---|
| Hamming Loss | ECC (2.33) | ECC clearly leads |
| Subset Accuracy | BCC (2.44) | BCC, maxSTCC, CC, ECC |
| micro-F1 | ECC (2.67) | ECC, BCC, maxSTCC |
| macro-F1 | BCC (3.0) | BCC, RAkEL, maxSTCC |
| example-F1 | BCC (2.33) | BCC, maxSTCC, ECC |
| Ranking Loss | **BR** (2.0) | BR, NS-CC, ECC |
| One-Error | **BR** (2.39) | BR, ECC, NS-CC |
| Coverage | **BR** (2.44) | BR, NS-CC, ECC |

**Headline:** different metrics favor different variants — there is no
single best method. Binary Relevance dominates ranking-based metrics
(consistent with the loss-function analysis of Dembczyński et al. 2012),
while structure-aware variants (BCC, maxSTCC) dominate joint-prediction
metrics (Subset Accuracy, example-F1).

## Limitations

- BERT-CC is **not** included under the uniform protocol due to compute
  cost (transformer fine-tuning per chain position per fold per dataset).
  Section 4.5 of the paper cites published BERT-CC numbers and discusses
  this as a limitation.
- The MULAN `mediamill` and `delicious` datasets ($L \in \{101, 983\}$)
  are **not** included: at $M=100$ samples and $L \geq 100$, MCC's
  per-instance loop is prohibitive. The pipeline is parameterized to
  run them once compute is available.
- bibtex uses a reduced protocol (3 seeds × 5 folds) for the same reason.

## Citing

If you use this code or data, please cite the paper:

```bibtex
@article{ahmed2026classifier,
  author = {Ahmed, Syed Umaid and Tahir, Muhammad Atif and Waqas, Muhammad},
  title  = {Classifier Chains for Multi-Label Learning: A Systematic Review and Taxonomy},
  journal = {Data Mining and Knowledge Discovery},
  year   = {2026},
  note   = {(Submitted)}
}
```

## License

MIT — see `LICENSE`.

## Contact

- Syed Umaid Ahmed (k226020@nu.edu.pk) — FAST-NUCES, Karachi
- Muhammad Atif Tahir (atiftahir@iba.edu.pk) — IBA, Karachi
- Muhammad Waqas (mwaqas@mdanderson.org) — MD Anderson Cancer Center
