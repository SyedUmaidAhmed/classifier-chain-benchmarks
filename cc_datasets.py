"""Multi-label dataset loaders for the DMKD v2 reproducible benchmark.

Each loader returns (X, Y, name, meta) where:
  X : (n_samples, n_features) float numpy array (or scipy.sparse if sparse_X=True)
  Y : (n_samples, n_labels)  int  numpy array (0/1)
  name : str
  meta : dict with at least {'L', 'd', 'n', 'cardinality', 'density'}

Datasets come from two sources:
- Small/medium datasets via OpenML (cached under data/openml/)
- Larger MULAN datasets via sourceforge .rar (extracted under data/mulan/)
"""
from __future__ import annotations

import os
import re
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse

CACHE_DIR = Path(__file__).resolve().parent / "data" / "openml"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

# OpenML dataset IDs for the multi-label datasets used in Section 6.5.
# `n_labels` is the number of label columns at the END of the dataframe
# returned by openml's get_data(). These IDs are confirmed working from
# OpenML's multi-label dataset collection: https://www.openml.org/search?type=data
DATASETS = {
    # name        (openml_did, n_labels, domain, expected_n)
    "emotions":   (40589,  6, "music",   593),
    "scene":      (40595,  6, "image",   2407),
    "yeast":      (40597, 14, "biology", 2417),
    "birds":      (40588, 19, "audio",   645),
    "genbase":    (40591, 27, "biology", 662),
    "enron":      (40590, 53, "text",    1702),
}

# MULAN datasets (loaded from .rar archives extracted under data/mulan/).
# Each entry: (n_labels, domain, expected_n) — IDs not used for MULAN.
MULAN_DATASETS = {
    "medical":   (45, "text",    978),
    "CAL500":    (174, "music",  502),
    "bibtex":    (159, "text",   7395),
    "mediamill": (101, "video",  43907),
    "delicious": (983, "text",   16105),
}

MULAN_DIR = Path(__file__).resolve().parent / "data" / "mulan"

# Standard benchmark suite (small to large).
SMALL = ["emotions", "scene", "yeast", "birds", "genbase"]
MEDIUM = ["enron", "medical", "CAL500"]
LARGE = ["bibtex", "mediamill", "delicious"]


def _to_int_labels(Y_df: pd.DataFrame) -> np.ndarray:
    """Coerce a multi-label target dataframe (each col 0/1 or '0'/'1') to int matrix."""
    Y = Y_df.copy()
    for col in Y.columns:
        if Y[col].dtype.name == "category":
            # categorical with values like "0"/"1" or "TRUE"/"FALSE"
            mapping = {"0": 0, "1": 1, "TRUE": 1, "FALSE": 0,
                       "True": 1, "False": 0, True: 1, False: 0}
            Y[col] = Y[col].astype(str).map(mapping).fillna(0)
        Y[col] = Y[col].astype(int)
    return Y.values.astype(np.int8)


def _read_mulan_xml(xml_path: Path) -> list[str]:
    """Return the ordered list of label names from a MULAN .xml header."""
    text = xml_path.read_text(encoding="utf-8")
    return re.findall(r'<label\s+name="([^"]+)"', text)


def _parse_mulan_arff(arff_path: Path, label_names: list[str]):
    """Parse a MULAN-style ARFF (dense or sparse). Returns (X dense, Y dense)."""
    import arff as liac_arff
    with arff_path.open("r", encoding="utf-8", errors="replace") as f:
        # liac-arff handles both DENSE and SPARSE arff
        d = liac_arff.load(f, return_type=liac_arff.DENSE_GEN)
        attr_names = [a[0] for a in d["attributes"]]
        attr_types = [a[1] for a in d["attributes"]]
        # find label column indices
        label_idx = [attr_names.index(ln) for ln in label_names]
        feat_idx = [i for i in range(len(attr_names)) if i not in set(label_idx)]
        rows_X, rows_Y = [], []
        for row in d["data"]:
            xs = [row[i] for i in feat_idx]
            ys = [row[i] for i in label_idx]
            # Coerce features: numeric values stay; nominal becomes index (0/1)
            xs_num = []
            for v in xs:
                if v is None or v == "?":
                    xs_num.append(0.0)
                else:
                    try:
                        xs_num.append(float(v))
                    except (TypeError, ValueError):
                        xs_num.append(0.0)
            ys_num = []
            for v in ys:
                if v is None or v == "?":
                    ys_num.append(0)
                else:
                    try:
                        ys_num.append(int(float(v)))
                    except (TypeError, ValueError):
                        # nominal '0'/'1' or 'TRUE'/'FALSE'
                        s = str(v).strip()
                        ys_num.append(1 if s in ("1", "TRUE", "True", "true", "yes") else 0)
            rows_X.append(xs_num)
            rows_Y.append(ys_num)
        X = np.asarray(rows_X, dtype=np.float64)
        Y = np.asarray(rows_Y, dtype=np.int8)
        return X, Y


def _load_mulan(name: str, cache: bool = True):
    """Load a MULAN dataset from data/mulan/<name>/ folder."""
    n_labels, domain, _ = MULAN_DATASETS[name]
    folder = MULAN_DIR / name
    if not folder.exists():
        raise FileNotFoundError(
            f"MULAN folder not found: {folder}. Run the MULAN downloader first."
        )
    xml = folder / f"{name}.xml"
    label_names = _read_mulan_xml(xml)
    if len(label_names) != n_labels:
        # Some XML files have leading whitespace etc.; trust the XML count
        n_labels = len(label_names)

    npz_path = MULAN_DIR / f"{name}.npz"
    if cache and npz_path.exists():
        z = np.load(npz_path, allow_pickle=False)
        return z["X"], z["Y"]

    # Concatenate train+test if both exist; otherwise the single .arff
    train = folder / f"{name}-train.arff"
    test = folder / f"{name}-test.arff"
    full = folder / f"{name}.arff"
    Xs, Ys = [], []
    if train.exists() and test.exists():
        for arff_path in (train, test):
            X_p, Y_p = _parse_mulan_arff(arff_path, label_names)
            Xs.append(X_p); Ys.append(Y_p)
    elif full.exists():
        X_p, Y_p = _parse_mulan_arff(full, label_names)
        Xs.append(X_p); Ys.append(Y_p)
    else:
        raise FileNotFoundError(f"No ARFF files for {name} in {folder}")
    X = np.concatenate(Xs, axis=0).astype(np.float64)
    Y = np.concatenate(Ys, axis=0).astype(np.int8)
    if cache:
        np.savez_compressed(npz_path, X=X, Y=Y)
    return X, Y


def load(name: str, sparse_X: bool = False, cache: bool = True):
    """Load a multi-label dataset by name. Returns (X, Y, name, meta)."""
    if name in MULAN_DATASETS:
        n_labels, domain, _expected_n = MULAN_DATASETS[name]
        X, Y = _load_mulan(name, cache=cache)
        if sparse_X:
            X = sparse.csr_matrix(X)
        n, d = X.shape
        L = Y.shape[1]
        cardinality = float(Y.sum(axis=1).mean())
        density = cardinality / max(L, 1)
        meta = {"name": name, "n": n, "d": d, "L": L,
                "cardinality": cardinality, "density": density,
                "domain": domain, "source": "mulan"}
        return X, Y, name, meta

    if name not in DATASETS:
        raise KeyError(f"Unknown dataset {name!r}. Available: "
                       f"{sorted(set(DATASETS) | set(MULAN_DATASETS))}")
    did, n_labels, domain, _expected_n = DATASETS[name]

    npz_path = CACHE_DIR / f"{name}.npz"
    if cache and npz_path.exists():
        z = np.load(npz_path, allow_pickle=False)
        X = z["X"]
        Y = z["Y"]
    else:
        import openml
        openml.config.set_root_cache_directory(str(CACHE_DIR))
        d = openml.datasets.get_dataset(
            did,
            download_data=True,
            download_qualities=False,
            download_features_meta_data=False,
        )
        df, _, _, _ = d.get_data()
        # the last `n_labels` columns are the labels
        feature_cols = df.columns[:-n_labels]
        label_cols = df.columns[-n_labels:]
        X_df = df[feature_cols]
        Y_df = df[label_cols]
        # Convert categorical features to numeric (one-hot); for our datasets they
        # are mostly numeric or already encoded. liac-arff sometimes returns
        # categorical 0/1 strings — handle both.
        for col in X_df.columns:
            if X_df[col].dtype.name == "category":
                X_df = X_df.copy()
                # use codes (0/1 string -> 0/1 int)
                X_df[col] = X_df[col].cat.codes.astype(np.float64)
            else:
                X_df = X_df.copy()
                X_df[col] = pd.to_numeric(X_df[col], errors="coerce").fillna(0.0)
        X = X_df.values.astype(np.float64)
        Y = _to_int_labels(Y_df)
        if cache:
            np.savez_compressed(npz_path, X=X, Y=Y)

    if sparse_X:
        X = sparse.csr_matrix(X)

    n, d = X.shape
    L = Y.shape[1]
    cardinality = float(Y.sum(axis=1).mean())
    density = cardinality / L
    meta = {"name": name, "n": n, "d": d, "L": L,
            "cardinality": cardinality, "density": density,
            "domain": domain, "openml_did": did}
    return X, Y, name, meta


def list_available():
    return sorted(set(DATASETS) | set(MULAN_DATASETS))


if __name__ == "__main__":
    import sys
    names = sys.argv[1:] or SMALL
    for nm in names:
        X, Y, _, meta = load(nm)
        print(f"{nm:12s} n={meta['n']:6d} d={meta['d']:6d} L={meta['L']:4d} "
              f"card={meta['cardinality']:.2f} dens={meta['density']:.3f}")
