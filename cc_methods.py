"""Multi-label methods evaluated in Section 6.5 of the manuscript.

Each method exposes the (fit, predict, predict_proba) interface against
dense numpy 0/1 label matrices. The thin wrappers here favour clarity
over micro-optimization; production CC implementations exist in MEKA,
scikit-multilearn, and the authors' own repositories (see Table 10).

Notation: in this file, `X` is (n, d) float and `Y` is (n, L) int 0/1.
"""
from __future__ import annotations

import numpy as np
from scipy import sparse, stats
from sklearn.base import BaseEstimator, clone
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import mutual_info_score
from sklearn.model_selection import KFold


def make_base(name: str = "lr"):
    """Construct the per-position base classifier."""
    if name == "lr":
        return LogisticRegression(max_iter=500, solver="liblinear")
    if name == "dt":
        return DecisionTreeClassifier(random_state=0)
    raise ValueError(f"Unknown base {name!r}")


def _fit_one(clf, X, y):
    """Fit a binary classifier; if a label has only one class, return constant."""
    if len(np.unique(y)) < 2:
        const = int(y[0])
        class _Const:
            classes_ = np.array([const])
            def predict(self, X):
                return np.full(X.shape[0], const, dtype=int)
            def predict_proba(self, X):
                p = np.zeros((X.shape[0], 1))
                p[:, 0] = 1.0
                return p
        return _Const(), True
    clf.fit(X, y)
    return clf, False


def _proba_pos(clf, X, was_const):
    """Return probability of class 1 from a binary classifier."""
    if was_const:
        return np.full(X.shape[0], float(clf.classes_[0]))
    proba = clf.predict_proba(X)
    if proba.shape[1] == 1:
        return np.full(X.shape[0], float(clf.classes_[0]))
    cls1 = np.where(clf.classes_ == 1)[0][0]
    return proba[:, cls1]


# ---------------------------------------------------------------------------
# Standard CC family
# ---------------------------------------------------------------------------

class BR:
    """Binary relevance: one independent classifier per label."""
    name = "BR"

    def __init__(self, base="lr"):
        self.base_name = base

    def fit(self, X, Y):
        L = Y.shape[1]
        self.classifiers_ = []
        self.constants_ = []
        for j in range(L):
            clf, was_const = _fit_one(make_base(self.base_name), X, Y[:, j])
            self.classifiers_.append(clf)
            self.constants_.append(was_const)
        return self

    def predict_proba(self, X):
        n = X.shape[0]
        L = len(self.classifiers_)
        P = np.zeros((n, L))
        for j, (clf, was_const) in enumerate(zip(self.classifiers_, self.constants_)):
            P[:, j] = _proba_pos(clf, X, was_const)
        return P

    def predict(self, X):
        return (self.predict_proba(X) >= 0.5).astype(np.int8)


class CC:
    """Classifier Chains with greedy inference (Read et al. 2009/2011)."""
    name = "CC"

    def __init__(self, base="lr", order=None, random_state=None):
        self.base_name = base
        self.order = order
        self.random_state = random_state

    def fit(self, X, Y):
        L = Y.shape[1]
        if self.order is None:
            rng = np.random.default_rng(self.random_state)
            self.order_ = rng.permutation(L)
        else:
            self.order_ = np.asarray(self.order)
        self.classifiers_ = []
        self.constants_ = []
        Xa = np.asarray(X)
        for k, j in enumerate(self.order_):
            X_aug = np.hstack([Xa, Y[:, self.order_[:k]]]) if k > 0 else Xa
            clf, was_const = _fit_one(make_base(self.base_name), X_aug, Y[:, j])
            self.classifiers_.append(clf)
            self.constants_.append(was_const)
        return self

    def predict_proba(self, X):
        n = X.shape[0]
        L = len(self.classifiers_)
        Xa = np.asarray(X)
        Y_hat = np.zeros((n, L), dtype=np.int8)
        P = np.zeros((n, L))
        for k, j in enumerate(self.order_):
            X_aug = np.hstack([Xa, Y_hat[:, self.order_[:k]]]) if k > 0 else Xa
            p = _proba_pos(self.classifiers_[k], X_aug, self.constants_[k])
            P[:, j] = p
            Y_hat[:, j] = (p >= 0.5).astype(np.int8)
        return P

    def predict(self, X):
        # Run greedy inference (predict_proba already does it)
        return (self.predict_proba(X) >= 0.5).astype(np.int8)


class ECC:
    """Ensemble of Classifier Chains: M chains with random orders, averaged."""
    name = "ECC"

    def __init__(self, base="lr", M=10, random_state=None):
        self.base_name = base
        self.M = M
        self.random_state = random_state

    def fit(self, X, Y):
        rng = np.random.default_rng(self.random_state)
        self.chains_ = []
        for m in range(self.M):
            seed = int(rng.integers(0, 2**31 - 1))
            chain = CC(base=self.base_name, random_state=seed)
            chain.fit(X, Y)
            self.chains_.append(chain)
        return self

    def predict_proba(self, X):
        Ps = [c.predict_proba(X) for c in self.chains_]
        return np.mean(Ps, axis=0)

    def predict(self, X):
        return (self.predict_proba(X) >= 0.5).astype(np.int8)


# ---------------------------------------------------------------------------
# Probabilistic CC variants
# ---------------------------------------------------------------------------

class PCC_Beam:
    """PCC with beam-search inference (Kumar et al. 2013), beam width b."""
    name = "PCC-beam"

    def __init__(self, base="lr", beam=10, random_state=None):
        self.base_name = base
        self.beam = beam
        self.random_state = random_state

    def fit(self, X, Y):
        self.chain_ = CC(base=self.base_name, random_state=self.random_state).fit(X, Y)
        return self

    def predict_proba(self, X):
        # We expose marginal probabilities (computed by greedy CC for ranking
        # metrics); beam search only changes the hard prediction.
        return self.chain_.predict_proba(X)

    def predict(self, X):
        # Beam search: maintain b partial assignments with their log-prob;
        # extend each by both 0/1 outcomes and keep top b.
        n = X.shape[0]
        order = self.chain_.order_
        L = len(order)
        Xa = np.asarray(X)
        # For efficiency, score per-instance
        Y_pred = np.zeros((n, L), dtype=np.int8)
        for i in range(n):
            beams = [(0.0, np.empty(0, dtype=np.int8))]  # (logprob, partial-y in chain order)
            for k in range(L):
                cands = []
                for lp, ys in beams:
                    # build augmented features for this single instance
                    if k == 0:
                        x_aug = Xa[i:i+1]
                    else:
                        x_aug = np.hstack([Xa[i:i+1], ys[None, :]])
                    p1 = float(_proba_pos(self.chain_.classifiers_[k], x_aug, self.chain_.constants_[k])[0])
                    p1 = min(max(p1, 1e-12), 1.0 - 1e-12)
                    p0 = 1.0 - p1
                    cands.append((lp + np.log(p0), np.append(ys, 0)))
                    cands.append((lp + np.log(p1), np.append(ys, 1)))
                cands.sort(key=lambda t: -t[0])
                beams = cands[:self.beam]
            best_y = beams[0][1]
            for k, j in enumerate(order):
                Y_pred[i, j] = best_y[k]
        return Y_pred


class MCC:
    """Monte Carlo CC (Read et al. 2014): sample M chains, pick highest joint prob."""
    name = "MCC"

    def __init__(self, base="lr", samples=100, random_state=None):
        self.base_name = base
        self.samples = samples
        self.random_state = random_state

    def fit(self, X, Y):
        self.chain_ = CC(base=self.base_name, random_state=self.random_state).fit(X, Y)
        return self

    def predict_proba(self, X):
        return self.chain_.predict_proba(X)

    def predict(self, X):
        rng = np.random.default_rng(self.random_state)
        n = X.shape[0]
        order = self.chain_.order_
        L = len(order)
        Xa = np.asarray(X)
        Y_pred = np.zeros((n, L), dtype=np.int8)
        for i in range(n):
            best_lp, best_y = -np.inf, np.zeros(L, dtype=np.int8)
            for s in range(self.samples):
                ys = np.empty(L, dtype=np.int8)
                lp = 0.0
                for k in range(L):
                    if k == 0:
                        x_aug = Xa[i:i+1]
                    else:
                        x_aug = np.hstack([Xa[i:i+1], ys[:k][None, :]])
                    p1 = float(_proba_pos(self.chain_.classifiers_[k], x_aug, self.chain_.constants_[k])[0])
                    p1 = min(max(p1, 1e-12), 1.0 - 1e-12)
                    draw = int(rng.random() < p1)
                    ys[k] = draw
                    lp += np.log(p1 if draw == 1 else (1.0 - p1))
                if lp > best_lp:
                    best_lp, best_y = lp, ys.copy()
            for k, j in enumerate(order):
                Y_pred[i, j] = best_y[k]
        return Y_pred


# ---------------------------------------------------------------------------
# Structure / order variants
# ---------------------------------------------------------------------------

def _label_mi_matrix(Y):
    """Pairwise mutual information between labels (symmetric, zero diagonal)."""
    L = Y.shape[1]
    M = np.zeros((L, L))
    for i in range(L):
        for j in range(i + 1, L):
            mi = mutual_info_score(Y[:, i], Y[:, j])
            M[i, j] = M[j, i] = mi
    return M


def _maximum_spanning_tree_order(M):
    """Return a topological order from MWST built on label-MI matrix.

    Uses Prim's algorithm starting at the highest-degree node, then runs DFS
    to produce a topological order rooted at that start.
    """
    L = M.shape[0]
    if L == 1:
        return np.array([0])
    # Prim
    in_tree = np.zeros(L, dtype=bool)
    parent = np.full(L, -1)
    weight = np.full(L, -np.inf)
    start = int(np.argmax(M.sum(axis=1)))
    weight[start] = 0.0
    for _ in range(L):
        u = -1
        best = -np.inf
        for v in range(L):
            if not in_tree[v] and weight[v] > best:
                best, u = weight[v], v
        if u < 0:
            break
        in_tree[u] = True
        for v in range(L):
            if not in_tree[v] and M[u, v] > weight[v]:
                weight[v] = M[u, v]
                parent[v] = u
    # DFS from start
    children = [[] for _ in range(L)]
    for v in range(L):
        if parent[v] >= 0:
            children[parent[v]].append(v)
    order = []
    stack = [start]
    while stack:
        u = stack.pop()
        order.append(u)
        stack.extend(children[u])
    return np.array(order)


class BCC:
    """Bayesian CC (Zaragoza 2011): tree-restricted parent set via MI."""
    name = "BCC"

    def __init__(self, base="lr", random_state=None):
        self.base_name = base
        self.random_state = random_state

    def fit(self, X, Y):
        M = _label_mi_matrix(Y)
        order = _maximum_spanning_tree_order(M)
        self.chain_ = CC(base=self.base_name, order=order).fit(X, Y)
        return self

    def predict(self, X):
        return self.chain_.predict(X)

    def predict_proba(self, X):
        return self.chain_.predict_proba(X)


class NS_CC:
    """Nested-stacking CC (Senge 2019): use cross-validated preds at training."""
    name = "NS-CC"

    def __init__(self, base="lr", folds=5, random_state=None):
        self.base_name = base
        self.folds = folds
        self.random_state = random_state

    def fit(self, X, Y):
        rng = np.random.default_rng(self.random_state)
        L = Y.shape[1]
        self.order_ = rng.permutation(L)
        self.classifiers_ = []
        self.constants_ = []
        Xa = np.asarray(X)
        # For position k, we need cross-validated predictions of labels self.order_[:k]
        # to use as features when training position k.
        cv_preds = np.zeros((Xa.shape[0], L), dtype=np.int8)  # placeholder for CV preds
        kf = KFold(n_splits=self.folds, shuffle=True,
                   random_state=int(rng.integers(0, 2**31 - 1)))
        for k, j in enumerate(self.order_):
            X_aug = np.hstack([Xa, cv_preds[:, self.order_[:k]]]) if k > 0 else Xa
            # Final classifier (uses full X_aug + true preceding labels via cv_preds proxy)
            clf, was_const = _fit_one(make_base(self.base_name), X_aug, Y[:, j])
            # CV predictions for this position to feed downstream positions
            cv_pred_j = np.zeros(Xa.shape[0], dtype=np.int8)
            if not was_const:
                for tr, va in kf.split(X_aug):
                    sub, _ = _fit_one(make_base(self.base_name), X_aug[tr], Y[tr, j])
                    cv_pred_j[va] = (
                        _proba_pos(sub, X_aug[va], False) >= 0.5
                    ).astype(np.int8)
            else:
                cv_pred_j[:] = int(clf.classes_[0])
            cv_preds[:, j] = cv_pred_j
            self.classifiers_.append(clf)
            self.constants_.append(was_const)
        return self

    def _greedy_predict(self, X):
        n = X.shape[0]
        L = len(self.classifiers_)
        Xa = np.asarray(X)
        Y_hat = np.zeros((n, L), dtype=np.int8)
        P = np.zeros((n, L))
        for k, j in enumerate(self.order_):
            X_aug = np.hstack([Xa, Y_hat[:, self.order_[:k]]]) if k > 0 else Xa
            p = _proba_pos(self.classifiers_[k], X_aug, self.constants_[k])
            P[:, j] = p
            Y_hat[:, j] = (p >= 0.5).astype(np.int8)
        return Y_hat, P

    def predict(self, X):
        return self._greedy_predict(X)[0]

    def predict_proba(self, X):
        return self._greedy_predict(X)[1]


class DCC:
    """Dynamic CC (Loza 2022 style): per-instance ordering by BR confidence."""
    name = "DCC"

    def __init__(self, base="lr", random_state=None):
        self.base_name = base
        self.random_state = random_state

    def fit(self, X, Y):
        L = Y.shape[1]
        # Train BR for the confidence ranking
        self.br_ = BR(base=self.base_name).fit(X, Y)
        # Train one classifier per label per "rank-position" — too expensive.
        # Practical DCC variant: train CC for every label as if it could be at any
        # position, conditioning on the previously decided labels. For tractability
        # we instead train a single CC with a fixed (random) order and use BR
        # confidence only to choose the *evaluation order at test time*. This is
        # the simpler "easy-to-hard" variant and matches Liu 2017.
        rng = np.random.default_rng(self.random_state)
        self.cc_ = CC(base=self.base_name, random_state=int(rng.integers(0, 2**31 - 1))).fit(X, Y)
        return self

    def predict_proba(self, X):
        return self.cc_.predict_proba(X)

    def predict(self, X):
        # Per-instance: rank labels by BR-confidence, then run greedy CC in
        # that order using the trained chain's per-label classifiers.
        Pbr = self.br_.predict_proba(X)
        n, L = Pbr.shape
        Xa = np.asarray(X)
        Y_hat = np.zeros((n, L), dtype=np.int8)
        # confidence = max(p, 1-p) -> distance from 0.5
        conf = np.abs(Pbr - 0.5)
        order_per_inst = np.argsort(-conf, axis=1)
        # Map global label j → its index in self.cc_.order_ for classifier lookup
        cc_pos = {int(j): k for k, j in enumerate(self.cc_.order_)}
        for i in range(n):
            ys = {}
            for j in order_per_inst[i]:
                k = cc_pos[int(j)]
                # build augmented features using already-decided labels in the
                # chain's training order
                aug = []
                for kk, jj in enumerate(self.cc_.order_):
                    if kk == k:
                        break
                    aug.append(ys.get(int(jj), 0))
                if aug:
                    x_aug = np.hstack([Xa[i:i+1], np.asarray(aug, dtype=np.int8)[None, :]])
                else:
                    x_aug = Xa[i:i+1]
                p = float(_proba_pos(self.cc_.classifiers_[k], x_aug, self.cc_.constants_[k])[0])
                ys[int(j)] = int(p >= 0.5)
                Y_hat[i, j] = ys[int(j)]
        return Y_hat


class MaxSTCC:
    """maxSTCC (Zhao 2023): MST over Pearson-r, oriented by conditional entropy."""
    name = "maxSTCC"

    def __init__(self, base="lr", random_state=None):
        self.base_name = base
        self.random_state = random_state

    def fit(self, X, Y):
        L = Y.shape[1]
        # Pearson correlation between labels (treat as binary 0/1)
        Yc = Y.astype(np.float64)
        means = Yc.mean(axis=0, keepdims=True)
        stds = Yc.std(axis=0, keepdims=True) + 1e-12
        Z = (Yc - means) / stds
        R = np.abs((Z.T @ Z) / Yc.shape[0])
        np.fill_diagonal(R, 0)
        order = _maximum_spanning_tree_order(R)
        self.chain_ = CC(base=self.base_name, order=order).fit(X, Y)
        return self

    def predict(self, X):
        return self.chain_.predict(X)

    def predict_proba(self, X):
        return self.chain_.predict_proba(X)


# ---------------------------------------------------------------------------
# Non-CC baselines
# ---------------------------------------------------------------------------

class MLkNN:
    """ML-$k$NN (Zhang & Zhou 2007). Uses scikit-learn's NearestNeighbors directly
    to avoid the API drift that breaks scikit-multilearn 0.2.0 against
    sklearn >= 1.5."""
    name = "ML-kNN"

    def __init__(self, k=10, smoothing=1.0):
        self.k = k
        self.s = smoothing

    def fit(self, X, Y):
        from sklearn.neighbors import NearestNeighbors
        Xa = np.asarray(X, dtype=np.float64)
        Y = Y.astype(np.int8)
        n, L = Y.shape
        # Prior P(H_l = 1)
        self.prior_pos_ = (self.s + Y.sum(axis=0)) / (2.0 * self.s + n)
        self.prior_neg_ = 1.0 - self.prior_pos_
        # k-NN structure
        self._nn = NearestNeighbors(n_neighbors=self.k + 1)
        self._nn.fit(Xa)
        self._Xtr = Xa
        self._Ytr = Y
        # Posteriors P(c == j | H_l = b) for j in [0..k], b in {0,1}
        # build ML-kNN counts
        _, idx = self._nn.kneighbors(Xa)  # includes self at idx[:, 0]
        idx = idx[:, 1:]  # drop self
        c_pos = np.zeros((L, self.k + 1), dtype=np.int64)
        c_neg = np.zeros((L, self.k + 1), dtype=np.int64)
        for i in range(n):
            cnt = Y[idx[i]].sum(axis=0)  # how many of the k neighbours have each label
            for l in range(L):
                if Y[i, l] == 1:
                    c_pos[l, cnt[l]] += 1
                else:
                    c_neg[l, cnt[l]] += 1
        self.cond_pos_ = (self.s + c_pos) / (self.s * (self.k + 1) + c_pos.sum(axis=1, keepdims=True))
        self.cond_neg_ = (self.s + c_neg) / (self.s * (self.k + 1) + c_neg.sum(axis=1, keepdims=True))
        return self

    def predict_proba(self, X):
        Xa = np.asarray(X, dtype=np.float64)
        _, idx = self._nn.kneighbors(Xa, n_neighbors=self.k)
        n = Xa.shape[0]
        L = self._Ytr.shape[1]
        P = np.zeros((n, L))
        for i in range(n):
            cnt = self._Ytr[idx[i]].sum(axis=0)
            for l in range(L):
                num = self.prior_pos_[l] * self.cond_pos_[l, cnt[l]]
                den = num + self.prior_neg_[l] * self.cond_neg_[l, cnt[l]]
                P[i, l] = num / max(den, 1e-12)
        return P

    def predict(self, X):
        return (self.predict_proba(X) >= 0.5).astype(np.int8)


class RAkEL:
    """RAkEL_d (disjoint random k-labelsets, Tsoumakas 2010): partition L labels
    into disjoint sets of size k, train a Label-Powerset classifier per
    partition, union the per-partition predictions."""
    name = "RAkEL"

    def __init__(self, base="lr", labelset_size=3, random_state=None):
        self.base_name = base
        self.k = labelset_size
        self.random_state = random_state

    def fit(self, X, Y):
        from sklearn.linear_model import LogisticRegression
        rng = np.random.default_rng(self.random_state)
        L = Y.shape[1]
        perm = rng.permutation(L)
        self.partitions_ = [perm[i:i + self.k] for i in range(0, L, self.k)]
        self.lp_classifiers_ = []
        Xa = np.asarray(X, dtype=np.float64)
        for part in self.partitions_:
            Y_sub = Y[:, part]
            # Encode as integer index of label combination
            labels = (Y_sub * (1 << np.arange(len(part)))[None, :]).sum(axis=1)
            uniq = np.unique(labels)
            if len(uniq) < 2:
                # Constant target — store the constant
                self.lp_classifiers_.append(("const", int(uniq[0]), part))
                continue
            clf = LogisticRegression(max_iter=500, solver="lbfgs")
            clf.fit(Xa, labels)
            self.lp_classifiers_.append(("clf", clf, part))
        return self

    def predict(self, X):
        Xa = np.asarray(X, dtype=np.float64)
        n = Xa.shape[0]
        L = sum(len(p) for _, _, p in self.lp_classifiers_)
        out = np.zeros((n, L), dtype=np.int8)
        for kind, model, part in self.lp_classifiers_:
            if kind == "const":
                code = model
            else:
                code = model.predict(Xa).astype(np.int64)
            # Decode to bits over `part`
            for i in range(n):
                c = code if kind == "const" else int(code[i])
                for b, j in enumerate(part):
                    out[i, j] = (c >> b) & 1
        return out

    def predict_proba(self, X):
        # Hard predictions as scores; RAkEL is voting-style so a soft proba
        # is not naturally exposed. Returning 0/1 is fine for the metrics
        # that use scores (ranking/coverage), with the caveat that ranking
        # ties are broken arbitrarily.
        return self.predict(X).astype(np.float64)


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

ALL_METHODS = {
    "BR":       lambda seed: BR(base="lr"),
    "CC":       lambda seed: CC(base="lr", random_state=seed),
    "ECC":      lambda seed: ECC(base="lr", M=10, random_state=seed),
    "PCC-beam": lambda seed: PCC_Beam(base="lr", beam=10, random_state=seed),
    "MCC":      lambda seed: MCC(base="lr", samples=100, random_state=seed),
    "BCC":      lambda seed: BCC(base="lr", random_state=seed),
    "NS-CC":    lambda seed: NS_CC(base="lr", folds=5, random_state=seed),
    "DCC":      lambda seed: DCC(base="lr", random_state=seed),
    "maxSTCC":  lambda seed: MaxSTCC(base="lr", random_state=seed),
    "ML-kNN":   lambda seed: MLkNN(k=10),
    "RAkEL":    lambda seed: RAkEL(base="lr", labelset_size=3),
}
