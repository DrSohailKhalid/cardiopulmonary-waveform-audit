"""Folds, nested model selection, calibration, thresholds, and performance measures.

T1 groups by nominal triplet, T2 groups by dependency component, and T3 holds out one
auscultation site per fold. Everything that is estimated (standardization, class weights,
hyperparameters, calibration map, threshold) uses the development partition of the outer fold only.
"""

import os
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    matthews_corrcoef,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import hls_core as hc

# hides library warnings, mainly on the penalty argument that scikit-learn 1.8 marks as deprecated
warnings.filterwarnings("ignore")
N, NW = 145, 3  # mixed recordings, windows per recording
widx = np.repeat(np.arange(N), NW)  # recording of every window


class Data:
    """Container for the labels, digests, components, and features of the 145 cases."""

    pass


def load(features=True):
    """Metadata, digests, components, and (features=True) the arrays of features.npz."""
    d = Data()
    mix = hc.load_meta()
    d.mix = mix
    d.ids = np.array(list(mix["Mixed Sound ID"]), dtype=object)
    if features:
        f = np.load(os.path.join(hc.OUT, "features.npz"))
        assert list(f["ids"]) == list(d.ids)
        d.hand, d.logmel, d.acq, d.norm, d.heart, d.lung = (
            f[k] for k in ("hand", "logmel", "acq", "norm", "heart", "lung")
        )
    d.yh = (mix["Heart Sound Type"] != "Normal").astype(int).values
    d.yl = (mix["Lung Sound Type"] != "Normal").astype(int).values
    d.Y = {"cardiac": d.yh, "pulmonary": d.yl}
    d.strat = np.array([f"{a}{b}" for a, b in zip(d.yh, d.yl)])
    dg = {
        (r, n): hc.digest(r, n)
        for r, col in (
            ("Mix1", "Heart Sound ID"),
            ("Mix2", "Lung Sound ID"),
            ("Mix3", "Mixed Sound ID"),
        )
        for n in mix[col]
    }
    d.H = [dg[("Mix1", i)] for i in mix["Heart Sound ID"]]
    d.L = [dg[("Mix2", i)] for i in mix["Lung Sound ID"]]
    d.M = [dg[("Mix3", i)] for i in mix["Mixed Sound ID"]]
    d.comp, d.sizes = hc.components([{h, l, m} for h, l, m in zip(d.H, d.L, d.M)])
    d.trip = np.array(["M0111" if i == "M0126" else i for i in d.ids])
    d.site, d.ht, d.lt = (
        np.array(list(mix[c]), dtype=object)
        for c in ("Location", "Heart Sound Type", "Lung Sound Type")
    )
    return d


def outer(d, group, seed=0, k=3):
    """Outer folds (development, test), stratified by joint label and grouped."""
    return list(
        StratifiedGroupKFold(k, shuffle=True, random_state=seed).split(np.zeros(N), d.strat, group)
    )


def inner(d, tr, group, seed=0):
    """Inner fold (0 or 1) of every development recording, stratified and grouped."""
    ia = np.zeros(len(tr), int)
    for a, (_, b) in enumerate(
        StratifiedGroupKFold(2, shuffle=True, random_state=seed).split(
            np.zeros(len(tr)), d.strat[tr], group[tr]
        )
    ):
        ia[b] = a
    return ia


def target(d, name, seed=0):
    """Yields (train, test, inner fold index) for T1, T2 or T3."""
    if name == "T1":
        for tr, te in outer(d, d.trip, seed):
            yield tr, te, inner(d, tr, d.trip, 0)
    elif name == "T2":
        for tr, te in outer(d, d.comp, seed):
            yield tr, te, inner(d, tr, d.comp, 0)
    elif name == "T3":
        for s in sorted(set(d.site)):
            te = np.where(d.site == s)[0]
            tr = np.where(d.site != s)[0]
            yield tr, te, inner(d, tr, d.comp, 0)


# settings compared in the inner folds
GRID = {
    "LR": [dict(C=c, l1_ratio=r) for c in (0.01, 0.1, 1, 10) for r in (0.0, 0.5, 1.0)],
    "SVM": [dict(C=c, gamma=g) for c in (0.1, 1, 10) for g in ("scale", 0.01, 0.1)],
}


def build(kind, hp):
    """Standardization and a class-balanced model: LR (elastic net), L2 (fixed), or SVM (RBF)."""
    if kind == "LR":
        m = LogisticRegression(
            penalty="elasticnet",
            solver="saga",
            max_iter=8000,
            class_weight="balanced",
            C=hp["C"],
            l1_ratio=hp["l1_ratio"],
            random_state=0,
        )
    elif kind == "L2":
        m = LogisticRegression(
            penalty="l2",
            solver="lbfgs",
            C=1.0,
            class_weight="balanced",
            max_iter=5000,
            random_state=0,
        )
    else:
        m = SVC(kernel="rbf", C=hp["C"], gamma=hp["gamma"], class_weight="balanced", random_state=0)
    return Pipeline([("sc", StandardScaler()), ("m", m)])


def rec_scores(m, kind, Xw, ids):
    """Recording score = mean window score (log-odds for the SVM, probability for LR)."""
    sel = np.isin(widx, ids)
    s = m.decision_function(Xw[sel]) if kind == "SVM" else m.predict_proba(Xw[sel])[:, 1]
    ii = widx[sel]
    return np.array([s[ii == r].mean() for r in ids])


def fit(kind, hp, Xw, y, ids):
    """Model fitted to all windows of the recordings ids."""
    sel = np.isin(widx, ids)
    return build(kind, hp).fit(Xw[sel], y[widx][sel])


def threshold(p, y):
    """Threshold on p with the highest balanced accuracy; ties go to the value closest to 0.5."""
    best, bt = -1, 0.5
    for t in np.unique(np.round(p, 3)):
        b = balanced_accuracy_score(y, (p >= t).astype(int))
        if b > best or (b == best and abs(t - 0.5) < abs(bt - 0.5)):
            best, bt = b, t
    return float(bt)


def nested_fold(X, y, kind, tr, te, ia, grid):
    """One outer fold: grid search over the inner folds, logistic calibration, threshold, and refit.

    The setting with the highest pooled inner AUROC is used. The calibration map and the threshold
    are fitted to its out-of-fold scores from the inner folds.
    """
    Xw = X.reshape(N * NW, -1)
    bs = -1
    for hp in grid:
        o = np.full(len(tr), np.nan)
        for k in np.unique(ia):
            itr, ite = tr[ia != k], tr[ia == k]
            if len(np.unique(y[itr])) < 2 or len(ite) == 0:
                continue
            o[ia == k] = rec_scores(fit(kind, hp, Xw, y, itr), kind, Xw, ite)
        ok = ~np.isnan(o)
        s = (
            roc_auc_score(y[tr][ok], o[ok])
            if ok.sum() > 1 and len(np.unique(y[tr][ok])) > 1
            else 0.5
        )
        if s > bs:
            bs, best, bo = s, hp, o.copy()
    ok = ~np.isnan(bo)
    cl = LogisticRegression(max_iter=2000).fit(bo[ok].reshape(-1, 1), y[tr][ok])
    cf = lambda q: cl.predict_proba(np.asarray(q).reshape(-1, 1))[:, 1]
    t = threshold(cf(bo[ok]), y[tr][ok])
    m = fit(kind, best, Xw, y, tr)
    r = rec_scores(m, kind, Xw, te)
    p = cf(r)
    return dict(
        te=te,
        raw=r,
        cal=p,
        lab=(p >= t).astype(int),
        t=t,
        hp=best,
        inner=float(bs),
        slope=float(cl.coef_[0, 0]),
        icpt=float(cl.intercept_[0]),
    )


def nested(d, X, y, kind, tname, seed=0, jobs=2, grid=None, folds=None):
    """Nested evaluation over all outer folds: out-of-fold table and settings of the fold models."""
    folds = list(target(d, tname, seed)) if folds is None else folds
    res = Parallel(jobs)(
        delayed(nested_fold)(X, y, kind, tr, te, ia, grid or GRID[kind]) for tr, te, ia in folds
    )
    out = pd.DataFrame(dict(id=d.ids, fold=-1, raw=np.nan, cal=np.nan, lab=-1, thr=np.nan, y=y))
    for f, r in enumerate(res):
        out.loc[r["te"], "fold"] = f
        for c in ("raw", "cal", "lab"):
            out.loc[r["te"], c] = r[c]
        out.loc[r["te"], "thr"] = r["t"]
    return out, [{k: v for k, v in r.items() if k not in ("te", "raw", "cal", "lab")} for r in res]


def fixed(d, X, y, folds, kind="L2"):
    """Out-of-fold scores of a model without tuning, and the test fold of every recording."""
    Xw = X.reshape(N * NW, -1)
    s = np.full(N, np.nan)
    fid = np.full(N, -1)
    for f, fo in enumerate(folds):
        tr, te = fo[0], fo[1]
        if len(np.unique(y[tr])) < 2:
            continue
        s[te] = rec_scores(fit(kind, None, Xw, y, tr), kind, Xw, te)
        fid[te] = f
    return s, fid


def foldwise(y, s, fid):
    """Fold-wise AUROC weighted by the number of abnormal-normal pairs in each fold."""
    w = a = 0.0
    for f in np.unique(fid[fid >= 0]):
        m = (fid == f) & ~np.isnan(s)
        if len(np.unique(y[m])) < 2:
            continue
        q = (y[m] == 1).sum() * (y[m] == 0).sum()
        w += q
        a += q * roc_auc_score(y[m], s[m])
    return a / w if w else np.nan


def metrics(o):
    """Performance measures of one out-of-fold table; class 1 is abnormal."""
    y, raw, cal, lab, fid = (o[c].values for c in ("y", "raw", "cal", "lab", "fold"))
    lab = lab.astype(int)
    tn, fp, fn, tp = confusion_matrix(y, lab, labels=[0, 1]).ravel()
    return dict(
        n=len(y),
        auroc=roc_auc_score(y, raw),
        auroc_fold=foldwise(y, raw, fid),
        ap_abn=average_precision_score(y, raw),
        ap_norm=average_precision_score(1 - y, -raw),
        bacc=balanced_accuracy_score(y, lab),
        sens=tp / (tp + fn),
        spec=tn / (tn + fp),
        mcc=matthews_corrcoef(y, lab),
        brier=brier_score_loss(y, cal),
        tn=tn,
        fp=fp,
        fn=fn,
        tp=tp,
    )
