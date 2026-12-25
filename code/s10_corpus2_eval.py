"""Five-class evaluation of the second corpus under random and component-grouped folds.

random       stratified folds over files, as in most studies of this corpus (five folds)
component    stratified group folds over the components of linked files
look-up      no model: a test file receives the class of the development file with the largest rho

The features, grids, and two inner folds are those of the primary analysis. The inner folds use
the same unit as the outer folds.
"""

import json
import os
import time
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.signal import resample_poly
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

import hls_eval as he
import s02_features as sf
import s09_corpus2_audit as ca
from hls_boot import Boot, limits

warnings.filterwarnings("ignore")
K = 5  # outer folds
TAU = ca.TAU  # correlation above which two files are linked
SEEDS = 20  # repeated partitions
P = ca.P


def signal4k(x):
    """Signal resampled from 8 to 4 kHz with an anti-aliasing filter and mean-centered.

    The feature definitions of the primary analysis then apply without a change.
    """
    v = resample_poly(x.astype(float) / 32768, 1, 2).astype(np.float32)
    return v - v.mean()


def load():
    """File table, class labels, correlations, pairs with a shared excerpt, and decoded audio.

    All of them are in the same order, which is verified by the digests.
    """
    T, X = ca.corpus()
    q = pd.read_csv(P("corpus2_files.csv"))
    assert (q.file == T.file).all() and (q.sha256_pcm == T.sha256_pcm).all()
    V = ca.square()
    assert len(V) == len(q)
    ix = {f: i for i, f in enumerate(q.file)}
    S = pd.read_csv(P("corpus2_shared_excerpts.csv"))
    S = np.array([(ix[a], ix[b]) for a, b in zip(S.file_1, S.file_2)])
    return q, q["class"].values, V, S, X


def split(y, group, seed, k):
    """Folds (development, test) over files, or over the components given in group."""
    s = (StratifiedKFold if group is None else StratifiedGroupKFold)(
        k, shuffle=True, random_state=seed
    )
    return list(s.split(np.zeros(len(y)), y, group))


def nested(H, y, group, kind, tr, te):
    """One outer fold: grid search over two inner folds, refit, and prediction."""
    best = -1
    inner = split(y[tr], None if group is None else group[tr], 0, 2)
    for hp in he.GRID[kind]:
        o = np.empty(len(tr), object)
        for a, b in inner:
            o[b] = he.build(kind, hp).fit(H[tr[a]], y[tr[a]]).predict(H[tr[b]])
        s = balanced_accuracy_score(y[tr], o)
        if s > best:
            best, hb = s, hp
    return he.build(kind, hb).fit(H[tr], y[tr]).predict(H[te]), dict(hp=hb, inner=float(best))


def accuracy(b, ok, w=None):
    """Accuracy over files, or mean over components (w="component"), with all bootstrap draws."""
    m = ~np.isnan(ok)
    n = np.bincount(b.ix[m], minlength=len(b.u)).astype(float)
    s = np.bincount(b.ix[m], ok[m], len(b.u))
    if w == "component":
        s, n = np.where(n > 0, s / np.maximum(n, 1), 0), (n > 0).astype(float)
    d = b.W @ n
    v = np.where(d > 0, b.W @ s / np.where(d > 0, d, 1), np.nan)
    return s.sum() / n.sum(), v


def main():
    """Writes the predictions, the settings, the repeated partitions, and the features."""
    T, y, V, S, X = load()
    K_, g, _ = ca.linked(V, TAU, S)
    assert (g == T.component.values).all()
    n = len(y)
    t0 = time.time()
    H = np.stack(Parallel(2)(delayed(lambda x: sf.handcrafted(signal4k(x)))(x) for x in X))
    assert H.shape == (n, 101) and np.isfinite(H).all()
    f = np.array(list(T.file), dtype="U16")
    np.savez_compressed(P("corpus2_features.npz"), files=f, hand=H)
    top = max(len(x) for x in X) // 2
    L = np.stack([sf.logmel(np.resize(signal4k(x), top)) for x in X]).astype(np.float32)
    np.savez_compressed(P("corpus2_logmel.npz"), files=f, logmel=L)
    print(
        "features", H.shape, "log-Mel", L.shape
    )  # shorter files are repeated to the length of the longest
    oof, info = [], {}
    for unit, group in (("random", None), ("component", g)):
        F = split(y, group, 0, K)
        fold = np.full(n, -1)
        E = np.zeros(n, bool)
        lu = np.empty(n, object)
        for f, (tr, te) in enumerate(F):
            fold[te] = f
            E[te] = K_[np.ix_(te, tr)].any(1)
            lu[te] = y[tr][V[np.ix_(te, tr)].argmax(1)]
        assert (fold >= 0).all() and (unit == "random" or not E.any())
        T["fold_" + unit] = fold
        pred = {"lookup": lu}
        for kind in ("LR", "SVM"):
            r = Parallel(2)(delayed(nested)(H, y, group, kind, tr, te) for tr, te in F)
            p = np.empty(n, object)
            for (tr, te), (q, _) in zip(F, r):
                p[te] = q
            pred[kind] = p
            info[f"{unit}|{kind}"] = [i for _, i in r]
            print(
                unit,
                kind,
                "accuracy %.3f" % (p == y).mean(),
                [tuple(i["hp"].values()) for _, i in r],
                round(time.time() - t0),
                "s",
                flush=True,
            )
        for k, p in pred.items():
            oof.append(
                pd.DataFrame(
                    {
                        "unit": unit,
                        "model": k,
                        "file": T.file,
                        "component": g,
                        "class": y,
                        "fold": fold,
                        "exposed": E,
                        "predicted": p,
                    }
                )
            )
    O = pd.concat(oof)
    O.to_csv(P("corpus2_oof.csv"), index=False)
    T.to_csv(P("corpus2_files.csv"), index=False)
    json.dump(info, open(P("corpus2_models.json"), "w"), indent=0, default=str)

    # 20 partitions with the fixed L2 model; component grouping at several linking thresholds
    def fixed(group, s):
        """Accuracy and macro recall of the fixed L2 model for one partition into five folds."""
        p = np.empty(n, object)
        for tr, te in split(y, group, s, K):
            p[te] = he.build("L2", None).fit(H[tr], y[tr]).predict(H[te])
        return (p == y).mean(), balanced_accuracy_score(y, p)

    J = [("random", np.nan, None)] + [("component", t, ca.linked(V, t, S)[1]) for t in ca.LEVELS]
    R = Parallel(2)(
        delayed(lambda u, t, c, s: (u, t, s, *fixed(c, s)))(u, t, c, s)
        for u, t, c in J
        for s in range(SEEDS)
    )
    R = pd.DataFrame(R, columns=["unit", "threshold", "seed", "accuracy", "macro_recall"])
    R.to_csv(P("corpus2_partitions.csv"), index=False)
    print(
        R.groupby(["unit", "threshold"], dropna=False)
        .accuracy.agg(["median", "min", "max"])
        .round(3)
        .to_string(),
        round(time.time() - t0),
        "s",
        flush=True,
    )


def intervals():
    """Accuracy with bootstrap intervals by fold type, linked files, class, and component weight."""
    O = pd.concat(
        [
            pd.read_csv(P(f))
            for f in ("corpus2_oof.csv", "corpus2_oof_cnn.csv")
            if os.path.exists(P(f))
        ]
    )
    T = pd.read_csv(P("corpus2_files.csv"))
    b = Boot(T.component.values, 20261224)
    y = T["class"].values
    rows = []
    add = lambda u, m, s, k, v, d: rows.append(
        dict(
            unit=u,
            model=m,
            subset=s,
            files=int(k),
            value=v,
            lo=limits(d)[0],
            hi=limits(d)[1],
            valid=limits(d)[2],
        )
    )
    for m in O.model.unique():
        ok, ex = {}, {}
        for u in ("random", "component"):
            q = O[(O.unit == u) & (O.model == m)]
            assert (q.file.values == T.file.values).all()
            ok[u] = (q.predicted.values == y).astype(float)
            ex[u] = q.exposed.values.astype(bool)
        for s, w in (("all files", None), ("mean over components", "component")):
            r = {u: accuracy(b, ok[u], w) for u in ok}
            for u in ok:
                add(u, m, s, len(y), *r[u])
            add(
                "random minus component",
                m,
                s,
                len(y),
                r["random"][0] - r["component"][0],
                r["random"][1] - r["component"][1],
            )
        r = [accuracy(b, np.where(e, ok["random"], np.nan)) for e in (ex["random"], ~ex["random"])]
        for s, e, v in (
            ("linked file in development", ex["random"], r[0]),
            ("no linked file in development", ~ex["random"], r[1]),
        ):
            add("random", m, s, e.sum(), *v)
        for u in ok:
            for c in ca.CLASSES:
                add(
                    u,
                    m,
                    "recall " + c,
                    (y == c).sum(),
                    *accuracy(b, np.where(y == c, ok[u], np.nan)),
                )
    I = pd.DataFrame(rows)
    I.to_csv(P("corpus2_results.csv"), index=False)
    return I


if __name__ == "__main__":
    main()
    print(intervals().round(3).to_string())
