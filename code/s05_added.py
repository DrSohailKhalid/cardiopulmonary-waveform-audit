"""Source reuse, provenance, withheld sound types, controls, and two exploratory models."""

import os
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

import hls_core as hc
import hls_eval as he

warnings.filterwarnings("ignore")
N = 145
P = lambda f: os.path.join(hc.OUT, f)


def masked(d, X, y, kind, t, train, test):
    """Nested evaluation on the locked outer folds, restricted to the cases in the two masks."""
    grp = d.trip if t == "T1" else d.comp
    fl = []
    for tr, te, _ in he.target(d, t):
        a, b = tr[train[tr]], te[test[te]]
        if len(b) == 0 or len(np.unique(y[a])) < 2:
            continue
        try:
            fl.append((a, b, he.inner(d, a, grp)))
        except ValueError:
            continue
    return he.nested(d, X, y, kind, t, folds=fl)[0]


def exploratory(X, kind, y, folds):
    """Fixed configurations; scores are the mean window probabilities of a recording."""
    Xw = X.reshape(N * he.NW, -1)
    p = np.full(N, np.nan)
    fid = np.full(N, -1)
    for f, (tr, te, _) in enumerate(folds):
        m = np.isin(he.widx, tr)
        yt = y[he.widx][m]
        if kind == "GB":
            mdl = HistGradientBoostingClassifier(
                max_iter=300,
                learning_rate=0.06,
                max_leaf_nodes=15,
                l2_regularization=1.0,
                class_weight="balanced",
                random_state=0,
            ).fit(Xw[m], yt)
        else:
            w = compute_sample_weight("balanced", yt)
            pick = np.random.default_rng(0).choice(
                np.arange(len(yt)), len(yt), replace=True, p=w / w.sum()
            )
            mdl = Pipeline(
                [
                    ("sc", StandardScaler()),
                    (
                        "m",
                        MLPClassifier(
                            hidden_layer_sizes=(128, 64),
                            alpha=1e-2,
                            max_iter=1500,
                            early_stopping=True,
                            n_iter_no_change=25,
                            random_state=0,
                        ),
                    ),
                ]
            ).fit(Xw[m][pick], yt[pick])
        q = np.isin(he.widx, te)
        s = mdl.predict_proba(Xw[q])[:, 1]
        ii = he.widx[q]
        for r in te:
            p[r] = s[ii == r].mean()
            fid[r] = f
    return p, fid


def main():
    """Writes oof_added.csv, oof_unseen_types.csv, and oof_exploratory.csv."""
    d = he.load()
    comp = pd.read_csv(P("mixture_provenance.csv")).computed.values.astype(bool)
    al = np.ones(N, bool)
    t0 = time.time()
    oo = []

    def run(name, ep, k, t, X, train, test):
        """Evaluates one condition and keeps the recordings that received a score."""
        o = masked(d, X, d.Y[ep], k, t, train, test)
        m = o.raw.notna().values
        oo.append(o[m].assign(analysis=name, target=t, endpoint=ep, model=k, component=d.comp[m]))
        print(
            name,
            ep,
            k,
            t,
            "n",
            int(m.sum()),
            "AUROC %.3f" % roc_auc_score(o.y[m], o.raw[m]),
            round(time.time() - t0),
            "s",
            flush=True,
        )

    amp = np.repeat(d.acq[:, None, :], 3, axis=1)
    keep = [i for i in range(101) if i not in range(88, 92)]
    x0 = hc.digest("Mix1", "H0108")
    free = np.array([x0 not in (d.H[i], d.L[i], d.M[i]) for i in range(N)])
    assert (~free).sum() == 4
    for ep in ("cardiac", "pulmonary"):
        src = d.heart if ep == "cardiac" else d.lung
        for k in ("LR", "SVM"):
            for t in ("T1", "T2"):
                run("recorded_only", ep, k, t, d.hand, ~comp, ~comp)
                run("level_normalized", ep, k, t, d.norm, al, al)
                run("isolated_source", ep, k, t, src, al, al)
            run("train_recorded_test_computed", ep, k, "T2", d.hand, ~comp, comp)
            run("train_recorded_test_computed_level_normalized", ep, k, "T2", d.norm, ~comp, comp)
            if ep == "pulmonary":
                run(
                    "train_computed_test_recorded", ep, k, "T2", d.hand, comp, ~comp
                )  # computed mixtures hold 4 cardiac-normal cases, too few for nested development
        run("amplitude_only", ep, "LR", "T2", amp, al, al)
        run("without_rms_features", ep, "LR", "T2", d.hand[:, :, keep], al, al)
        run("without_cross_role", ep, "LR", "T2", d.hand, free, free)
    c = [
        "analysis",
        "target",
        "endpoint",
        "model",
        "id",
        "component",
        "fold",
        "raw",
        "cal",
        "lab",
        "thr",
        "y",
    ]
    pd.concat(oo)[c].to_csv(P("oof_added.csv"), index=False)
    # every abnormal type is removed from development and scored against the held-out normal cases
    rows = []
    y = d.yl
    for k in ("LR", "SVM"):
        for typ in sorted(set(d.lt) - {"Normal"}):
            fl = [
                (a, te[(d.lt[te] == "Normal") | (d.lt[te] == typ)], he.inner(d, a, d.comp))
                for tr, te, _ in he.target(d, "T2")
                for a in [tr[d.lt[tr] != typ]]
            ]
            o = he.nested(d, d.hand, y, k, "T2", folds=fl)[0]
            m = o.raw.notna().values
            rows.append(
                o[m].assign(model=k, withheld_type=typ, component=d.comp[m], lung_type=d.lt[m])
            )
            print("withheld", typ, k, "AUROC %.3f" % roc_auc_score(y[m], o.raw[m]), flush=True)
    pd.concat(rows)[
        ["model", "withheld_type", "id", "component", "lung_type", "fold", "raw", "y"]
    ].to_csv(P("oof_unseen_types.csv"), index=False)
    lm = d.logmel.astype(float)
    summ = np.concatenate([lm.mean(3), lm.std(3), np.abs(np.diff(lm, axis=3)).mean(3)], axis=2)
    rows = []
    for nm, X in (("GB", d.hand), ("MLP", summ)):
        for ep in d.Y:
            for t in ("T1", "T2"):
                p, fid = exploratory(X, nm, d.Y[ep], list(he.target(d, t)))
                rows.append(
                    pd.DataFrame(
                        dict(
                            target=t,
                            endpoint=ep,
                            model=nm,
                            id=d.ids,
                            component=d.comp,
                            fold=fid,
                            raw=p,
                            y=d.Y[ep],
                        )
                    )
                )
                print(nm, ep, t, "AUROC %.3f" % roc_auc_score(d.Y[ep], p), flush=True)
    pd.concat(rows).to_csv(P("oof_exploratory.csv"), index=False)


if __name__ == "__main__":
    main()
