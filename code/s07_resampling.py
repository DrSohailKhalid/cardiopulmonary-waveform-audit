"""Analyses that need many refits, all with one fixed class-balanced L2 logistic model (C = 1).

Repeated partitions (20 seeds), permutation within the test folds (1,000 draws), and the
leave-pair-out AUROC at the level of components.
"""

import os
import time
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score

import hls_core as hc
import hls_eval as he

warnings.filterwarnings("ignore")
N = 145
P = lambda f: os.path.join(hc.OUT, f)


def main():
    """Writes repeated_partitions.csv, permutation_null.csv, and leave_pair_out.csv."""
    d = he.load()
    comp = pd.read_csv(P("mixture_provenance.csv")).computed.values.astype(bool)
    t0 = time.time()

    def partition(ep, t, s):
        """AUROC for one partition with the mixture and with the isolated source as input."""
        fl = he.outer(d, d.trip if t == "T1" else d.comp, s)
        y = d.Y[ep]
        out = []
        for inp, X in (
            ("mixture", d.hand),
            ("isolated source", d.heart if ep == "cardiac" else d.lung),
        ):
            r, f = he.fixed(d, X, y, fl)
            o = dict(
                endpoint=ep,
                target=t,
                seed=s,
                input=inp,
                auroc=roc_auc_score(y, r),
                auroc_fold=he.foldwise(y, r, f),
            )
            if inp == "mixture":
                o.update(
                    computed=roc_auc_score(y[comp], r[comp]),
                    recorded=roc_auc_score(y[~comp], r[~comp]),
                )
            out.append(o)
        return out

    R = pd.DataFrame(
        sum(
            Parallel(2)(
                delayed(partition)(ep, t, s) for ep in d.Y for t in ("T1", "T2") for s in range(20)
            ),
            [],
        )
    )
    R.to_csv(P("repeated_partitions.csv"), index=False)
    print(
        R.groupby(["input", "endpoint", "target"])
        .auroc.agg(["median", "min", "max"])
        .round(3)
        .to_string(),
        round(time.time() - t0),
        "s",
        flush=True,
    )
    F2 = he.outer(d, d.comp, 0)
    rows = []
    for ep, sd in (("cardiac", 20260924), ("pulmonary", 20260925)):
        y = d.Y[ep]
        obs = roc_auc_score(y, he.fixed(d, d.hand, y, F2)[0])
        rng = np.random.default_rng(sd)
        Y = []
        for _ in range(1000):
            yp = y.copy()
            for _, te in F2:
                yp[te] = rng.permutation(yp[te])
            Y.append(yp)
        v = Parallel(2)(
            delayed(lambda q: roc_auc_score(q, he.fixed(d, d.hand, q, F2)[0]))(q) for q in Y
        )
        rows += [dict(endpoint=ep, draw=-1, auroc=obs)] + [
            dict(endpoint=ep, draw=i, auroc=a) for i, a in enumerate(v)
        ]
        print(
            "permutation",
            ep,
            "observed %.3f mean %.3f" % (obs, np.mean(v)),
            round(time.time() - t0),
            "s",
            flush=True,
        )
    pd.DataFrame(rows).to_csv(
        P("permutation_null.csv"), index=False
    )  # draw -1 is the observed value
    X = d.hand.reshape(N * 3, -1)
    cs = sorted(set(d.comp))
    mem = {c: np.where(d.comp == c)[0] for c in cs}

    def pair(ep, a, b):
        """Withholds components a and b, refits, and scores the pairs that they form."""
        y = d.Y[ep]
        out = np.concatenate([mem[a], mem[b]]) if a != b else mem[a]
        tr = np.setdiff1d(np.arange(N), out)
        if len(np.unique(y[tr])) < 2:
            return []
        s = dict(zip(out, he.rec_scores(he.fit("L2", None, X, y, tr), "L2", X, out)))
        prs = [(i, j) for i in mem[a] for j in mem[b]] + (
            [(i, j) for i in mem[b] for j in mem[a]] if a != b else []
        )
        return [
            (ep, i, j, 1.0 if s[j] > s[i] else 0.5 if s[j] == s[i] else 0.0)
            for i, j in prs
            if y[i] == 0 and y[j] == 1
        ]

    out = []
    for ep in d.Y:
        y = d.Y[ep]
        has = lambda c, v: (y[mem[c]] == v).any()
        jobs = [
            (a, b)
            for k, a in enumerate(cs)
            for b in cs[k:]
            if (has(a, 0) and has(b, 1)) or (has(b, 0) and has(a, 1))
        ]
        r = sum(Parallel(2)(delayed(pair)(ep, a, b) for a, b in jobs), [])
        assert len(r) == (y == 0).sum() * (y == 1).sum()
        out += r
        print(
            "leave-pair-out",
            ep,
            "%.3f" % np.mean([q[3] for q in r]),
            len(jobs),
            "fits",
            round(time.time() - t0),
            "s",
            flush=True,
        )
    pd.DataFrame(out, columns=["endpoint", "normal", "abnormal", "win"]).to_csv(
        P("leave_pair_out.csv"), index=False
    )


if __name__ == "__main__":
    main()
