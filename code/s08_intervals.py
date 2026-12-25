"""Bootstrap intervals, source exposure, withheld types, fold diagnostics, and calibration."""

import json
import os

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

import hls_core as hc
import hls_eval as he
from hls_boot import Boot, diff, limits

P = lambda f: os.path.join(hc.OUT, f)
N = 145
EP = ("cardiac", "pulmonary")
MM = ("LR", "SVM")


def main():
    """Writes intervals, exposure, unseen_types, fold_diagnostics, and calibration."""
    d = he.load(features=False)
    ix = {m: i for i, m in enumerate(d.ids)}
    comp = pd.read_csv(P("mixture_provenance.csv")).computed.values.astype(bool)

    def full(g):
        """Scores as an array over all 145 cases; NaN where a case has no score."""
        s = np.full(N, np.nan)
        s[[ix[i] for i in g.id]] = g.raw.values
        return s

    o = pd.read_csv(P("oof_predictions.csv"))
    S = {k: full(g) for k, g in o.groupby(["target", "endpoint", "model"])}
    X = {
        k: full(g)
        for k, g in pd.read_csv(P("oof_added.csv")).groupby(
            ["analysis", "target", "endpoint", "model"]
        )
    }
    A = {
        k: full(g)
        for f in ("oof_exploratory.csv", "oof_cnn.csv")
        if os.path.exists(P(f))
        for k, g in pd.read_csv(P(f)).groupby(["target", "endpoint", "model"])
    }
    rows = []
    add = lambda an, sub, t, ep, m, r: rows.append(
        dict(
            analysis=an,
            subset=sub,
            target=t,
            endpoint=ep,
            model=m,
            value=r[0],
            lo=r[1],
            hi=r[2],
            valid=r[3],
        )
    )
    b = Boot(d.comp, 20260730)
    first = True  # primary intervals: a new set of draws per estimate
    for m in MM:
        for t in ("T1", "T2", "T3"):
            for ep in EP:
                if not first:
                    b.draw()
                first = False
                add("primary", "all", t, ep, m, b.ci(d.Y[ep], S[(t, ep, m)]))
    B = Boot(d.comp, 20260924)
    ci = lambda ep, s, mask=None: B.ci(
        d.Y[ep], s, mask
    )  # one common set of draws for every other interval
    for ep in EP:
        for m in MM:
            add(
                "mixture as input",
                "all",
                "T1 minus T2",
                ep,
                m,
                diff(ci(ep, S[("T1", ep, m)]), ci(ep, S[("T2", ep, m)])),
            )
            u, v = (ci(ep, X[("isolated_source", t, ep, m)]) for t in ("T1", "T2"))
            for t, r in (("T1", u), ("T2", v), ("T1 minus T2", diff(u, v))):
                add("isolated source as input", "all", t, ep, m, r)
            for t in ("T1", "T2"):
                for an, s in (
                    ("original audio", S[(t, ep, m)]),
                    ("level-normalized", X[("level_normalized", t, ep, m)]),
                ):
                    c, r = ci(ep, s, comp), ci(ep, s, ~comp)
                    add(an, "computed", t, ep, m, c)
                    add(an, "recorded", t, ep, m, r)
                    add(an, "computed minus recorded", t, ep, m, diff(c, r))
                n = ci(ep, X[("level_normalized", t, ep, m)])
                add("level-normalized", "all", t, ep, m, n)
                add(
                    "level-normalized minus original",
                    "all",
                    t,
                    ep,
                    m,
                    diff(n, ci(ep, S[(t, ep, m)])),
                )
                add(
                    "developed and tested on recorded",
                    "recorded",
                    t,
                    ep,
                    m,
                    ci(ep, X[("recorded_only", t, ep, m)]),
                )
            for k, sub in (
                ("train_recorded_test_computed", "computed"),
                ("train_recorded_test_computed_level_normalized", "computed"),
                ("train_computed_test_recorded", "recorded"),
            ):
                if (k, "T2", ep, m) in X:
                    add(k, sub, "T2", ep, m, ci(ep, X[(k, "T2", ep, m)]))
        for m in ("GB", "MLP", "CNN"):
            if ("T1", ep, m) in A:
                u, v = ci(ep, A[("T1", ep, m)]), ci(ep, A[("T2", ep, m)])
                for t, r in (("T1", u), ("T2", v), ("T1 minus T2", diff(u, v))):
                    add("mixture as input", "all", t, ep, m, r)
        for k in ("amplitude_only", "without_rms_features", "without_cross_role"):
            add(k, "all", "T2", ep, "LR", ci(ep, X[(k, "T2", ep, "LR")]))
        q = pd.read_csv(P("leave_pair_out.csv")).query("endpoint == @ep")
        v = B.ratio(B.ix[q.abnormal.values], B.ix[q.normal.values], q.win.values)
        add("leave-pair-out", "all", "component", ep, "L2", (q.win.mean(), *limits(v)))
    I = pd.DataFrame(rows)
    I.to_csv(P("intervals.csv"), index=False)
    print(len(I), "intervals; fewest valid draws", I.valid.min())
    # source exposure of the T1 test recordings; samples_exposed counts the cases in which both
    # mixtures are computed, so that the shared samples are contained in both classifier inputs
    rows = []
    for ep, src in (("cardiac", d.H), ("pulmonary", d.L)):
        y = d.Y[ep]
        E, C = np.zeros(N, bool), np.zeros(N, bool)
        for tr, te, _ in he.target(d, "T1"):
            a, c = {src[i] for i in tr}, {src[i] for i in tr if comp[i]}
            for i in te:
                E[i] = src[i] in a
                C[i] = comp[i] and src[i] in c
        for inp in ("isolated source", "mixture"):
            for m in MM:
                s = S[("T1", ep, m)] if inp == "mixture" else X[("isolated_source", "T1", ep, m)]
                u, v = ci(ep, s, E), ci(ep, s, ~E)
                w = diff(u, v)
                rows.append(
                    dict(
                        input=inp,
                        endpoint=ep,
                        model=m,
                        exposed=int(E.sum()),
                        exposed_normal=int((y[E] == 0).sum()),
                        unexposed=int((~E).sum()),
                        unexposed_normal=int((y[~E] == 0).sum()),
                        samples_exposed=int(C.sum()),
                        auc_exposed=u[0],
                        e_lo=u[1],
                        e_hi=u[2],
                        auc_unexposed=v[0],
                        u_lo=v[1],
                        u_hi=v[2],
                        diff=w[0],
                        d_lo=w[1],
                        d_hi=w[2],
                        valid=w[3],
                    )
                )
    pd.DataFrame(rows).to_csv(P("exposure.csv"), index=False)
    # withheld against known pulmonary sound types on identical test recordings
    un = pd.read_csv(P("oof_unseen_types.csv"))
    rows = []
    for m in MM:
        for ty in sorted(set(un.withheld_type)):
            w = full(un[(un.model == m) & (un.withheld_type == ty)])
            k = ~np.isnan(w)
            u, v = ci("pulmonary", S[("T2", "pulmonary", m)], k), ci("pulmonary", w)
            z = diff(u, v)
            rows.append(
                dict(
                    model=m,
                    type=ty,
                    n_type=int((d.lt == ty).sum()),
                    components=len(set(d.comp[d.lt == ty])),
                    known=u[0],
                    k_lo=u[1],
                    k_hi=u[2],
                    withheld=v[0],
                    w_lo=v[1],
                    w_hi=v[2],
                    loss=z[0],
                    l_lo=z[1],
                    l_hi=z[2],
                    valid=z[3],
                )
            )
    U = pd.DataFrame(rows)
    U.to_csv(P("unseen_types.csv"), index=False)
    print(U.groupby("model")[["known", "withheld", "loss"]].mean().round(3).to_string())
    # fold diagnostics, prevalence forecast, calibration
    fm = json.load(open(P("fold_models.json")))
    rows = []
    for (t, ep, m), g in o.groupby(["target", "endpoint", "model"]):
        for f, h in g.groupby("fold"):
            q = fm[f"{t}|{ep}|{m}"][int(f)]
            rows.append(
                dict(
                    target=t,
                    endpoint=ep,
                    model=m,
                    fold=int(f),
                    n=len(h),
                    normal=int((h.y == 0).sum()),
                    normal_components=h.component[h.y == 0].nunique(),
                    configuration=json.dumps(q["hp"]),
                    score_range=h.raw.max() - h.raw.min(),
                    calibration_slope=q["slope"],
                    threshold=h.thr.iloc[0],
                    auroc=roc_auc_score(h.y, h.raw) if h.y.nunique() > 1 else np.nan,
                    inner_auroc=q["inner"],
                    site=d.site[ix[h.id.iloc[0]]] if t == "T3" else "",
                )
            )
    F = pd.DataFrame(rows)
    F["near_constant"] = F.score_range < 0.011
    F.to_csv(P("fold_diagnostics.csv"), index=False)
    s = np.sort(F.score_range)
    print(
        "near-constant fold models",
        int(F.near_constant.sum()),
        "of",
        len(F),
        "largest of these %.4f, next range %.4f"
        % (s[F.near_constant.sum() - 1], s[F.near_constant.sum()]),
    )
    rows = []
    for t in ("T1", "T2", "T3"):
        for ep in EP:
            y = d.Y[ep]
            p = np.zeros(N)
            for tr, te, _ in he.target(d, t):
                p[te] = y[tr].mean()
            rows.append(
                dict(
                    target=t,
                    endpoint=ep,
                    model="prevalence",
                    auroc=roc_auc_score(y, p),
                    ap_norm=average_precision_score(1 - y, -p),
                    brier=brier_score_loss(y, p),
                    mean_p=p.mean(),
                    observed=y.mean(),
                    p_min=p.min(),
                    p_max=p.max(),
                )
            )
            for m in MM:
                g = o[(o.target == t) & (o.endpoint == ep) & (o.model == m)]
                q = np.clip(g.cal.values, 1e-9, 1 - 1e-9)
                z = logit(q)
                sd = z.std()
                f = LogisticRegression(C=np.inf, max_iter=10000, tol=1e-10).fit(
                    ((z - z.mean()) / sd)[:, None], g.y
                )
                rows.append(
                    dict(
                        target=t,
                        endpoint=ep,
                        model=m,
                        auroc=roc_auc_score(g.y, g.raw),
                        ap_norm=average_precision_score(1 - g.y, -g.raw),
                        brier=brier_score_loss(g.y, g.cal),
                        mean_p=g.cal.mean(),
                        observed=g.y.mean(),
                        p_min=g.cal.min(),
                        p_max=g.cal.max(),
                        slope=f.coef_[0, 0] / sd,
                    )
                )
    pd.DataFrame(rows).to_csv(P("calibration.csv"), index=False)


if __name__ == "__main__":
    main()
