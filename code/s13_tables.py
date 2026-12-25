"""Tables of the supplementary material as LaTeX fragments; the values are read from the result files."""

import json
import os

import pandas as pd
from sklearn.metrics import roc_auc_score

D = os.environ.get("HLS_OUT", "results")
T = os.environ.get("HLS_TAB", "tables")
R = lambda f: pd.read_csv(os.path.join(D, f))
NAME = {
    "LR": "LR",
    "SVM": "RBF-SVM",
    "GB": "Gradient boosting",
    "MLP": "Perceptron",
    "CNN": "CNN",
    "prevalence": "Prevalence",
}
EP = (("cardiac", "Cardiac endpoint"), ("pulmonary", "Pulmonary endpoint"))


def num(v, k=3):
    """Number with k decimals and a typographic minus sign; n/a if missing."""
    if pd.isna(v):
        return "n/a"
    s = f"{abs(v):.{k}f}"
    return f"$-{s}$" if v < 0 and float(s) != 0 else s


def iv(r, sep="--"):
    """Estimate with its 95% interval."""
    return f"{num(r.value)} ({num(r.lo)}{sep}{num(r.hi)})"


def dv(r):
    """Difference with its 95% interval; the limits are joined by 'to' because they can be negative."""
    return iv(r, " to ")


def grp(n):
    """Integer with thousands separators."""
    return f"{int(n):,}".replace(",", "{,}")


def table(
    name,
    caption,
    spec,
    head,
    body,
    note="",
    size="footnotesize",
    sep=4.5,
    place="!htbp",
    env="table",
):
    """Writes one LaTeX table to the file that is named after its label."""
    b = "\n".join(r if r.startswith("\\") else r + r" \\" for r in body)
    t = f"\\begin{{{env}}}[{place}]\n\\caption{{{caption}}}\n\\label{{{name}}}\n\\centering\n\\{size}\n\\setlength{{\\tabcolsep}}{{{sep}pt}}\n\\begin{{tabular}}{{@{{}}{spec}@{{}}}}\n\\toprule\n{head} \\\\\n\\midrule\n{b}\n\\bottomrule\n\\end{{tabular}}\n"
    if note:
        t += f"\n\\smallskip\n\\parbox{{\\textwidth}}{{\\scriptsize {note}}}\n"
    open(os.path.join(T, name.split(":")[1] + ".tex"), "w").write(t + f"\\end{{{env}}}\n")


def features():
    """Definitions of the window features."""
    rows = [
        r"Mel-frequency cepstral coefficients (MFCCs) & 13 coefficients, mean and SD over frames & 26",
        r"First and second differences of the MFCCs & Regression over 9 frames; mean and SD & 52",
        r"Spectral centroid, bandwidth, roll-off (85\%), flatness & Mean and SD over frames & 8",
        r"Zero-crossing rate & Mean and SD over frames & 2",
        r"Frame RMS level & Mean, SD, 10th and 90th percentiles & 4",
        r"Band-energy ratios & 20--60, 60--120, 120--250, 250--500, 500--1000, and 1000--2000~Hz, each divided by the total spectral energy & 6",
        r"Envelope autocorrelation & Largest value, its lag, and mean over lags of 5 to 59 frames (0.20 to 2.36~s) & 3",
        r"\midrule",
        r"Total & & 101",
    ]
    table(
        "tab:features",
        "Features computed from each 5-s window.",
        r">{\raggedright\arraybackslash}p{0.36\textwidth}>{\raggedright\arraybackslash}p{0.48\textwidth}r",
        "Group & Definition & Number",
        rows,
        "Frames of 512 samples (128~ms), hop of 160 samples (40~ms), Hann window, 64 Mel bands between 20 and 2000~Hz. SD, standard deviation; RMS, root mean square.",
    )


def selected():
    """Selected hyperparameters and thresholds."""
    f = R("fold_diagnostics.csv")
    rows = []
    for t in ("T1", "T2", "T3"):
        for ep, _ in EP:
            for m in ("LR", "SVM"):
                g = f[(f.target == t) & (f.endpoint == ep) & (f.model == m)]
                c = {}
                for s in g.configuration:
                    q = json.loads(s)
                    k = (q["C"], q.get("l1_ratio", q.get("gamma")))
                    c[k] = c.get(k, 0) + 1
                tx = ", ".join(
                    f"{a:g}/{b if isinstance(b, str) else format(b, 'g')} ({n})"
                    for (a, b), n in sorted(c.items(), key=lambda z: (-z[1], str(z[0])))
                )
                rows.append(
                    f"{t} & {ep.capitalize()} & {NAME[m]} & {tx} & {g.threshold.min():.3f}--{g.threshold.max():.3f} & {int(g.near_constant.sum())} of {len(g)}"
                )
        if t != "T3":
            rows.append(r"\addlinespace[2pt]")
    table(
        "tab:selected",
        "Selected hyperparameters, thresholds, and near-constant fold models.",
        r"lll>{\raggedright\arraybackslash}p{0.40\textwidth}cc",
        r"Target & Endpoint & Model & Selected configurations (number of outer folds) & Threshold range & \makecell{Near-constant\\fold models}",
        rows,
        r"Configurations are written as $C$/$\ell_1$ ratio for LR (elastic-net logistic regression) and $C$/$\gamma$ for the RBF-SVM (support vector machine with a radial basis function kernel). ``Scale'' is $\gamma = 1/(p\,\mathrm{Var}(X))$ for $p$ features. Thresholds apply to calibrated probabilities. Near-constant: range of the test scores below 0.011.",
        sep=4,
    )


def components():
    """Composition of the 28 dependency components."""
    c = R("case_table.csv")
    rows = []
    for dc, g in c.groupby("component"):
        s = g.site.value_counts()
        s = s[s == s.max()].sort_index()
        rows.append(
            (
                dc,
                f"{int(dc[2:])} & {len(g)} & {int((g.cardiac_abnormal == 0).sum())} & {int((g.pulmonary_abnormal == 0).sum())} & {int(g.computed.sum())} & {g.site.nunique()} & {s.index[0]} ({s.iloc[0]}) & {g.t2_fold.iloc[0]}",
            )
        )
    a = [r for _, r in sorted(rows)]
    body = [f"{x} & & {y}" for x, y in zip(a[:14], a[14:])]
    h = r"\makecell[b]{Compo-\\nent} & $n$ & \makecell[b]{Card.\\norm.} & \makecell[b]{Pulm.\\norm.} & \makecell[b]{Com-\\puted} & Sites & \makecell[b]{Main site\\($n$)} & Fold"
    table(
        "tab:components",
        "The 28 dependency components of the 145 mixed recordings.",
        "r" * 6 + "lr" + "p{1mm}" + "r" * 6 + "lr",
        h + " & & " + h,
        body,
        f"Components are numbered by size. Card.\\ norm.\\ and Pulm.\\ norm., recordings that are normal for the cardiac and the pulmonary endpoint ({int((c.cardiac_abnormal == 0).sum())} and {int((c.pulmonary_abnormal == 0).sum())} in total); Computed, computed mixtures ({int(c.computed.sum())} in total); Sites, number of auscultation-site labels; Fold, outer fold of the primary T2 partition. Ties in the main site are resolved alphabetically. Site codes follow the release.",
        size="scriptsize",
        sep=3,
    )


def pairs():
    """Waveform pairs with the largest correlations."""
    q = R("similarity_top_pairs.csv")
    a = q[q.rho > 0.9]
    o = q[~q.computed_mixture_with_own_source].head(3)
    c = R("case_table.csv").set_index("id")
    rows = []
    for r in a.itertuples():
        w = [r.waveform_1, r.waveform_2]
        other = [x for x in w if x.split()[1] != r.mixture]
        other = other[0]
        role = "cardiac" if (other.startswith("HS") or other.startswith("Mix1")) else "pulmonary"
        src = c.heart_source[r.mixture] if role == "cardiac" else c.lung_source[r.mixture]
        rows.append(
            f"{r.mixture} & {src} & {role} & {num(r.rho)} & {r.lag / 4000:.3f}".replace("-", "$-$")
        )
    rows.append(r"\midrule")
    for r in o.itertuples():
        f = [x.split() for x in (r.waveform_1, r.waveform_2)]
        rows.append(
            " & ".join(
                [
                    f[0][1].replace("_", r"\_"),
                    f[1][1].replace("_", r"\_"),
                    f"{f[0][0]} and {f[1][0]}",
                    num(r.rho),
                    f"{r.lag / 4000:.3f}".replace("-", "$-$"),
                ]
            )
        )
    table(
        "tab:pairs",
        r"Waveform pairs with $\rho$ above 0.9 (upper part) and the three largest values for any other pair (lower part).",
        "lllrr",
        r"File 1 & File 2 & Role of file 2 or folders & $\rho$ & Shift (s)",
        rows,
        "A waveform that is stored several times is listed under one name; the upper part names the declared source of the mixture. HS and LS, standalone cardiac and pulmonary recordings; Mix3, mixtures.",
    )


def thresholds():
    """Components after adding links above a correlation threshold."""
    q = R("similarity_thresholds.csv")
    rows = [
        f"{r.threshold:.2f} & {r.components} & {r.largest} & {r.single} & {r.cardiac_normal} & {r.pulmonary_normal}"
        for r in q.itertuples()
    ]
    c = R("case_table.csv")
    g = c.groupby("component").size()
    rows = [
        f"Identity alone & {len(g)} & {g.max()} & {(g == 1).sum()} & {c[c.cardiac_abnormal == 0].component.nunique()} & {c[c.pulmonary_abnormal == 0].component.nunique()}",
        r"\midrule",
    ] + rows
    table(
        "tab:thresholds",
        r"Dependency components when pairs of waveforms with $\rho$ above a threshold are linked in addition to identical waveforms.",
        "lrrrrr",
        r"Threshold on $\rho$ & Components & \makecell[r]{Largest\\component} & \makecell[r]{Components with\\one recording} & \makecell[r]{Components with\\cardiac-normal\\recordings} & \makecell[r]{Components with\\pulmonary-normal\\recordings}",
        rows,
    )


def computed():
    """The computed mixtures with their gains."""
    p = R("mixture_provenance.csv")
    c = R("case_table.csv").set_index("id")
    p = p[p.computed]
    rows = []
    for r in p.itertuples():
        q = c.loc[r.id]
        rows.append(
            f"{r.id} & {q.heart_type} & {q.lung_type} & {q.site} & {int(q.component[2:])} & {r.gain:.2f} & {r.n_dev_double}"
        )
    table(
        "tab:computed",
        "The 36 computed mixtures.",
        "lllrrrr",
        r"Mixture & Cardiac sound & Pulmonary sound & Site & Component & Gain & \makecell[r]{Differing\\samples (double)}",
        rows,
        f"Gain, factor $32767/\\max_k|h[k]+l[k]|$ of Eq.~(3) of the article. In single precision, Eq.~(3) reproduces all 60{{,}}000 samples of every listed file. The last column counts the samples that differ, by one quantization step each, when Eq.~(3) is evaluated in double precision ({int(p.n_dev_double.sum())} of {grp(len(p) * 60000)}). M0111 and M0126 are identical.".replace(
            "{{", "{"
        ).replace(
            "}}", "}"
        ),
        size="scriptsize",
        sep=5,
    )


def metrics():
    """Performance of the primary models under all targets."""
    m = R("main_metrics.csv").set_index(["target", "endpoint", "model"])
    i = R("intervals.csv")
    i = i[i.analysis == "primary"].set_index(["target", "endpoint", "model"])
    c = R("calibration.csv").set_index(["target", "endpoint", "model"])
    rows = []
    for ep, ti in EP:
        rows.append(f"\\multicolumn{{11}}{{@{{}}l}}{{\\textit{{{ti}}}}} \\\\")
        for t in ("T1", "T2", "T3"):
            q = c.loc[(t, ep, "prevalence")]
            rows.append(
                f"{t} & Prevalence & {num(q.auroc)} & & 0.500 & {num(q.ap_norm)} & 0.500 & 1.000 & 0.000 & 0.000 & {num(q.brier)}"
            )
            for k in ("LR", "SVM"):
                a, b = m.loc[(t, ep, k)], i.loc[(t, ep, k)]
                rows.append(
                    f"{t} & {NAME[k]} & {iv(b)} & {grp(b.valid)} & {num(a.auroc_fold)} & {num(a.ap_norm)} & {num(a.bacc)} & {num(a.sens)} & {num(a.spec)} & {num(a.mcc)} & {num(a.brier)}"
                )
        if ep == "cardiac":
            rows.append(r"\addlinespace[3pt]")
    table(
        "tab:metrics",
        "Out-of-fold performance under all three targets.",
        "llcrccccccc",
        r"Target & Model & \makecell{Pooled AUROC\\(95\% interval)} & \makecell[r]{Valid\\draws} & \makecell{Fold-wise\\AUROC} & \makecell{AP-\\normal} & BA & Se & Sp & MCC & Brier",
        rows,
        r"Valid draws, bootstrap draws of 10{,}000 that contain both classes. AP-normal, average precision with the normal class as positive; BA, balanced accuracy; Se and Sp, sensitivity and specificity for the abnormal class; MCC, Matthews correlation coefficient. Prevalence: every test fold receives the prevalence of its development partition as a constant score, so the pooled AUROC departs from 0.5 because the constant differs between folds.",
        size="scriptsize",
        sep=3,
    )


def sites():
    """AUROC of the site folds of T3."""
    f = R("fold_diagnostics.csv")
    f = f[f.target == "T3"]
    g = {(r.site, r.endpoint, r.model): r for r in f.itertuples()}
    rows = []
    for s in sorted(set(f.site)):
        a, b, p, q = (g[(s, e, m)] for e in ("cardiac", "pulmonary") for m in ("LR", "SVM"))
        rows.append(
            f"{s} & {a.n} & {a.normal} & {num(a.auroc)} & {num(b.auroc)} & {p.normal} & {num(p.auroc)} & {num(q.auroc)}"
        )
    table(
        "tab:sites",
        "AUROC of the 12 site folds of T3.",
        "lrrccrcc",
        r"Site & $n$ & \makecell[r]{Cardiac\\normal} & LR & RBF-SVM & \makecell[r]{Pulmonary\\normal} & LR & RBF-SVM",
        rows,
        "n/a, test fold without a normal recording, so that the AUROC is undefined. Site codes follow the release.",
    )


def folds():
    """Diagnostics of the outer folds of T1 and T2."""
    f = R("fold_diagnostics.csv")
    rows = []
    for ep, ti in EP:
        rows.append(f"\\multicolumn{{10}}{{@{{}}l}}{{\\textit{{{ti}}}}} \\\\")
        for r in f[(f.endpoint == ep) & (f.target != "T3")].itertuples():
            q = json.loads(r.configuration)
            b = q.get("l1_ratio", q.get("gamma"))
            rows.append(
                f"{r.target} & {NAME[r.model]} & {r.fold} & {r.n} & {r.normal} ({r.normal_components}) & {q['C']:g}/{b} & {num(r.score_range, 4)} & {num(r.calibration_slope)} & {num(r.threshold)} & {num(r.auroc)}"
            )
        if ep == "cardiac":
            rows.append(r"\addlinespace[3pt]")
    table(
        "tab:folds",
        "Diagnostics of the outer folds of T1 and T2.",
        "llrrrcrrrr",
        r"Target & Model & Fold & $n$ & \makecell[r]{Normal\\(components)} & \makecell{Selected\\configuration} & \makecell[r]{Score\\range} & \makecell[r]{Calibration\\slope} & Threshold & AUROC",
        rows,
        r"Configurations as in Table~\ref{tab:selected}. Score range, largest minus smallest score of the test recordings (mean window probability for LR, mean decision value for the RBF-SVM). Calibration slope, coefficient of the logistic map fitted to the inner scores; a negative value means that higher inner scores went with normal recordings.",
        size="scriptsize",
        sep=4,
    )


def calibration():
    """Calibration of the out-of-fold probabilities."""
    c = R("calibration.csv")
    c = c[c.model != "prevalence"]
    rows = []
    for ep, ti in EP:
        rows.append(f"\\multicolumn{{7}}{{@{{}}l}}{{\\textit{{{ti}}}}} \\\\")
        for r in c[c.endpoint == ep].itertuples():
            rows.append(
                f"{r.target} & {NAME[r.model]} & {num(r.mean_p)} & {num(r.observed)} & {num(r.p_min)}--{num(r.p_max)} & {num(r.slope, 2)} & {num(r.brier)}"
            )
        if ep == "cardiac":
            rows.append(r"\addlinespace[3pt]")
    table(
        "tab:calibration",
        "Calibration of the out-of-fold probabilities.",
        "llccccc",
        r"Target & Model & \makecell{Mean\\probability} & \makecell{Observed\\frequency} & \makecell{Range of\\probabilities} & \makecell{Calibration\\slope} & Brier score",
        rows,
        "Probabilities of the abnormal class after the fold-specific logistic map. Calibration slope, coefficient of a logistic regression of the outcome on the logit of the pooled probabilities; 1 is ideal. The cardiac probabilities hardly vary, so their slopes describe differences between folds and are not interpretable as calibration.",
    )


def provenance():
    """AUROC by mixture provenance, recording level, and development data."""
    i = R("intervals.csv")
    i = i[i.target == "T2"]
    L = [
        ("primary", "all", "All mixtures", iv),
        ("original audio", "computed", "Computed mixtures", iv),
        ("original audio", "recorded", "Recorded mixtures", iv),
        ("original audio", "computed minus recorded", "Computed minus recorded", dv),
        None,
        ("level-normalized", "all", "All mixtures", iv),
        ("level-normalized", "computed", "Computed mixtures", iv),
        ("level-normalized", "recorded", "Recorded mixtures", iv),
        ("level-normalized", "computed minus recorded", "Computed minus recorded", dv),
        ("level-normalized minus original", "all", "All mixtures, minus original audio", dv),
        None,
        ("developed and tested on recorded", "recorded", "Recorded, tested on recorded", iv),
        ("train_recorded_test_computed", "computed", "Recorded, tested on computed", iv),
        (
            "train_recorded_test_computed_level_normalized",
            "computed",
            "Recorded, tested on computed, level-normalized",
            iv,
        ),
        ("train_computed_test_recorded", "recorded", "Computed, tested on recorded", iv),
        None,
        ("amplitude_only", "all", "Six amplitude descriptors alone", iv),
        ("without_rms_features", "all", "Without the four frame-RMS features", iv),
        ("without_cross_role", "all", "Without the four cross-role recordings", iv),
    ]
    T_ = [
        "Developed on all mixtures, original audio",
        "Developed on all mixtures, level-normalized audio",
        "Development restricted by provenance",
        "Controls, developed on all mixtures",
    ]
    rows = []
    for ep, ti in EP:
        rows.append(f"\\multicolumn{{4}}{{@{{}}l}}{{\\textbf{{{ti}}}}} \\\\")
        k = 0
        rows.append(f"\\multicolumn{{4}}{{@{{}}l}}{{\\textit{{{T_[0]}}}}} \\\\")
        for e in L:
            if e is None:
                k += 1
                rows.append(f"\\multicolumn{{4}}{{@{{}}l}}{{\\textit{{{T_[k]}}}}} \\\\")
                continue
            q = i[(i.analysis == e[0]) & (i.subset == e[1]) & (i.endpoint == ep)].set_index("model")
            v = [e[3](q.loc[m]) if m in q.index else "n/a" for m in ("LR", "SVM")]
            rows.append(
                f"\\quad {e[2]} & {v[0]} & {v[1]} & {grp(q.valid.min()) if len(q) else 'n/a'}".replace(
                    "\\quad", "~~"
                )
            )
        if ep == "cardiac":
            rows.append(r"\midrule")
    table(
        "tab:provenance",
        "Component-grouped (T2) AUROC by mixture provenance, recording level, and development data, with 95\\% intervals.",
        "lccr",
        r"Analysis & LR & RBF-SVM & \makecell[r]{Valid\\draws}",
        rows,
        "Level-normalized audio: every recording scaled to the same RMS level before feature extraction. Valid draws, bootstrap draws of 10{,}000 that contain both classes (the smaller of the two models). n/a, not run: computed mixtures contain four cardiac-normal recordings, too few for nested development, and the controls used LR.",
        size="scriptsize",
        sep=6,
    )


def inputs():
    """AUROC under T1 and T2 for all models and both classifier inputs."""
    i = R("intervals.csv")
    p = i[i.analysis == "primary"]
    rows = []
    for ep, ti in EP:
        rows.append(f"\\multicolumn{{5}}{{@{{}}l}}{{\\textit{{{ti}, mixture as input}}}} \\\\")
        for an, ms in (
            ("mixture as input", ("LR", "SVM", "GB", "MLP", "CNN")),
            ("isolated source as input", ("LR", "SVM")),
        ):
            if an[0] == "i":
                rows.append(
                    f"\\multicolumn{{5}}{{@{{}}l}}{{\\textit{{{ti}, isolated source as input}}}} \\\\"
                )
            for m in ms:
                q = i[(i.analysis == an) & (i.endpoint == ep) & (i.model == m)].set_index("target")
                if q.empty:  # no network results
                    continue
                a, b = [
                    (
                        p[(p.endpoint == ep) & (p.model == m) & (p.target == t)].iloc[0]
                        if an[0] == "m" and m in ("LR", "SVM")
                        else q.loc[t]
                    )
                    for t in ("T1", "T2")
                ]
                rows.append(
                    f"{NAME[m]} & {iv(a)} & {iv(b)} & {dv(q.loc['T1 minus T2'])} & {grp(q.loc['T1 minus T2'].valid)}"
                )
        if ep == "cardiac":
            rows.append(r"\addlinespace[3pt]")
    table(
        "tab:inputs",
        "AUROC under triplet (T1) and component (T2) grouping for all model families and both classifier inputs, with 95\\% intervals.",
        "lcccr",
        r"Model & T1 & T2 & T1 minus T2 & \makecell[r]{Valid\\draws}",
        rows,
        "Differences use the same bootstrap draws for both terms; valid draws refer to the difference. LR and RBF-SVM are the primary models; gradient boosting, perceptron, and CNN (convolutional neural network) are exploratory.",
        size="scriptsize",
        sep=5,
    )


def exposure():
    """AUROC of the T1 test recordings by source exposure."""
    e = R("exposure.csv")
    rows = []
    for ep, ti in EP:
        q = e[e.endpoint == ep]
        a = q.iloc[0]
        rows.append(
            f"\\multicolumn{{5}}{{@{{}}l}}{{\\textit{{{ti}: {a.exposed} exposed recordings ({a.exposed_normal} normal), {a.unexposed} unexposed ({a.unexposed_normal} normal)}}}} \\\\"
        )
        for r in q.itertuples():
            rows.append(
                f"{r.input.capitalize()} & {NAME[r.model]} & {num(r.auc_exposed)} ({num(r.e_lo)}--{num(r.e_hi)}) & {num(r.auc_unexposed)} ({num(r.u_lo)}--{num(r.u_hi)}) & {num(r.diff)} ({num(r.d_lo)} to {num(r.d_hi)}) & {grp(r.valid)}"
            )
        if ep == "cardiac":
            rows.append(r"\addlinespace[3pt]")
    s = e.groupby("endpoint").samples_exposed.first()
    table(
        "tab:exposure",
        "AUROC of the T1 test recordings by source exposure, with 95\\% intervals.",
        "llcccr",
        r"Input & Model & Exposed & Unexposed & Difference & \makecell[r]{Valid\\draws}",
        rows,
        f"Exposed, the source waveform of the endpoint's role occurs in the development partition. With isolated sources as input, every exposure repeats development samples. With mixtures as input, this holds for {s['cardiac']} (cardiac) and {s['pulmonary']} (pulmonary) recordings, for which the test mixture and a development mixture with the same source are both computed.",
        size="scriptsize",
        sep=5,
    )


def types():
    """AUROC for each pulmonary sound type when it is known and when it is withheld."""
    u = R("unseen_types.csv")
    rows = []
    for m in ("LR", "SVM"):
        rows.append(f"\\multicolumn{{6}}{{@{{}}l}}{{\\textit{{{NAME[m]}}}}} \\\\")
        g = u[u.model == m]
        for r in g.itertuples():
            rows.append(
                f"{r.type.capitalize() if ' ' not in r.type else r.type.split()[0] + ' ' + r.type.split()[1].lower()} & {r.n_type} & {r.components} & {num(r.known)} ({num(r.k_lo)}--{num(r.k_hi)}) & {num(r.withheld)} ({num(r.w_lo)}--{num(r.w_hi)}) & {num(r.loss)} ({num(r.l_lo)} to {num(r.l_hi)})"
            )
        rows.append(
            f"Mean & & & {num(g.known.mean())} & {num(g.withheld.mean())} & {num(g.loss.mean())}"
        )
        if m == "LR":
            rows.append(r"\addlinespace[3pt]")
    table(
        "tab:types",
        "Pulmonary AUROC for each abnormal sound type against the 28 normal recordings when the type was present in development and when it was withheld (T2).",
        "lrrccc",
        r"Sound type & $n$ & \makecell[r]{Compo-\\nents} & Present & Withheld & Loss",
        rows,
        f"Parentheses: 95\\% intervals. At least {grp(u.valid.min())} bootstrap draws were valid. The same outer folds and test recordings were used in both conditions.",
        size="scriptsize",
        sep=5,
    )


def partitions():
    """AUROC over 20 partitions."""
    r = R("repeated_partitions.csv")
    rows = []
    for ep, ti in EP:
        rows.append(f"\\multicolumn{{4}}{{@{{}}l}}{{\\textit{{{ti}}}}} \\\\")
        for inp, col, nm in (
            ("mixture", "auroc", "Mixture as input"),
            ("mixture", "computed", "~~computed mixtures"),
            ("mixture", "recorded", "~~recorded mixtures"),
            ("isolated source", "auroc", "Isolated source as input"),
        ):
            q = r[(r.endpoint == ep) & (r.input == inp)].pivot(
                index="seed", columns="target", values=col
            )
            w = [
                f"{num(q[t].median())} ({num(q[t].min())}--{num(q[t].max())})" for t in ("T1", "T2")
            ]
            rows.append(f"{nm} & {w[0]} & {w[1]} & {int((q.T1 > q.T2).sum())}")
        if ep == "cardiac":
            rows.append(r"\addlinespace[3pt]")
    q = r[(r.endpoint == "pulmonary") & (r.input == "mixture") & (r.target == "T2")]
    table(
        "tab:partitions",
        "Median (range) of the AUROC over 20 partitions with the fixed L2 logistic model.",
        "lccr",
        r"Input and test recordings & T1 & T2 & \makecell[r]{Partitions with\\T1 above T2}",
        rows,
        f"Seeds 0 to 19. Under T2, the pulmonary AUROC was higher for computed than for recorded mixtures in {int((q.computed > q.recorded).sum())} of 20 partitions.",
    )


def cnn():
    """Settings and AUROC of the convolutional network."""
    o, j = R("oof_cnn.csv"), json.load(open(os.path.join(D, "cnn_models.json")))
    rows = []
    for t in ("T1", "T2"):
        for ep, _ in EP:
            g = o[(o.target == t) & (o.endpoint == ep)]
            c = (
                "; ".join(f"{q['epochs']}/{q['wd']:g}" for q in j[f"{t}|{ep}"])
                .replace("0.0001", r"$10^{-4}$")
                .replace("0.01", r"$10^{-2}$")
            )
            s = [roc_auc_score(g.y, g[f"seed{k}"]) for k in range(5)]
            rows.append(
                f"{t} & {ep.capitalize()} & {c} & {', '.join(num(v) for v in s)} & {num(roc_auc_score(g.y, g.raw))}"
            )
    table(
        "tab:cnn",
        "Selected training settings and AUROC of the convolutional network.",
        "lllll",
        r"Target & Endpoint & \makecell[l]{Epochs/weight decay\\of folds 0, 1, and 2} & AUROC of the five seeds & \makecell[l]{AUROC of the\\averaged scores}",
        rows,
        size="scriptsize",
        sep=5,
    )


def corpus2_components():
    """Components of the second corpus for different linking rules."""
    q, r = R("corpus2_thresholds.csv"), R("corpus2_partitions.csv")
    C = ("N", "AS", "MR", "MS", "MVP")
    w = lambda v: f"{num(v.median())} ({num(v.min())}--{num(v.max())})"
    a = {t: v.accuracy for t, v in r[r.unit == "component"].groupby("threshold")}
    rows = [
        f"{'Shared excerpts only' if t.threshold == 1 else f'and $\\rho>{t.threshold:.2f}$'} & {grp(t.pairs_above) if t.pairs_above else ''} & {f'{100 * t.same_class_above / t.pairs_above:.1f}' if t.pairs_above else ''} & {t.linked_files} & {t.components} & {t.single} & {t.largest} & "
        + " & ".join(str(getattr(t, f"components_{c}")) for c in C)
        + f" & {w(a[t.threshold])}"
        for t in q.itertuples()
    ]
    rows = [
        r"\multicolumn{12}{@{}l}{Random folds} & " + w(r[r.unit == "random"].accuracy) + r" \\",
        r"\midrule",
    ] + rows
    table(
        "tab:c2components",
        "Components of the second corpus for different rules of linking and accuracy of the fixed L2 logistic model.",
        "lrrrrrrrrrrrc",
        r"Links & \makecell[r]{Pairs\\above} & \makecell[r]{Same\\class (\%)} & \makecell[r]{Linked\\files} & \makecell[r]{Compo-\\nents} & Single & Largest & N & AS & MR & MS & MVP & \makecell{Accuracy, median\\(range)}",
        rows,
        rf"Every rule links the {q.linked_pairs.iloc[0]} pairs with a shared excerpt; the rows below the first add the pairs with $\rho$ above the threshold. Pairs above, pairs that exceed the threshold; Single, files without a link; Largest, files in the largest component. N, normal; AS, aortic stenosis; MR, mitral regurgitation; MS, mitral stenosis; MVP, mitral valve prolapse: number of components with files of the class. Accuracy: five classes, 20 partitions into five folds grouped by the components of the row.",
        size="scriptsize",
        sep=3,
    )


C2M = [("LR", "LR"), ("SVM", "RBF-SVM"), ("CNN", "CNN"), ("lookup", "Look-up")]


def corpus2_accuracy():
    """Accuracy on the second corpus by fold type."""
    i = R("corpus2_results.csv").set_index(["model", "unit", "subset"])
    n = R("corpus2_files.csv").component.nunique()
    rows = []
    for m, nm in C2M:
        if m not in i.index.get_level_values(0):
            continue
        for u, t in (("random", "Random"), ("component", "Component")):
            rows.append(
                f"{nm if u == 'random' else ''} & {t} & {iv(i.loc[(m, u, 'all files')])} & {iv(i.loc[(m, u, 'mean over components')])} & "
                + " & ".join(
                    num(i.loc[(m, u, "recall " + c)].value, 3)
                    for c in ("N", "AS", "MR", "MS", "MVP")
                )
            )
        rows.append(
            f" & Difference & {dv(i.loc[(m, 'random minus component', 'all files')])} & {dv(i.loc[(m, 'random minus component', 'mean over components')])} & & & & &"
        )
        rows.append(r"\addlinespace[2pt]")
    table(
        "tab:c2accuracy",
        "Five-class accuracy on the second corpus under random and component-grouped folds, with 95\\% intervals.",
        "llccrrrrr",
        r" & & & & \multicolumn{5}{c}{Recall} \\ \cmidrule(l){5-9} Model & Folds & Accuracy & \makecell{Mean over\\components} & N & AS & MR & MS & MVP",
        rows[:-1],
        f"Accuracy, share of the 1{{,}}000 files that were classified correctly; mean over components, every one of the {n} components counts once. Difference, random minus component. Look-up, class of the development file with the largest $\\rho$. Class abbreviations as in Table~\\ref{{tab:c2components}}.",
        size="scriptsize",
        sep=4,
    )


def corpus2_exposure():
    """Accuracy on the second corpus with and without a linked file in development."""
    i = R("corpus2_results.csv").set_index(["model", "unit", "subset"])
    rows = []
    for m, nm in C2M:
        if m in i.index.get_level_values(0):
            a, b = (
                i.loc[(m, "random", s)]
                for s in ("linked file in development", "no linked file in development")
            )
            rows.append(f"{nm} & {iv(a)} & {iv(b)}")
            n = int(a.files), int(b.files)
    table(
        "tab:c2exposure",
        "Accuracy under random folds by the presence of a linked file in the development partition, with 95\\% intervals.",
        "lcc",
        f"Model & \\makecell{{Linked file in development\\\\({n[0]} files)}} & \\makecell{{No linked file\\\\({n[1]} files)}}",
        rows,
        "Linked: shared excerpt or $\\rho>0.9$.",
        size="scriptsize",
        sep=6,
    )


ALL = (
    features,
    selected,
    components,
    pairs,
    thresholds,
    computed,
    metrics,
    sites,
    folds,
    calibration,
    provenance,
    inputs,
    exposure,
    types,
    partitions,
    cnn,
    corpus2_components,
    corpus2_accuracy,
    corpus2_exposure,
)


def main():
    """Writes all tables."""
    os.makedirs(T, exist_ok=True)
    done = 0
    for f in ALL:
        if f is cnn and not os.path.exists(os.path.join(D, "oof_cnn.csv")):
            print("no network results; the table of the network is left out")
            continue
        f()
        done += 1
    print(done, "tables written to", T)


if __name__ == "__main__":
    main()
