"""Figures of the article and the supplement, drawn from the result files.

Figure 1 is a schematic drawing. Figs. S1 and S4 also read WAV files and are left out if the audio
is not there.
"""

import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

D = os.environ.get("HLS_OUT", "results")
F = os.environ.get("HLS_FIG", "figures")
MM = 1 / 25.4  # inches per millimetre
# colors: Okabe-Ito palette; the purple and the green are one step darker for better contrast
INK, GR, LG = "#1A1A1A", "#6B6B6B", "#D9D9D9"  # text and lines, gray, light gray
T1C, T2C, T3C = "#D55E00", "#0072B2", "#6B6B6B"  # evaluation targets T1, T2, T3
COMP, REC = "#A94E84", "#00805E"  # computed and recorded mixtures
SZ = (8, 7.5, 7)  # font sizes (pt): labels, legends, ticks


def style():
    """Fonts, sizes, and line widths shared by all figures."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Liberation Sans", "Arial", "Helvetica", "DejaVu Sans"],
            "font.size": SZ[0],
            "axes.labelsize": SZ[0],
            "axes.titlesize": SZ[0],
            "legend.fontsize": SZ[1],
            "xtick.labelsize": SZ[2],
            "ytick.labelsize": SZ[2],
            "legend.frameon": False,
            "axes.linewidth": 0.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.major.width": 0.5,
            "ytick.major.width": 0.5,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "lines.linewidth": 1.0,
            "patch.linewidth": 0.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.edgecolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "savefig.dpi": 600,
            "mathtext.fontset": "custom",
            "mathtext.rm": "Liberation Sans",
            "mathtext.it": "Liberation Sans:italic",
            "savefig.bbox": "standard",
        }
    )


def letter(fig, x_mm, y_mm, s):
    """Bold panel letter at a position in millimetres from the top-left corner."""
    w, h = fig.get_size_inches() / MM
    fig.text(x_mm / w, 1 - y_mm / h, s, fontsize=9, fontweight="bold", va="top", ha="left")


def axmm(fig, x, y, w, h, **k):
    """Axes placed in millimetres from the top-left corner."""
    W, H = fig.get_size_inches() / MM
    return fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H], **k)


def fig2():
    """Dependency components by fold, correlation screen, and peak levels of the mixtures."""
    c = pd.read_csv(f"{D}/case_table.csv")
    p = pd.read_csv(f"{D}/mixture_provenance.csv")
    z = np.load(f"{D}/similarity_pairs.npz")
    fig = plt.figure(figsize=(140 * MM, 104 * MM))
    ax = axmm(fig, 13, 9, 125, 36)
    st = [
        ("both", "Both abnormal", "#D0D0D0", ""),
        ("ponly", "Pulmonary normal only", "#56B4E9", ""),
        ("conly", "Cardiac normal only", "#E69F00", "////"),
        ("none", "Both normal", INK, ""),
    ]
    x = 0
    ticks, names, spans = [], [], []
    for f in range(3):
        g = c[c.t2_fold == f]
        o = g.groupby("component").size().sort_values(ascending=False, kind="stable")
        s0 = x
        o = o.reset_index(name="n").sort_values(["n", "component"], ascending=[False, True])
        for dc in o.component:
            h = g[g.component == dc]
            b = 0
            for k, _, col, ha in st:
                n = int((h.state == k).sum())
                if n:
                    ax.bar(x, n, 0.78, bottom=b, color=col, hatch=ha, edgecolor=INK, linewidth=0.4)
                    b += n
            ax.text(x, b + 0.7, str(b), ha="center", va="bottom", fontsize=SZ[2])
            ticks.append(x)
            names.append(str(int(dc[2:])))
            x += 1
        spans.append((s0, x - 1, f, len(g)))
        x += 0.9
    ax.set_xticks(ticks, names)
    ax.set_ylabel("Mixed recordings")
    ax.set_ylim(0, 41)
    ax.set_xlim(-0.8, x - 1.1)
    ax.set_xlabel("Dependency component (numbered by size)", labelpad=2)
    for a, b, f, n in spans:
        ax.text(
            (a + b) / 2,
            41.5,
            f"T2 outer fold {f} (n = {n})",
            ha="center",
            va="bottom",
            fontsize=SZ[1],
        )
    ax.legend(
        [Patch(facecolor=q[2], hatch=q[3], edgecolor=INK, linewidth=0.4) for q in st],
        [q[1] for q in st],
        loc="upper right",
        bbox_to_anchor=(1.0, 1.0),
        ncol=1,
        handlelength=1.3,
        handleheight=0.9,
        labelspacing=0.25,
        borderpad=0,
    )
    a2 = axmm(fig, 13, 62, 52, 32)
    bins = np.linspace(0, 1, 41)
    a2.hist(
        z["other"], bins, color="#BFBFBF", edgecolor="white", linewidth=0.3, label="Other pairs"
    )
    a2.hist(
        z["own"],
        bins,
        color=COMP,
        edgecolor="white",
        linewidth=0.3,
        label="Computed mixture\nand its own source",
    )
    a2.set_yscale("log")
    a2.set_ylim(0.6, 3e4)
    a2.set_xlim(0, 1.0)
    a2.set_yticks([1, 10, 100, 1000, 10000], ["1", "10", "100", "1k", "10k"])
    a2.minorticks_off()
    a2.axvline(0.9, color=INK, lw=0.7, ls=(0, (3, 2)), ymax=0.62)
    a2.text(0.9, 550, "0.9", ha="center", va="bottom", fontsize=SZ[2])
    a2.set_xlabel(r"Largest |correlation| over time shifts", labelpad=2)
    a2.set_ylabel("Waveform pairs")
    a2.legend(
        loc="upper right",
        bbox_to_anchor=(1.03, 1.08),
        handlelength=1.0,
        handleheight=0.8,
        labelspacing=0.3,
        borderpad=0,
    )
    a3 = axmm(fig, 86, 62, 52, 32)
    num = p.id.str[1:].astype(int).values
    q = p.computed.values.astype(bool)
    a3.plot(
        num[~q], p.peak_dbfs[~q], "o", ms=2.6, mfc="none", mec=REC, mew=0.7, label="Recorded (109)"
    )
    a3.plot(
        num[q], p.peak_dbfs[q], "D", ms=2.8, color=COMP, mec=COMP, mew=0.4, label="Computed (36)"
    )
    a3.set_ylim(-52, 5)
    a3.set_xlim(-3, 149)
    a3.set_xticks([1, 50, 100, 145])
    a3.set_yticks([-50, -40, -30, -20, -10, 0])
    a3.set_xlabel("Number in file name (M0001 to M0145)", labelpad=2)
    a3.set_ylabel("Peak level (dBFS)")
    a3.text(84, -3.5, "M0087", ha="right", va="center", fontsize=SZ[2])
    a3.text(128, -6, "M0111 to\nM0145", ha="center", va="top", fontsize=SZ[2])
    a3.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=2,
        handletextpad=0.2,
        columnspacing=1.2,
        borderpad=0,
    )
    letter(fig, 1, 2, "a")
    letter(fig, 1, 57, "b")
    letter(fig, 74, 57, "c")
    return fig


MOD = [
    ("LR", "Elastic-net logistic\nregression"),
    ("SVM", "RBF support vector\nmachine"),
    ("GB", "Gradient boosting"),
    ("MLP", "Perceptron on\nlog-Mel summaries"),
    ("CNN", "CNN on log-Mel\nspectrograms"),
]


def intervals(analysis, subset="all"):
    """Rows of intervals.csv for one analysis and one subset."""
    i = pd.read_csv(f"{D}/intervals.csv")
    return i[(i.analysis == analysis) & (i.subset == subset)]


def estimates():
    """Pooled AUROC of every model on mixtures.

    The flag near is set where at least half of the fold models gave near-constant scores.
    """
    q = pd.concat(
        [intervals("primary"), intervals("mixture as input").query("target in ('T1', 'T2')")]
    )
    f = (
        pd.read_csv(f"{D}/fold_diagnostics.csv")
        .groupby(["model", "target", "endpoint"])
        .near_constant.mean()
    )
    return q.assign(near=[f.get((r.model, r.target, r.endpoint), 0) >= 0.5 for r in q.itertuples()])


def fig3():
    """AUROC of all models under T1, T2, and T3."""
    q = estimates()
    fig = plt.figure(figsize=(140 * MM, 82 * MM))
    ms = [m for m in MOD if m[0] in set(q.model)]
    for k, (ep, ti) in enumerate(
        (
            ("cardiac", "Cardiac (13 normal, 6 components)"),
            ("pulmonary", "Pulmonary (28 normal, 8 components)"),
        )
    ):
        ax = axmm(fig, 33 + k * 55, 9, 47, 57)
        for i, (m, nm) in enumerate(ms):
            if i % 2:
                ax.axhspan(i - 0.5, i + 0.5, color="#F4F4F4", lw=0, zorder=0)
            for t, col, mk, dy in (
                ("T1", T1C, "o", -0.26),
                ("T2", T2C, "s", 0.0),
                ("T3", T3C, "^", 0.26),
            ):
                r = q[(q.model == m) & (q.target == t) & (q.endpoint == ep)]
                if len(r):
                    r = r.iloc[0]
                    ax.plot([r.lo, r.hi], [i + dy] * 2, color=col, lw=1.0, zorder=2)
                    ax.plot(
                        r.value,
                        i + dy,
                        mk,
                        ms=4.6,
                        mfc="white" if r.near else col,
                        mec=col,
                        mew=1.0,
                        zorder=3,
                    )
        ax.axvline(0.5, color=INK, lw=0.6, ls=(0, (3, 2)), zorder=1)
        ax.set_xlim(0, 1)
        ax.set_ylim(len(ms) - 0.5, -0.5)
        ax.set_xticks(np.arange(0, 1.01, 0.25), ["0", "0.25", "0.50", "0.75", "1.00"])
        ax.set_yticks(range(len(ms)), [m[1] for m in ms] if k == 0 else [""] * len(ms))
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel("Pooled out-of-fold AUROC", labelpad=2)
        ax.text(0, -0.62, ti, ha="left", va="bottom", fontsize=SZ[1])
        letter(fig, 27 if k == 0 else 82, 2, "ab"[k])
    h = [
        Line2D([], [], color=c, marker=m, ms=4.6, lw=1.0, label=l)
        for c, m, l in (
            (T1C, "o", "T1, nominal triplet"),
            (T2C, "s", "T2, dependency component"),
            (T3C, "^", "T3, auscultation site"),
        )
    ]
    fig.legend(
        handles=h,
        loc="lower center",
        ncol=3,
        bbox_to_anchor=(0.55, 0.0),
        columnspacing=1.6,
        handlelength=1.8,
        handletextpad=0.5,
        borderpad=0.2,
    )
    return fig


def fig4():
    """Cardiac AUROC by grouping unit and by source exposure."""
    b = pd.concat(
        [
            intervals("primary").assign(input="mixture"),
            intervals("isolated source as input").assign(input="isolated source"),
        ]
    )
    e = pd.read_csv(f"{D}/exposure.csv")
    fig = plt.figure(figsize=(140 * MM, 62 * MM))
    X = (13, 41, 81, 109)
    for k, (inp, ti) in enumerate((("isolated source", "Isolated source"), ("mixture", "Mixture"))):
        ax = axmm(fig, X[k], 13, 25, 34)
        g = b[(b.input == inp) & (b.endpoint == "cardiac")]
        for m, ls, mk, dx in (("LR", "-", "o", -0.07), ("SVM", (0, (3, 1.5)), "s", 0.07)):
            r = [g[(g.model == m) & (g.target == t)].iloc[0] for t in ("T1", "T2")]
            ax.plot([0 + dx, 1 + dx], [v.value for v in r], ls=ls, color=INK, lw=0.8, zorder=1)
            for x, v, col in zip((0, 1), r, (T1C, T2C)):
                ax.plot([x + dx] * 2, [v.lo, v.hi], color=col, lw=1.0, zorder=2)
                ax.plot(x + dx, v.value, mk, ms=4.4, color=col, zorder=3)
        fmt(ax, k, ["T1\ntriplet", "T2\ncomponent"], ti)
    for k, (inp, ti) in enumerate((("isolated source", "Isolated source"), ("mixture", "Mixture"))):
        ax = axmm(fig, X[k + 2], 13, 25, 34)
        g = e[(e.input == inp) & (e.endpoint == "cardiac")]
        for m, mk, dx in (("LR", "o", -0.1), ("SVM", "s", 0.1)):
            v = g[g.model == m].iloc[0]
            for x, a, lo, hi, fc in (
                (0, v.auc_exposed, v.e_lo, v.e_hi, T1C),
                (1, v.auc_unexposed, v.u_lo, v.u_hi, "white"),
            ):
                ax.plot([x + dx] * 2, [lo, hi], color=T1C, lw=1.0, zorder=2)
                ax.plot(x + dx, a, mk, ms=4.4, mfc=fc, mec=T1C, mew=1.0, zorder=3)
        fmt(ax, k + 2, ["Source in\ntraining", "Source not\nin training"], ti)
    letter(fig, 1, 2, "a")
    letter(fig, 70, 2, "b")
    W, H = 140, 62
    fig.text(X[0] / W, 1 - 2.3 / H, "All recordings, by grouping unit", fontsize=SZ[0], va="top")
    fig.text(
        76 / W, 1 - 2.3 / H, "T1 test recordings, by source exposure", fontsize=SZ[0], va="top"
    )
    fig.legend(
        handles=[
            Line2D(
                [],
                [],
                color=INK,
                marker="o",
                ls="-",
                ms=4.4,
                lw=0.8,
                label="Elastic-net logistic regression",
            ),
            Line2D(
                [],
                [],
                color=INK,
                marker="s",
                ls=(0, (3, 1.5)),
                ms=4.4,
                lw=0.8,
                label="RBF support vector machine",
            ),
        ],
        loc="lower center",
        ncol=2,
        bbox_to_anchor=(0.52, 0.0),
        handlelength=2.4,
        columnspacing=2,
        borderpad=0.1,
    )
    return fig


def fmt(ax, k, lab, ti):
    """Axis limits, ticks, and title of one panel of fig4."""
    ax.axhline(0.5, color=INK, lw=0.6, ls=(0, (3, 2)), zorder=0)
    ax.set_xlim(-0.45, 1.45)
    ax.set_ylim(0, 1.05)
    ax.set_xticks([0, 1], lab)
    ax.set_yticks(
        [0, 0.25, 0.5, 0.75, 1.0],
        ["0", "0.25", "0.50", "0.75", "1.00"] if k in (0, 2) else [""] * 5,
    )
    ax.set_title(ti, fontsize=SZ[1], pad=3, loc="center")
    if k in (0, 2):
        ax.set_ylabel("Cardiac AUROC", labelpad=2)


def fig5():
    """Pulmonary AUROC by provenance, recording level, and withheld sound type."""
    b = pd.read_csv(f"{D}/intervals.csv").query("target == 'T2' and endpoint == 'pulmonary'")
    u = pd.read_csv(f"{D}/unseen_types.csv")
    fig = plt.figure(figsize=(140 * MM, 82 * MM))
    rows = [
        ("Original audio", None),
        (("original audio", "computed"), "Computed mixtures (36)"),
        (("original audio", "recorded"), "Recorded mixtures (109)"),
        ("Level-normalized audio", None),
        (("level-normalized", "computed"), "Computed mixtures (36)"),
        (("level-normalized", "recorded"), "Recorded mixtures (109)"),
        ("Trained on recorded,\ntested on computed", None),
        (("train_recorded_test_computed", "computed"), "Original audio"),
        (("train_recorded_test_computed_level_normalized", "computed"), "Level-normalized audio"),
    ]
    ax = axmm(fig, 35, 6, 38, 58)
    y = 0
    tk, tl = [], []
    for key, lab in rows:
        if lab is None:
            y += 0.3 if "\n" not in key else 0.55
            ax.text(
                -34 / 38,
                y,
                key,
                transform=ax.get_yaxis_transform(),
                ha="left",
                va="center",
                fontsize=SZ[1],
                clip_on=False,
                fontweight="bold",
            )
            y += 1 if "\n" not in key else 1.15
            continue
        for m, mk, dy, fc in (("LR", "o", -0.15, 1), ("SVM", "s", 0.15, 0)):
            r = b[(b.analysis == key[0]) & (b.subset == key[1]) & (b.model == m)].iloc[0]
            col = COMP if key[1] == "computed" else REC
            ax.plot([r.lo, r.hi], [y + dy] * 2, color=col, lw=1.0, zorder=2)
            ax.plot(r.value, y + dy, mk, ms=4.2, mfc=col, mec=col, mew=1.0, zorder=3)
        tk.append(y)
        tl.append(lab)
        y += 1
    ax.set_ylim(y - 0.4, -0.2)
    ax.set_xlim(0.2, 1.02)
    ax.axvline(0.5, color=INK, lw=0.6, ls=(0, (3, 2)), zorder=1)
    ax.set_yticks(tk, tl)
    ax.tick_params(axis="y", length=0)
    ax.set_xticks([0.25, 0.5, 0.75, 1.0], ["0.25", "0.50", "0.75", "1.00"])
    ax.set_xlabel("Pulmonary AUROC (T2)", labelpad=2)
    a = axmm(fig, 98, 12, 38, 52)
    ty = ["Rhonchi", "Fine Crackles", "Coarse Crackles", "Wheezing", "Pleural Rub"]
    for i, t in enumerate(ty):
        if i % 2:
            a.axhspan(i - 0.5, i + 0.5, color="#F4F4F4", lw=0, zorder=0)
        for m, dy, mk in (("LR", -0.2, "o"), ("SVM", 0.2, "s")):
            r = u[(u.model == m) & (u.type == t)].iloc[0]
            a.barh(
                i + dy, r.w_hi - r.w_lo, left=r.w_lo, height=0.2, color="#BBD8EA", lw=0, zorder=0.5
            )
            a.annotate(
                "",
                xy=(r.withheld, i + dy),
                xytext=(r.known, i + dy),
                arrowprops=dict(arrowstyle="-", color=GR, lw=0.9),
                zorder=1,
            )
            a.plot(r.known, i + dy, mk, ms=4.4, color=T2C, mec=T2C, mew=1.0, zorder=3)
            a.plot(r.withheld, i + dy, mk, ms=4.4, mfc="white", mec=T2C, mew=1.0, zorder=3)
    a.set_ylim(4.5, -0.5)
    a.set_xlim(0.36, 1.0)
    a.axvline(0.5, color=INK, lw=0.6, ls=(0, (3, 2)), zorder=1)
    a.set_yticks(
        range(5),
        [
            f"{t.capitalize() if ' ' not in t else t.split()[0] + ' ' + t.split()[1].lower()}\n({int(u[u.type == t].n_type.iloc[0])} recordings)"
            for t in ty
        ],
    )
    a.tick_params(axis="y", length=0)
    a.set_xticks(
        [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0], ["0.4", "0.5", "0.6", "0.7", "0.8", "0.9", "1.0"]
    )
    a.set_xlabel("Pulmonary AUROC (T2)", labelpad=2)
    a.legend(
        handles=[
            Line2D([], [], marker="o", ls="", ms=4.4, color=T2C, label="Type in training"),
            Line2D(
                [],
                [],
                marker="o",
                ls="",
                ms=4.4,
                mfc="white",
                mec=T2C,
                mew=1.0,
                label="Type withheld",
            ),
        ],
        loc="lower center",
        bbox_to_anchor=(0.42, 1.0),
        ncol=2,
        handletextpad=0.1,
        columnspacing=0.8,
        borderpad=0,
    )
    fig.legend(
        handles=[
            Line2D(
                [],
                [],
                color=INK,
                marker="o",
                ls="",
                ms=4.2,
                label="Elastic-net logistic regression",
            ),
            Line2D(
                [], [], color=INK, marker="s", ls="", ms=4.2, label="RBF support vector machine"
            ),
        ],
        loc="lower center",
        ncol=2,
        bbox_to_anchor=(0.52, 0.0),
        handletextpad=0.3,
        columnspacing=2,
        borderpad=0.1,
    )
    letter(fig, 1, 2, "a")
    letter(fig, 77, 2, "b")
    return fig


def fig6():
    """Second corpus: correlation of all pairs, components per class, and accuracy by fold type."""
    import s09_corpus2_audit as ca

    T = pd.read_csv(f"{D}/corpus2_files.csv")
    r = np.load(f"{D}/corpus2_similarity.npz")["rho"]
    c = T["class"].values
    iu = np.triu_indices(len(T), 1)
    same = c[iu[0]] == c[iu[1]]
    R = pd.read_csv(f"{D}/corpus2_results.csv")
    Q = pd.read_csv(f"{D}/corpus2_partitions.csv")
    fig = plt.figure(figsize=(140 * MM, 108 * MM))
    a = axmm(fig, 14, 9, 50, 34)
    bins = np.linspace(0, 1, 51)
    a.hist(r[~same], bins, color="#D0D0D0", edgecolor="none", label="Different classes")
    a.hist(r[same], bins, histtype="step", color=INK, lw=0.9, label="Same class")
    a.set_yscale("log")
    a.set_ylim(0.7, 2e5)
    a.set_xlim(0, 1.0)
    a.set_yticks([1, 100, 10000], ["1", "100", "10k"])
    a.minorticks_off()
    a.axvline(ca.TAU, color=INK, lw=0.7, ls=(0, (3, 2)))
    a.set_xlabel("Largest |correlation| over time shifts", labelpad=2)
    a.set_ylabel("Pairs of files")
    h, l = a.get_legend_handles_labels()
    a.legend(
        [Patch(facecolor="#D0D0D0", edgecolor="none"), Line2D([], [], color=INK, lw=0.9)],
        ["Different classes", "Same class"],
        loc="lower center",
        bbox_to_anchor=(0.5, 0.99),
        ncol=2,
        handlelength=1.2,
        columnspacing=1.4,
        borderpad=0,
    )
    b = axmm(fig, 82, 9, 48, 34)
    names = {"N": "Normal", "AS": "AS", "MR": "MR", "MS": "MS", "MVP": "MVP"}
    for i, k in enumerate(ca.CLASSES):
        g = T[T["class"] == k].component.value_counts()
        x = 0
        for n in g:
            b.barh(
                i,
                n,
                0.7,
                left=x,
                color="#8CBEDD" if n > 1 else "white",
                edgecolor=INK,
                linewidth=0.3,
            )
            (
                b.text(x + n / 2, i, str(n), ha="center", va="center", fontsize=SZ[2])
                if n >= 17
                else None
            )
            x += n
        b.text(203, i, str(len(g)), ha="left", va="center", fontsize=SZ[1])
    b.text(203, -0.62, "Components", ha="center", va="bottom", fontsize=SZ[2])
    b.set_ylim(4.5, -0.5)
    b.set_xlim(0, 200)
    b.set_yticks(range(5), [names[k] for k in ca.CLASSES])
    b.tick_params(axis="y", length=0)
    b.set_xticks([0, 50, 100, 150, 200])
    b.set_xlabel("Files, grouped by component", labelpad=2)
    e = axmm(fig, 33, 61, 31, 32)
    M = [
        m
        for m in (
            ("LR", "Elastic-net logistic\nregression"),
            ("SVM", "RBF support vector\nmachine"),
            ("CNN", "CNN on log-Mel\nspectrograms"),
            ("lookup", "Waveform look-up,\nno model"),
        )
        if m[0] in set(R.model)
    ]
    for i, (m, nm) in enumerate(M):
        if i % 2:
            e.axhspan(i - 0.5, i + 0.5, color="#F4F4F4", lw=0, zorder=0)
        for u, col, mk, dy in (("random", T1C, "o", -0.17), ("component", T2C, "s", 0.17)):
            v = R[(R.model == m) & (R.unit == u) & (R.subset == "all files")].iloc[0]
            e.plot([v.lo, v.hi], [i + dy] * 2, color=col, lw=1.0, zorder=2)
            e.plot(v.value, i + dy, mk, ms=4.4, color=col, zorder=3)
    e.axvline(0.2, color=INK, lw=0.6, ls=(0, (3, 2)), zorder=1)
    e.set_ylim(len(M) - 0.5, -0.5)
    e.set_xlim(0, 1.03)
    e.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "0.25", "0.50", "0.75", "1.00"])
    e.set_yticks(range(len(M)), [m[1] for m in M])
    e.tick_params(axis="y", length=0)
    e.set_xlabel("Five-class accuracy", labelpad=2)
    f = axmm(fig, 82, 61, 48, 32)
    g = (
        Q[Q.unit == "component"]
        .groupby("threshold")
        .accuracy.agg(["median", "min", "max"])
        .sort_index(ascending=False)
    )
    q = Q[Q.unit == "random"].accuracy
    x = np.arange(len(g))
    f.fill_between([-0.5, len(g) - 0.5], q.min(), q.max(), color=T1C, alpha=0.25, lw=0)
    f.plot([-0.5, len(g) - 0.5], [q.median()] * 2, color=T1C, lw=1.0)
    f.errorbar(
        x,
        g["median"],
        yerr=[g["median"] - g["min"], g["max"] - g["median"]],
        color=T2C,
        marker="s",
        ms=4.0,
        lw=1.0,
        elinewidth=1.0,
        capsize=0,
    )
    f.set_ylim(0, 1.03)
    f.set_xlim(-0.5, len(g) - 0.5)
    f.set_xticks(x, ["none"] + [f"{t:.2f}" for t in g.index[1:]])
    f.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "0.25", "0.50", "0.75", "1.00"])
    f.set_xlabel("Shared excerpts linked, plus |correlation| above", labelpad=2)
    f.set_ylabel("Accuracy, fixed L2 model")
    fig.legend(
        handles=[
            Line2D([], [], color=T1C, marker="o", ms=4.4, lw=1.0, label="Random folds"),
            Line2D([], [], color=T2C, marker="s", ms=4.4, lw=1.0, label="Component-grouped folds"),
        ],
        loc="lower center",
        ncol=2,
        bbox_to_anchor=(0.52, 0.0),
        columnspacing=2,
        handlelength=1.8,
        handletextpad=0.5,
        borderpad=0.1,
    )
    letter(fig, 1, 2, "a")
    letter(fig, 70, 2, "b")
    letter(fig, 1, 54, "c")
    letter(fig, 70, 54, "d")
    return fig


def fig1():
    """Audit and evaluation design (drawn, no measured data)."""
    from matplotlib.patches import Rectangle

    W, H = 140, 112
    fig = plt.figure(figsize=(W * MM, H * MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")
    B, M_, S = SZ

    def box(x, y, w, h, t, fc="#EDEDED", ec=GR, fs=S, lw=0.6, col=INK, wt="normal", ls="-"):
        """Labeled box."""
        ax.add_patch(Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec, lw=lw, ls=ls))
        ax.text(
            x + w / 2,
            y + h / 2,
            t,
            ha="center",
            va="center",
            fontsize=fs,
            color=col,
            fontweight=wt,
            linespacing=1.15,
        )

    def arrow(x0, y0, x1, y1, col=INK, ls="-", lw=0.8):
        """Straight arrow."""
        ax.annotate(
            "",
            xy=(x1, y1),
            xytext=(x0, y0),
            arrowprops=dict(
                arrowstyle="-|>,head_length=0.35,head_width=0.18",
                color=col,
                lw=lw,
                ls=ls,
                shrinkA=0,
                shrinkB=0,
            ),
        )

    def txt(x, y, t, fs=M_, ha="left", va="center", col=INK, wt="normal", st="normal"):
        """Text at a position in millimetres."""
        ax.text(
            x, y, t, fontsize=fs, ha=ha, va=va, color=col, fontweight=wt, style=st, linespacing=1.2
        )

    SH, SE = "#F6D5BD", T1C
    # a: cross-role identity
    txt(1.5, 3.2, "a", 9, wt="bold")
    txt(6, 3.2, "One waveform under two recording roles", B)
    for x, t in ((21.5, "Cardiac\nsource"), (38.5, "Pulmonary\nsource"), (55.5, "Mixture")):
        txt(x, 9.6, t, S, ha="center")
    for k, (n, c) in enumerate((("0108", 0), ("0031", 1), ("0055", 1), ("0131", 1))):
        y = 14 + k * 8.2
        txt(2, y + 2.7, f"Case {n}", S)
        for j, p_ in enumerate("HLM"):
            box(15 + j * 17, y, 13, 5.4, p_ + n, *((SH, SE) if j == c else ("white", GR)))
    ax.plot([28, 30], [16.7, 16.7], color=SE, lw=1.0)
    ax.plot([30, 30], [16.7, 41.3], color=SE, lw=1.0)
    for k in (1, 2, 3):
        ax.plot([30, 32], [16.7 + 8.2 * k] * 2, color=SE, lw=1.0)
    txt(
        2,
        48.6,
        "Shaded files hold identical samples, so the four\ncases belong to one dependency component.",
        S,
        va="center",
    )
    # b: three audit layers
    txt(73.5, 3.2, "b", 9, wt="bold")
    txt(78, 3.2, "Waveform audit of all 535 files", B)
    L = [
        (
            "1",
            "Identity",
            "Digests and shared excerpts,\none index for all roles",
            "28 dependency\ncomponents",
        ),
        (
            "2",
            "Transformed copies",
            "Largest |correlation| over\ntime shifts, any gain",
            "No further link\nabove 0.85",
        ),
        (
            "3",
            "Mixture provenance",
            "Mixture compared with the\nscaled sum of its sources",
            "36 computed,\n109 recorded",
        ),
    ]
    for k, (n, a, b, r) in enumerate(L):
        y = 8 + k * 14.8
        ax.add_patch(Rectangle((74, y), 41, 12.4, facecolor="#D9EAF3", edgecolor=T2C, lw=0.7))
        txt(76, y + 2.9, f"{n}  {a}", M_, wt="bold")
        txt(79, y + 8.1, b, S)
        arrow(115.4, y + 6.2, 119.2, y + 6.2)
        txt(120, y + 6.2, r, S)
    # c: evaluation
    y0 = 57
    txt(1.5, y0, "c", 9, wt="bold")
    txt(6, y0, "Same nested procedure, three grouping units", B)

    def split(x, title, sub, tr, te, cross, note):
        """One evaluation target: development and test partition with grouped recordings."""
        txt(x, y0 + 6, title, M_, wt="bold")
        txt(x, y0 + 10, sub, S)
        ax.add_patch(Rectangle((x, y0 + 13), 25, 14, facecolor="white", edgecolor=GR, lw=0.6))
        ax.add_patch(
            Rectangle(
                (x + 27, y0 + 13), 13, 14, facecolor="white", edgecolor=GR, lw=0.6, ls=(0, (3, 1.5))
            )
        )
        txt(x + 1, y0 + 15.2, "Development", S)
        txt(x + 28, y0 + 15.2, "Test", S)
        for i, (g, l) in enumerate(tr):
            box(x + 1.4 + i * 5.7, y0 + 18.2, 5, 6.8, l, *((SH, SE) if g else ("white", GR)))
        for i, (g, l) in enumerate(te):
            box(x + 28 + i * 5.7, y0 + 18.2, 5, 6.8, l, *((SH, SE) if g else ("white", GR)))
        txt(x, y0 + 30, note, S, va="top")

    split(
        2,
        "T1  nominal triplet",
        "3 folds, 144 groups",
        [(1, "A"), (0, "C"), (0, "D"), (0, "E")],
        [(1, "B"), (0, "F")],
        True,
        "A and B share a source waveform.\nIt may cross the split.",
    )
    split(
        49.5,
        "T2  dependency component",
        "3 folds, 28 groups (primary)",
        [(1, "A"), (1, "B"), (0, "C"), (0, "D")],
        [(0, "E"), (0, "F")],
        False,
        "A and B stay together.\nNo waveform crosses the split.",
    )
    split(
        97,
        "T3  auscultation site",
        "12 folds, one site held out",
        [(1, "A"), (0, "C"), (0, "D"), (0, "E")],
        [(1, "B"), (0, "F")],
        True,
        "A waveform reused at two sites\nmay cross the split.",
    )
    yb = y0 + 39.5
    w = 30.5
    P_ = [
        ("Two group-safe\ninner folds", "#EDEDED", GR),
        ("Hyperparameters, Platt\nmap, fold threshold", "#EDEDED", GR),
        ("Refit on development,\nscore test groups once", "#EDEDED", GR),
        ("AUROC with component\nbootstrap intervals", "#D9EAF3", T2C),
    ]
    for i, (t, f, e) in enumerate(P_):
        x = 2 + i * 35.2
        box(x, yb, w, 9.2, t, f, e)
        if i < 3:
            arrow(x + w + 0.3, yb + 4.6, x + 35.2 - 0.3, yb + 4.6)
    ax.set_ylim(yb + 11, 0)
    fig.set_size_inches(W * MM, (yb + 11) * MM)
    return fig


def scaled_sum(k):
    """Sources and mixture of case k and the scaled sum of Eq. (3), in 16-bit units."""
    import hls_core as hc
    import s01_audit as au

    h, l, m = (
        hc.pcm(r, p + k)[0].astype(np.int64)
        for r, p in (("Mix1", "H"), ("Mix2", "L"), ("Mix3", "M"))
    )
    return h, l, m, au.computed_mixture(h, l)


def figS1(cases=("0119", "0006"), t0=1.0, t1=3.0):
    """Two seconds of a computed and of a recorded mixture with their sources."""
    fig = plt.figure(figsize=(140 * MM, 96 * MM))
    a, b = int(t0 * 4000), int(t1 * 4000)
    t = np.arange(a, b) / 4000
    for c, (k, ti) in enumerate(zip(cases, ("computed mixture", "recorded mixture"))):
        h, l, m, s = scaled_sum(k)
        rows = [
            (h, "Cardiac source", GR),
            (l, "Pulmonary source", GR),
            (s, "Scaled sum, Eq. (3)", T2C),
            (m, "Mixture file", COMP if c == 0 else REC),
            (m - s, "Difference", INK),
        ]
        for i, (v, nm, col) in enumerate(rows):
            ax = axmm(fig, 29 + c * 59, 9 + i * 15.6, 46, 12.6)
            ax.plot(t, v[a:b], color=col, lw=0.5)
            q = max(np.abs(v[a:b]).max(), 1)
            ax.set_xlim(t0, t1)
            ax.set_ylim(-1.15 * q, 1.15 * q)
            ax.set_yticks([-q, 0, q], [f"\u2212{q:,.0f}", "0", f"{q:,.0f}"])
            ax.set_xticks(
                np.arange(t0, t1 + 0.1, 0.5),
                [f"{x:.1f}" for x in np.arange(t0, t1 + 0.1, 0.5)] if i == 4 else [""] * 5,
            )
            if c == 0:
                ax.text(
                    -28 / 46,
                    0.5,
                    nm.replace(" source", "\nsource")
                    .replace("sum, ", "sum,\n")
                    .replace("Mixture ", "Mixture\n"),
                    transform=ax.transAxes,
                    ha="left",
                    va="center",
                    fontsize=SZ[1],
                )
            if i == 0:
                ax.set_title(f"M{k}, {ti}", fontsize=SZ[1], loc="left", pad=3)
            if i == 4:
                ax.set_xlabel("Time (s)", labelpad=2)
        letter(fig, 20 + c * 59, 2, "ab"[c])
    return fig


def figS2():
    """Receiver operating characteristic and precision-recall curves."""
    from sklearn.metrics import precision_recall_curve, roc_curve

    o = pd.read_csv(f"{D}/oof_predictions.csv")
    fig = plt.figure(figsize=(140 * MM, 128 * MM))
    for j, ep in enumerate(("cardiac", "pulmonary")):
        for i, kind in enumerate(("roc", "pr")):
            ax = axmm(fig, 13 + j * 68, 9 + i * 58, 55, 44)
            for t, col in (("T1", T1C), ("T2", T2C)):
                for m, ls in (("LR", "-"), ("SVM", (0, (3, 1.5)))):
                    g = o[(o.target == t) & (o.endpoint == ep) & (o.model == m)]
                    if kind == "roc":
                        x, y, _ = roc_curve(g.y, g.raw)
                    else:  # precision when each recall value is first reached
                        p, r, _ = precision_recall_curve(1 - g.y, -g.raw)
                        u = np.unique(r[:-1])
                        u = u[u > 0]
                        y = [p[:-1][r[:-1] == v].max() for v in u]
                        x = np.r_[0, u]
                        y = np.r_[y[0], y]
                    ax.plot(
                        x,
                        y,
                        color=col,
                        ls=ls,
                        lw=1.0,
                        drawstyle="default" if kind == "roc" else "steps-pre",
                    )
            base = 1 - o[(o.target == "T2") & (o.endpoint == ep) & (o.model == "LR")].y.mean()
            ax.plot(
                [0, 1], [0, 1] if kind == "roc" else [base] * 2, color=INK, lw=0.6, ls=(0, (1, 1.5))
            )
            ax.set_xlim(-0.01, 1.01)
            ax.set_ylim(-0.01, 1.03)
            ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", "0.25", "0.50", "0.75", "1.00"])
            ax.set_yticks([0, 0.25, 0.5, 0.75, 1], ["0", "0.25", "0.50", "0.75", "1.00"])
            ax.set_xlabel(
                "1 \u2212 specificity" if kind == "roc" else "Recall of the normal class",
                labelpad=2,
            )
            ax.set_ylabel(
                ("Sensitivity" if kind == "roc" else "Precision, normal class"), labelpad=2
            )
            if i == 0:
                ax.set_title(
                    ("Cardiac" if j == 0 else "Pulmonary") + " endpoint",
                    fontsize=SZ[1],
                    loc="left",
                    pad=3,
                )
            letter(fig, 1 + j * 68, 2 + i * 58, "abcd"[i * 2 + j])
    h = [
        Line2D([], [], color=c, ls=l, lw=1.0, label=q)
        for c, l, q in (
            (T1C, "-", "T1, logistic regression"),
            (T1C, (0, (3, 1.5)), "T1, RBF support vector machine"),
            (T2C, "-", "T2, logistic regression"),
            (T2C, (0, (3, 1.5)), "T2, RBF support vector machine"),
        )
    ]
    fig.legend(
        handles=h,
        loc="lower center",
        ncol=2,
        bbox_to_anchor=(0.52, 0.0),
        handlelength=2.4,
        columnspacing=2.4,
        borderpad=0.1,
    )
    return fig


def figS3():
    """Repeated partitions and permutation distributions."""
    r = pd.read_csv(f"{D}/repeated_partitions.csv")
    p = pd.read_csv(f"{D}/permutation_null.csv")
    fig = plt.figure(figsize=(140 * MM, 62 * MM))
    for k, (inp, ti) in enumerate((("mixture", "Mixture"), ("isolated source", "Isolated source"))):
        ax = axmm(fig, 13 + k * 32, 9, 28, 42)
        for j, ep in enumerate(("cardiac", "pulmonary")):
            g = r[(r.input == inp) & (r.endpoint == ep)].pivot(
                index="seed", columns="target", values="auroc"
            )
            for i, v in enumerate(g.sort_values("T1").itertuples()):
                x = j * 2.2
                ax.plot([x, x + 1], [v.T1, v.T2], color=LG, lw=0.5, zorder=1)
            ax.plot(
                [j * 2.2] * len(g), g["T1"], "o", ms=2.8, mfc="none", mec=T1C, mew=0.7, zorder=2
            )
            ax.plot(
                [j * 2.2 + 1] * len(g), g["T2"], "s", ms=2.8, mfc="none", mec=T2C, mew=0.7, zorder=2
            )
            for x, t in ((j * 2.2, "T1"), (j * 2.2 + 1, "T2")):
                ax.plot([x - 0.28, x + 0.28], [g[t].median()] * 2, color=INK, lw=1.2, zorder=3)
        ax.axhline(0.5, color=INK, lw=0.6, ls=(0, (3, 2)), zorder=0)
        ax.set_xlim(-0.5, 3.7)
        ax.set_ylim(0, 1.03)
        ax.set_xticks([0, 1, 2.2, 3.2], ["T1", "T2", "T1", "T2"])
        ax.set_yticks(
            [0, 0.25, 0.5, 0.75, 1], ["0", "0.25", "0.50", "0.75", "1.00"] if k == 0 else [""] * 5
        )
        ax.set_title(ti, fontsize=SZ[1], pad=3)
        [
            ax.text(x, -0.165, q, ha="center", va="top", fontsize=SZ[2])
            for x, q in ((0.5, "Cardiac"), (2.7, "Pulmonary"))
        ]
        if k == 0:
            ax.set_ylabel("AUROC, fixed L2 model", labelpad=2)
    for k, ep in enumerate(("cardiac", "pulmonary")):
        ax = axmm(fig, 90, 9 + k * 22.5, 48, 17)
        v = p[(p.endpoint == ep) & (p.draw >= 0)].auroc
        ob = p[(p.endpoint == ep) & (p.draw < 0)].auroc.iloc[0]
        ax.hist(v, np.arange(0.15, 0.91, 0.025), color="#BFBFBF", edgecolor="white", linewidth=0.3)
        ax.axvline(ob, color=T2C, lw=1.4)
        ax.set_xlim(0.15, 0.9)
        ax.set_ylim(0, 165)
        ax.set_yticks([0, 75, 150])
        ax.set_xticks([0.2, 0.4, 0.6, 0.8], ["0.2", "0.4", "0.6", "0.8"] if k else [""] * 4)
        ax.text(
            ob + (0.012 if ep == "cardiac" else -0.012),
            158,
            f"observed {ob:.3f}",
            ha="left" if ep == "cardiac" else "right",
            va="top",
            fontsize=SZ[2],
            color=T2C,
        )
        ax.set_title(ep.capitalize() + " endpoint, T2", fontsize=SZ[1], loc="left", pad=2)
        if k:
            ax.set_xlabel("AUROC after permutation within folds", labelpad=2)
    fig.text(
        82 / 140, 1 - 29 / 62, "Permutations", rotation=90, ha="center", va="center", fontsize=SZ[0]
    )
    letter(fig, 1, 2, "a")
    letter(fig, 79, 2, "b")
    return fig


def figS4(pairs=(("New_MS_139", "New_MS_140"), ("New_AS_001", "New_AS_002"))):
    """Two pairs of files of the second corpus, aligned at the shift found by the screen."""
    import s09_corpus2_audit as ca

    T, X = ca.corpus()
    ix = {f: i for i, f in enumerate(T.file)}
    z = np.load(f"{D}/corpus2_similarity.npz")
    n = len(T)
    fig = plt.figure(figsize=(140 * MM, 74 * MM))
    for c, (u, v) in enumerate(pairs):
        i, j = ix[u], ix[v]
        assert i < j
        k = i * n - i * (i + 1) // 2 + (j - i - 1)
        rho, L = float(z["rho"][k]), int(z["lag"][k])
        x, y = X[i].astype(float), X[j].astype(float)
        lo, hi = max(L, 0), min(len(x), len(y) + L)
        g = float(
            np.dot(x[lo:hi], y[lo - L : hi - L]) / np.dot(y[lo - L : hi - L], y[lo - L : hi - L])
        )
        t0, t1 = min(0, L), max(len(x), len(y) + L)
        d = x[lo:hi] - g * y[lo - L : hi - L]
        for r, (t, w, nm, col) in enumerate(
            (
                (np.arange(len(x)), x, u.replace("New_", "").replace("_", " "), GR),
                (
                    np.arange(len(y)) + L,
                    y * g,
                    v.replace("New_", "").replace("_", " ") + "\n(aligned)",
                    T2C,
                ),
                (np.arange(lo, hi), d, "Difference", INK),
            )
        ):
            ax = axmm(fig, 21 + c * 62, 9 + r * 18.5, 54, 15.5)
            ax.axvspan(lo / ca.SR2, hi / ca.SR2, color="#EFEFEF", lw=0, zorder=0)
            ax.plot(t / ca.SR2, w / 32768, color=col, lw=0.4)
            ax.set_xlim(t0 / ca.SR2, t1 / ca.SR2)
            ax.set_ylim(-1.1, 1.1)
            ax.set_yticks([-1, 0, 1], ["\u22121", "0", "1"] if c == 0 else [""] * 3)
            if r < 2:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel("Time (s)", labelpad=2)
            if c == 0:
                ax.text(
                    -20 / 54,
                    0.5,
                    {0: "First file", 1: "Second file,\naligned", 2: "Difference"}[r],
                    transform=ax.transAxes,
                    ha="left",
                    va="center",
                    fontsize=SZ[1],
                )
            if r == 0:
                ax.set_title(
                    f"{u.replace('New_', '').replace('_', ' ')} and {v.replace('New_', '').replace('_', ' ')}, correlation {rho:.3f}",
                    fontsize=SZ[1],
                    loc="left",
                    pad=3,
                )
        letter(fig, 15 + c * 62 if c else 1, 2, "ab"[c])
    return fig


def graphical_abstract():
    """One square per mixture, packed by dependency component, and two result panels."""
    from matplotlib.patches import Rectangle

    W, H = 130, 58
    fig = plt.figure(figsize=(W * MM, H * MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")
    c = pd.read_csv(f"{D}/case_table.csv")
    g = [v.computed.sort_values(ascending=False).values for _, v in c.groupby("component")]
    p, y, x, row, light = 2.1, 12.2, 1.5, 0, "#CFE3DC"
    for v in g:
        n = len(v)
        k = int(np.ceil(np.sqrt(n)))
        h = int(np.ceil(n / k))
        if x + k * p > 43.6:
            x = 1.5
            y += row * p + 1.5
            row = 0
        for i, q in enumerate(v):
            ax.add_patch(
                Rectangle(
                    (x + (i % k) * p, y + (i // k) * p),
                    1.65,
                    1.65,
                    facecolor=COMP if q else light,
                    edgecolor=COMP if q else REC,
                    lw=0.5,
                )
            )
        ax.add_patch(
            Rectangle(
                (x - 0.45, y - 0.45),
                k * p + 0.5,
                h * p + 0.5,
                facecolor="none",
                edgecolor=GR,
                lw=0.5,
            )
        )
        x += k * p + 1.5
        row = max(row, h)
    t = lambda x, y, s, z=8, **k: ax.text(
        x, y, s, fontsize=z, va=k.pop("va", "top"), linespacing=1.15, **k
    )
    t(1, 1.5, "145 mixed recordings form\n28 dependency components", fontweight="bold")
    y0 = 50.2
    ax.add_patch(Rectangle((1.5, y0), 1.8, 1.8, facecolor=COMP, edgecolor=COMP, lw=0.5))
    t(4.4, y0 + 0.9, "36 computed sums of their sources", 7.5, va="center")
    ax.add_patch(Rectangle((1.5, y0 + 4), 1.8, 1.8, facecolor=light, edgecolor=REC, lw=0.5))
    t(4.4, y0 + 4.9, "109 recorded mixtures", 7.5, va="center")
    I = pd.read_csv(f"{D}/intervals.csv")
    org = I[(I.analysis == "original audio") & (I.target == "T2") & (I.endpoint == "pulmonary")]
    R = pd.read_csv(f"{D}/corpus2_results.csv")
    R = R[R.subset == "all files"]
    P_ = (
        (
            49,
            "Provenance changes the\npulmonary AUROC",
            "Held-out components",
            57,
            [("computed", COMP, "Computed", 1.03), ("recorded", REC, "Recorded", 0.915)],
            lambda k, m: org[(org.subset == k) & (org.model == m)].iloc[0],
            "Mixtures",
            "AUROC",
            0.5,
        ),
        (
            92,
            "Linked files inflate\nheart-sound accuracy",
            f"1,000 files, {pd.read_csv(f'{D}/corpus2_files.csv').component.nunique()} components",
            101,
            [("random", T1C, "Random", 1.03), ("component", T2C, "Component", 0.915)],
            lambda k, m: R[(R.unit == k) & (R.model == m)].iloc[0],
            "Folds",
            "Five-class accuracy",
            0.2,
        ),
    )
    for j, (xt, ti, sub, xa, cond, get, xl, yl, ch) in enumerate(P_):
        t(xt, 1.5, ti, fontweight="bold")
        t(xt, 9.4, sub, 7.5)
        a = axmm(fig, xa, 14.5, 28.5, 28.5)
        for m, mk, dx in (("LR", "o", -0.07), ("SVM", "s", 0.07)):
            r = [get(k, m) for k, *_ in cond]
            a.plot(
                [dx, 1 + dx],
                [q.value for q in r],
                color="#9A9A9A",
                lw=0.8,
                ls="-" if m == "LR" else (0, (3, 1.5)),
                zorder=1,
            )
            for i, (q, (_, col, _, _)) in enumerate(zip(r, cond)):
                a.plot([i + dx] * 2, [q.lo, q.hi], color=col, lw=1.0, zorder=2)
                a.plot(i + dx, q.value, mk, ms=5, color=col, zorder=3)
        for i, (k, col, _, yy) in enumerate(cond):
            a.text(
                i,
                yy,
                f"{get(k, 'LR').value:.2f} / {get(k, 'SVM').value:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
                color=col,
            )
        a.set_xlim(-0.45, 1.45)
        a.set_ylim(0, 1.16)
        a.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "0.25", "0.50", "0.75", "1.00"])
        a.axhline(ch, color=INK, lw=0.6, ls=(0, (3, 2)), zorder=0)
        a.set_xticks([0, 1], [q[2] for q in cond])
        a.tick_params(axis="x", labelsize=7.5)
        a.set_xlabel(xl, labelpad=1.5)
        a.set_ylabel(yl, labelpad=2)
    ax.legend(
        handles=[
            Line2D([], [], color=INK, marker="o", ls="", ms=4.6, label="Logistic regression"),
            Line2D([], [], color=INK, marker="s", ls="", ms=4.6, label="Support vector machine"),
        ],
        loc="lower center",
        bbox_to_anchor=(0.7, 0.0),
        ncol=2,
        fontsize=7.5,
        handletextpad=0.2,
        columnspacing=1.6,
        borderpad=0.1,
    )
    return fig


FIGURES = {
    "Graphical_abstract": graphical_abstract,
    "Figure_1": fig1,
    "Figure_2": fig2,
    "Figure_3": fig3,
    "Figure_4": fig4,
    "Figure_5": fig5,
    "Figure_6": fig6,
    "Figure_S1": figS1,
    "Figure_S2": figS2,
    "Figure_S3": figS3,
    "Figure_S4": figS4,
}
AUDIO = {  # figures that need WAV files
    "Figure_S1": os.environ.get("HLS_RAW", "data/raw"),
    "Figure_S4": os.environ.get("HLS_PCG", "data/pcg"),
}


def main():
    """Writes every figure as PDF."""
    style()
    os.makedirs(F, exist_ok=True)
    for n, f in FIGURES.items():
        if n in AUDIO and not os.path.isdir(AUDIO[n]):
            print(f"{n} left out: no audio in {AUDIO[n]}")
            continue
        g = f()
        g.savefig(os.path.join(F, n + ".pdf"), metadata={"CreationDate": None})
        plt.close(g)
        print(n)


if __name__ == "__main__":
    main()
