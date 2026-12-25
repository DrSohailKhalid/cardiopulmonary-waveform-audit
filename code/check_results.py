"""Checks the result files; no audio is needed.

python code/check_results.py                        recomputes the main numbers of the article
python code/check_results.py --compare results_new  compares a new run with the archived results

The first call reads the archived digests, folds, and out-of-fold predictions and also verifies
CHECKSUMS.sha256. Both calls end with exit code 1 if something does not agree.
"""

import argparse
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")


def table(name, folder=RES):
    """One result file as a data frame."""
    return pd.read_csv(os.path.join(folder, name))


def merged_sizes(sets):
    """Sizes of the groups that remain when all sets with a common element are merged."""
    groups = []
    for s in sets:
        hit = [g for g in groups if g[0] & s]
        new = (set(s).union(*(g[0] for g in hit)), 1 + sum(g[1] for g in hit))
        groups = [g for g in groups if g not in hit] + [new]
    return sorted((g[1] for g in groups), reverse=True)


def hls_cmds():
    """Audit and AUROC of HLS-CMDS as (quantity, article, recomputed)."""
    c, f = table("case_table.csv"), table("file_digests.csv")
    sets = [set(s) for s in zip(c.heart_sha256, c.lung_sha256, c.mixture_sha256)]
    sizes = merged_sizes(sets)
    out = [
        ("HLS-CMDS, files", 535, len(f)),
        ("HLS-CMDS, distinct waveforms", 344, f.sha256_pcm.nunique()),
        ("Mixtures that are computed sums of their sources", 36, int(c.computed.sum())),
        ("Dependency components", 28, len(sizes)),
        ("Dependency components, column of case_table.csv", 28, c.component.nunique()),
        ("Largest component", 36, sizes[0]),
    ]
    for t, name, article in (("t1", "triplet", (41, 48)), ("t2", "component", (0, 0))):
        shared = []
        for k in range(3):
            test = (c[t + "_fold"] == k).values
            dev = set().union(*(s for s, v in zip(sets, test) if not v))
            shared.append(len(dev & set().union(*(s for s, v in zip(sets, test) if v))))
        q = f"Waveforms in development and test, {name} folds"
        out += [(q + ", fewest", article[0], min(shared)), (q + ", most", article[1], max(shared))]
    o = table("oof_predictions.csv").merge(c[["id", "computed"]], on="id")
    a = table("oof_added.csv")
    a = a[(a.analysis == "isolated_source") & (a.endpoint == "cardiac")]
    auc = lambda d: roc_auc_score(d.y, d.raw)
    values = {"LR": (0.821, 0.962, 0.756, 0.828, 0.636), "SVM": (0.838, 0.954, 0.755, 0.855, 0.639)}
    for m, v in values.items():
        d = o[(o.target == "T2") & (o.endpoint == "pulmonary") & (o.model == m)]
        s = a[a.model == m]
        out += [
            (f"Pulmonary AUROC, component folds, {m}", v[0], auc(d)),
            (f"Pulmonary AUROC, computed mixtures, {m}", v[1], auc(d[d.computed])),
            (f"Pulmonary AUROC, recorded mixtures, {m}", v[2], auc(d[~d.computed])),
            (f"Cardiac AUROC, isolated source, triplet folds, {m}", v[3], auc(s[s.target == "T1"])),
            (
                f"Cardiac AUROC, isolated source, component folds, {m}",
                v[4],
                auc(s[s.target == "T2"]),
            ),
        ]
    return out


def second_corpus():
    """Audit and accuracy of the second corpus as (quantity, article, recomputed)."""
    t, e = table("corpus2_files.csv"), table("corpus2_shared_excerpts.csv")
    rho = np.load(os.path.join(RES, "corpus2_similarity.npz"))["rho"]
    size = t.component.value_counts()
    out = [
        ("Second corpus, files", 1000, len(t)),
        ("Second corpus, distinct waveforms", 1000, t.sha256_pcm.nunique()),
        ("Pairs of files that share an excerpt", 487, len(e)),
        ("Pairs of files with a correlation above 0.9", 21063, int((rho > 0.9).sum())),
        ("Components", 123, len(size)),
        ("Largest component of the second corpus", 120, int(size.iloc[0])),
        ("Files with a linked file", 986, int(size[size > 1].sum())),
    ]
    o = pd.concat([table("corpus2_oof.csv"), table("corpus2_oof_cnn.csv")])
    values = {
        "LR": (0.981, 0.730),
        "SVM": (0.989, 0.749),
        "CNN": (0.976, 0.733),
        "lookup": (0.971, 0.478),
    }
    for m, v in values.items():
        for u, x in zip(("random", "component"), v):
            d = o[(o.model == m) & (o.unit == u)]
            out.append((f"Accuracy, {u} folds, {m}", x, float((d.predicted == d["class"]).mean())))
    return out


def checksums():
    """Files that are missing or changed relative to CHECKSUMS.sha256."""
    path, bad, n = os.path.join(ROOT, "CHECKSUMS.sha256"), [], 0
    if not os.path.exists(path):
        return ["CHECKSUMS.sha256 is missing"], 0
    for line in open(path, encoding="utf-8"):
        digest, name = line.rstrip("\n").split("  ", 1)
        p, n = os.path.join(ROOT, name), n + 1
        if not os.path.exists(p):
            bad.append("missing: " + name)
        elif hashlib.sha256(open(p, "rb").read()).hexdigest() != digest:
            bad.append("changed: " + name)
    return bad, n


def difference(name, new):
    """Largest numerical difference between an archived file and its new version, or a message."""
    a, b = os.path.join(RES, name), os.path.join(new, name)
    if name.endswith(".json"):
        return 0.0 if json.load(open(a)) == json.load(open(b)) else "content differs"
    if name.endswith(".npz"):
        x, y = np.load(a), np.load(b)
        if x.files != y.files or any(x[k].shape != y[k].shape for k in x.files):
            return "arrays differ"
        return max(float(np.abs(x[k] - y[k]).max(initial=0)) for k in x.files)
    x, y = pd.read_csv(a), pd.read_csv(b)
    if "model" in x and "model" in y and "CNN" not in set(y.model):  # run with --skip-cnn
        x = x[x.model != "CNN"].reset_index(drop=True)
    if list(x.columns) != list(y.columns) or len(x) != len(y):
        return "rows or columns differ"
    worst = 0.0
    for c in x.columns:
        if x[c].dtype.kind in "if" and y[c].dtype.kind in "if":
            u, v = x[c].to_numpy(float), y[c].to_numpy(float)
            if (np.isnan(u) != np.isnan(v)).any():
                return f"missing values differ in {c}"
            worst = max(worst, float(np.nanmax(np.abs(u - v), initial=0)))
        elif not x[c].fillna("").astype(str).equals(y[c].fillna("").astype(str)):
            return f"entries differ in {c}"
    return worst


def compare(new, tolerance):
    """Compares all result files of a new run with the archived ones.

    Rows of the CNN are left out if the new run has none.
    """
    ok = True
    for name in sorted(os.listdir(RES)):
        if not name.endswith((".csv", ".json", ".npz")):
            continue
        if not os.path.exists(os.path.join(new, name)):
            print(f"not in {new}: {name}")
            continue
        d = difference(name, new)
        good = not isinstance(d, str) and d <= tolerance
        ok &= good
        text = d if isinstance(d, str) else "identical" if d == 0 else f"largest difference {d:.1e}"
        print(f"{'ok      ' if good else 'DIFFERS '} {name}: {text}")
    return ok


def main():
    """Prints one line per check."""
    p = argparse.ArgumentParser(description="Checks the result files; no audio is needed.")
    p.add_argument("--compare", metavar="FOLDER", help="output folder of a new run")
    p.add_argument("--tolerance", type=float, default=1e-6, help="accepted numerical difference")
    a = p.parse_args()
    if a.compare:
        ok = compare(a.compare, a.tolerance)
    else:
        ok = True
        print(f"{'':9}{'quantity':62}{'recomputed':>10}{'article':>10}")
        for q, article, value in hls_cmds() + second_corpus():
            good = abs(value - article) <= (0 if isinstance(article, int) else 0.0005 + 1e-12)
            ok &= bool(good)
            f = "10,d" if isinstance(article, int) else "10.3f"
            print(f"{'ok      ' if good else 'DIFFERS '} {q:62}{value:{f}}{article:{f}}")
        bad, n = checksums()
        ok &= not bad
        print("\n".join(bad) if bad else f"ok       {n} files agree with CHECKSUMS.sha256")
    print("All checks passed." if ok else "Some checks failed.")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
