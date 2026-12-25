"""Compact two-dimensional CNN on log-Mel windows under the same nested design (PyTorch, CPU)."""

import json
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score

EPOCHS = (10, 20, 40)  # numbers of epochs compared in the inner folds
WDS = (1e-4, 1e-2)  # weight decays compared in the inner folds
SEEDS = (0, 1, 2, 3, 4)  # networks trained per outer fold
LR = 1e-3  # learning rate
BATCH = 32  # windows per batch


class Net(nn.Module):
    """Three convolution blocks, average pooling, dropout, and one linear output."""

    def __init__(self):
        super().__init__()

        def b(i, o):
            """3 x 3 convolution, batch normalization, ReLU, and 2 x 2 max pooling."""
            return nn.Sequential(
                nn.Conv2d(i, o, 3, padding=1, bias=False),
                nn.BatchNorm2d(o),
                nn.ReLU(),
                nn.MaxPool2d(2),
            )

        self.f = nn.Sequential(b(1, 16), b(16, 32), b(32, 64))
        self.d = nn.Dropout(0.3)
        self.o = nn.Linear(64, 1)

    def forward(self, x):
        return self.o(self.d(self.f(x).mean((2, 3)))).squeeze(1)


def windows(X, ids):
    """All windows of the recordings ids as single-channel images."""
    return torch.tensor(X[ids].reshape(-1, 1, *X.shape[2:]), dtype=torch.float32)


def train(X, y, tr, te, wd, seed, marks):
    """Trains on the recordings tr; returns the mean window logits of te at the epochs in marks."""
    torch.manual_seed(seed)
    g = np.random.default_rng(seed)
    A = windows(X, tr)
    mu, sd = A.mean((0, 1, 3), keepdim=True), A.std((0, 1, 3), keepdim=True) + 1e-6
    A = (A - mu) / sd
    B = (windows(X, te) - mu) / sd
    t = torch.tensor(np.repeat(y[tr], X.shape[1]), dtype=torch.float32)
    n = len(t)
    w = torch.where(t == 1, n / (2 * t.sum()), n / (2 * (n - t.sum())))
    m = Net()
    o = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=wd)
    out = {}
    for e in range(1, max(marks) + 1):
        m.train()
        p = g.permutation(n)
        for k in range(0, n, BATCH):
            b = p[k : k + BATCH]
            if len(b) < 2:
                continue
            o.zero_grad()
            l = nn.functional.binary_cross_entropy_with_logits(m(A[b]), t[b], weight=w[b])
            l.backward()
            o.step()
        if e in marks:
            m.eval()
            with torch.no_grad():
                out[e] = m(B).numpy().reshape(len(te), -1).mean(1)
    return out


def fold(X, y, f):
    """One outer fold: settings are selected in the inner folds, then five seeds are trained."""
    torch.set_num_threads(1)
    tr, te, ia = (np.array(f[k]) for k in ("train", "test", "inner"))
    best = (-1,)
    for wd in WDS:
        o = {e: np.full(len(tr), np.nan) for e in EPOCHS}
        for k in np.unique(ia):
            a, b = tr[ia != k], tr[ia == k]
            if len(np.unique(y[a])) < 2:
                continue
            for e, s in train(X, y, a, b, wd, 0, EPOCHS).items():
                o[e][ia == k] = s
        for e in EPOCHS:
            q = ~np.isnan(o[e])
            s = roc_auc_score(y[tr][q], o[e][q])
            if s > best[0]:
                best = (s, wd, e)
    _, wd, e = best
    return (
        te,
        np.stack([train(X, y, tr, te, wd, s, (e,))[e] for s in SEEDS], 1),
        dict(wd=wd, epochs=e, inner_auroc=float(best[0])),
    )


def main(out):
    """Writes oof_cnn.csv and cnn_models.json."""
    L = json.load(open(os.path.join(out, "locked_folds.json")))
    F = np.load(os.path.join(out, "features.npz"))
    assert list(F["ids"]) == L["ids"]
    X = F["logmel"]
    rows, info, t0 = [], {}, time.time()
    for ep, k in (("cardiac", "yh"), ("pulmonary", "yl")):
        y = np.array(L[k])
        for t in ("T1", "T2"):
            r = Parallel(2)(delayed(fold)(X, y, f) for f in L["folds"][t])
            S = np.full((len(y), len(SEEDS)), np.nan)
            fid = np.full(len(y), -1)
            for i, (te, s, _) in enumerate(r):
                S[te] = s
                fid[te] = i
            info[f"{t}|{ep}"] = [q for *_, q in r]
            m = S.mean(1)
            for i in range(len(y)):
                rows.append(
                    dict(
                        target=t,
                        endpoint=ep,
                        model="CNN",
                        id=L["ids"][i],
                        component=L["comp"][i],
                        fold=fid[i],
                        raw=m[i],
                        y=y[i],
                        **{f"seed{s}": S[i, j] for j, s in enumerate(SEEDS)},
                    )
                )
            print(
                t,
                ep,
                "CNN AUROC %.3f" % roc_auc_score(y, m),
                "seeds",
                [round(roc_auc_score(y, S[:, j]), 3) for j in range(len(SEEDS))],
                [tuple(q.values()) for *_, q in r],
                round(time.time() - t0),
                "s",
                flush=True,
            )
    pd.DataFrame(rows).to_csv(os.path.join(out, "oof_cnn.csv"), index=False)
    json.dump(info, open(os.path.join(out, "cnn_models.json"), "w"))
    print("parameters", sum(p.numel() for p in Net().parameters()))


if __name__ == "__main__":
    main(os.environ.get("HLS_OUT", "results"))
