"""The CNN of s06_cnn.py with five outputs on the second corpus (PyTorch, CPU).

The configuration is fixed; the class scores of three seeds are averaged.
"""

import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from joblib import Parallel, delayed

from s06_cnn import BATCH, LR, Net

EPOCHS = 40
WD = 1e-4  # weight decay
SEEDS = (0, 1, 2)  # networks trained per fold


def train(X, y, tr, te, seed):
    """Class scores (softmax) of the test files after 40 epochs."""
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    g = np.random.default_rng(seed)
    A, B = (torch.tensor(X[i][:, None], dtype=torch.float32) for i in (tr, te))
    mu, sd = A.mean((0, 1, 3), keepdim=True), A.std((0, 1, 3), keepdim=True) + 1e-6
    A, B = (A - mu) / sd, (B - mu) / sd
    t = torch.tensor(y[tr])
    n = len(t)
    c = torch.bincount(t, minlength=5).float()
    m = Net()
    m.o = nn.Linear(64, 5)
    m.forward = lambda x: m.o(m.d(m.f(x).mean((2, 3))))
    o = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=WD)
    L = nn.CrossEntropyLoss(weight=n / (5 * c))
    for _ in range(EPOCHS):
        m.train()
        p = g.permutation(n)
        for k in range(0, n, BATCH):
            b = p[k : k + BATCH]
            if len(b) < 2:
                continue
            o.zero_grad()
            L(m(A[b]), t[b]).backward()
            o.step()
    m.eval()
    with torch.no_grad():
        return torch.softmax(m(B), 1).numpy()


def main(out):
    """Writes corpus2_oof_cnn.csv."""
    T = pd.read_csv(os.path.join(out, "corpus2_files.csv"))
    z = np.load(os.path.join(out, "corpus2_logmel.npz"))
    assert (z["files"] == T.file.values).all()
    X = z["logmel"]
    C = ["N", "AS", "MR", "MS", "MVP"]
    y = T["class"].map({c: i for i, c in enumerate(C)}).values.astype(np.int64)
    q = pd.read_csv(os.path.join(out, "corpus2_oof.csv"))
    rows, t0 = [], time.time()
    for u in ("random", "component"):
        f = T["fold_" + u].values
        J = [(k, s) for k in range(5) for s in SEEDS]
        r = Parallel(2)(
            delayed(train)(X, y, np.where(f != k)[0], np.where(f == k)[0], s) for k, s in J
        )
        S = np.zeros((len(y), len(SEEDS), 5))
        for (k, s), v in zip(J, r):
            S[np.where(f == k)[0], s] = v
        p = S.mean(1).argmax(1)
        e = q[(q.unit == u) & (q.model == "lookup")]
        assert (e.file.values == T.file.values).all()
        a = [(S[:, s].argmax(1) == y).mean() for s in SEEDS]
        print(
            u,
            "CNN accuracy %.3f" % (p == y).mean(),
            "seeds",
            np.round(a, 3),
            round(time.time() - t0),
            "s",
            flush=True,
        )
        rows.append(
            pd.DataFrame(
                {
                    "unit": u,
                    "model": "CNN",
                    "file": T.file,
                    "component": T.component,
                    "class": T["class"],
                    "fold": f,
                    "exposed": e.exposed.values,
                    "predicted": np.array(C)[p],
                    **{f"seed{s}": np.array(C)[S[:, s].argmax(1)] for s in SEEDS},
                }
            )
        )
    pd.concat(rows).to_csv(os.path.join(out, "corpus2_oof_cnn.csv"), index=False)


if __name__ == "__main__":
    main(os.environ.get("HLS_OUT", "results"))
