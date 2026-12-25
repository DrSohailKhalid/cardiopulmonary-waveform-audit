"""Waveform audit of the second corpus: the public heart-sound files of Yaseen et al. (2018).

The corpus has 1,000 WAV files (8 kHz, 16 bit), 200 for each of the classes N, AS, MR, MS, and
MVP. HLS_PCG (default data/pcg) holds one folder per class. Two files are linked when they share
an excerpt sample by sample or when their correlation (Eq. 2) exceeds 0.9.
"""

import glob
import hashlib
import os
import wave

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import hls_core as hc
from hls_ncc import NCCVar, shared_excerpts

PCG = os.environ.get("HLS_PCG", "data/pcg")
P = lambda f: os.path.join(hc.OUT, f)
CLASSES = ("N", "AS", "MR", "MS", "MVP")
SR2 = 8000  # sampling rate
OVERLAP = 8000  # the copy screen needs at least 1 s of overlap
TAU = 0.90  # two files with a larger correlation are linked
LEVELS = (1.0, 0.99, 0.98, 0.97, 0.95, 0.90, 0.85, 0.80)  # 1.0: shared excerpts only


def decode(path):
    """Decoded samples of one WAV file after a check of its format."""
    with wave.open(path, "rb") as w:
        assert (w.getnchannels(), w.getsampwidth(), w.getframerate()) == (1, 2, SR2), path
        return np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")


def corpus():
    """Table of the files in canonical order (class, file name) and the decoded samples."""
    rows, X = [], []
    for c in CLASSES:
        f = sorted(glob.glob(os.path.join(PCG, c, "**", "*.wav"), recursive=True))
        assert len(f) == 200, (c, len(f))
        for p in f:
            x = decode(p)
            X.append(x)
            rows.append(
                {
                    "class": c,
                    "file": os.path.basename(p)[:-4],
                    "samples": len(x),
                    "sha256_pcm": hashlib.sha256(x.tobytes()).hexdigest(),
                }
            )
    return pd.DataFrame(rows), X


def square():
    """Symmetric matrix of the correlations in the order of corpus2_files.csv."""
    r = np.load(P("corpus2_similarity.npz"))["rho"]
    n = int((1 + np.sqrt(1 + 8 * len(r))) / 2)
    V = np.zeros((n, n), np.float32)
    V[np.triu_indices(n, 1)] = r
    return V + V.T


def linked(V, tau, S):
    """Links (boolean matrix), component labels, and component sizes.

    Two files are linked when they share an excerpt (index pairs S) or have rho > tau.
    """
    K = V > tau
    K[S[:, 0], S[:, 1]] = K[S[:, 1], S[:, 0]] = True
    keys = [{("file", i)} for i in range(len(V))]
    for a, b in np.argwhere(np.triu(K, 1)):
        keys[a].add((a, b))
        keys[b].add((a, b))
    return K, *hc.components(keys)


def screen(X):
    """Correlation and shift of all pairs; HLS_REUSE=1 reads them from the output folder."""
    n = len(X)
    iu = np.triu_indices(n, 1)
    f = P("corpus2_similarity.npz")
    if os.environ.get("HLS_REUSE") == "1" and os.path.exists(f):
        z = np.load(f)
        return z["rho"], z["lag"]
    E = NCCVar([x - x.mean() for x in (y.astype(float) for y in X)], OVERLAP)
    V, G = np.zeros((n, n), np.float32), np.zeros((n, n), np.int32)
    for i, (b, l) in enumerate(
        Parallel(2, prefer="threads")(delayed(E.row)(i, np.arange(i + 1, n)) for i in range(n - 1))
    ):
        V[i, i + 1 :], G[i, i + 1 :] = b, l
    np.savez_compressed(f, rho=V[iu], lag=G[iu])
    return V[iu], G[iu]


def positive_control(T, X):
    """Screens one rescaled, inverted, trimmed, and requantized copy of every file.

    At least 1 s and 10% of the energy of the file remain in the copy.
    """
    g_ = np.random.default_rng(0)
    out = []
    for i, x in enumerate(X):
        x = x.astype(float)
        g, sg = g_.uniform(0.25, 1), g_.choice([-1, 1])
        while True:
            s = int(g_.integers(400, len(x) - OVERLAP + 1))
            if (x[s:] ** 2).sum() >= 0.1 * (x**2).sum():
                break
        y = np.round(sg * g * x)[s:]
        r, l = NCCVar([x - x.mean(), y - y.mean()], OVERLAP).row(0, [1])
        out.append(dict(file=T.file[i], gain=sg * g, shift=s, rho=float(r[0]), lag=int(l[0])))
    return pd.DataFrame(out)


def main():
    """Writes corpus2_files.csv, corpus2_similarity.npz, and the audit tables."""
    T, X = corpus()
    n = len(T)
    c = T["class"].values
    m = T.samples.values
    num = T.file.str.extract(r"(\d+)$")[0].astype(int).values
    print(
        n,
        "files,",
        T.sha256_pcm.nunique(),
        "distinct waveforms, duration %.2f to %.2f s" % (m.min() / SR2, m.max() / SR2),
    )
    v, lag = screen(X)
    iu = np.triu_indices(n, 1)
    same = c[iu[0]] == c[iu[1]]
    V = square()
    assert np.array_equal(V[iu], v)
    e = np.array(shared_excerpts(X, SR2 // 20))
    S = pd.DataFrame(
        dict(
            file_1=T.file.values[e[:, 0]],
            file_2=T.file.values[e[:, 1]],
            same_class=c[e[:, 0]] == c[e[:, 1]],
            number_difference=num[e[:, 1]] - num[e[:, 0]],
            shift_s=e[:, 2] / SR2,
            overlap_s=e[:, 3] / SR2,
            rho=V[e[:, 0], e[:, 1]],
        )
    )
    S.to_csv(P("corpus2_shared_excerpts.csv"), index=False)
    print(
        "pairs that share an excerpt:",
        len(S),
        "files",
        len(set(e[:, 0]) | set(e[:, 1])),
        "same class",
        int(S.same_class.sum()),
        "consecutive numbers",
        int((S.number_difference.abs() == 1).sum()),
        "| overlap %.2f to %.2f s, median %.2f s"
        % (S.overlap_s.min(), S.overlap_s.max(), S.overlap_s.median()),
    )
    pc = positive_control(T, X)
    pc.to_csv(P("corpus2_positive_control.csv"), index=False)
    print(
        "positive control: smallest rho %.4f, shift recovered in %d of %d"
        % (pc.rho.min(), (pc.lag == pc["shift"]).sum(), n)
    )
    rows = []
    for tau in LEVELS:
        K, q, sz = linked(V, tau, e)
        k = K[iu]
        w = v > tau
        rows.append(
            dict(
                threshold=tau,
                pairs_above=int(w.sum()),
                same_class_above=int((w & same).sum()),
                linked_pairs=int(k.sum()),
                linked_files=int(K.any(1).sum()),
                components=len(sz),
                single=sum(s == 1 for s in sz),
                largest=sz[0],
                **{f"components_{a}": len(set(q[c == a])) for a in CLASSES},
                mixed_class=int((pd.DataFrame(dict(q=q, c=c)).groupby("q").c.nunique() > 1).sum()),
            )
        )
        if tau == TAU:
            T["component"] = q
    R = pd.DataFrame(rows)
    R.to_csv(P("corpus2_thresholds.csv"), index=False)
    print(R.to_string(index=False))
    T.to_csv(P("corpus2_files.csv"), index=False)
    w = T.groupby("component")["class"].nunique()
    print(
        "components with several classes:",
        {i: T[T.component == i]["class"].value_counts().to_dict() for i in w[w > 1].index},
        "| largest rho between classes %.3f, pairs between classes above %.1f: %d of %d"
        % (v[~same].max(), TAU, (v[~same] > TAU).sum(), (~same).sum()),
    )


if __name__ == "__main__":
    main()
