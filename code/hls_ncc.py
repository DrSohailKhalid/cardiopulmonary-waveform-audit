"""Largest absolute normalized cross-correlation over all lags with a minimum overlap (Eq. 2).

The value does not change with gain, offset, polarity, or time shift. NCC handles recordings of
equal length and NCCVar recordings of any length. shared_excerpts is an exact search for files
that overlap in time without being equal.
"""

import numpy as np
from scipy.fft import irfft, next_fast_len, rfft


class NCC:
    """Correlation screen for signals of equal length; X holds one mean-centered signal per row."""

    def __init__(self, X, min_overlap=20000):
        X = np.asarray(X, float)
        self.n = X.shape[1]
        self.nf = next_fast_len(2 * self.n)
        self.F = rfft(X, self.nf, axis=1)
        self.cs = np.concatenate([np.zeros((len(X), 1)), np.cumsum(X**2, axis=1)], axis=1)
        self.lags = np.arange(-(self.n - min_overlap), self.n - min_overlap + 1)

    def row(self, i, js):
        """max |NCC| and its lag between signal i and every signal in js."""
        n, L = self.n, self.lags
        pos = L >= 0
        js = np.asarray(js)
        e1 = np.empty(len(L))
        e1[pos] = self.cs[i, n] - self.cs[i, L[pos]]
        e1[~pos] = self.cs[i, n + L[~pos]]
        best = np.empty(len(js))
        lag = np.empty(len(js), int)
        for a, j in enumerate(js):
            r = irfft(self.F[i] * np.conj(self.F[j]), self.nf)[L % self.nf]
            e2 = np.empty(len(L))
            e2[pos] = self.cs[j, n - L[pos]]
            e2[~pos] = self.cs[j, n] - self.cs[j, -L[~pos]]
            v = np.abs(r) / np.sqrt(np.maximum(e1 * e2, 1e-20))
            k = int(v.argmax())
            best[a], lag[a] = v[k], L[k]
        return best, lag


class NCCVar:
    """Correlation screen for signals of any length.

    At least min_overlap common samples are required at every lag. Lag L pairs x_i[n + L] with
    x_j[n], so that x_j starts L samples after x_i.
    """

    def __init__(self, X, min_overlap):
        self.n = np.array([len(x) for x in X])
        self.m = min_overlap
        top = self.n.max()
        self.nf = next_fast_len(2 * top)
        Z = np.stack([np.pad(x / np.abs(x).max(), (0, top - len(x))) for x in X])
        self.F = rfft(Z.astype(np.float32), self.nf, axis=1)
        self.E = np.concatenate([np.zeros((len(X), 1)), np.cumsum(Z**2, axis=1)], axis=1)

    def row(self, i, js, block=64):
        """max |NCC| and its lag between signal i and every signal in js."""
        n, js = self.n, np.asarray(js)
        best, lag = np.zeros(len(js), np.float32), np.zeros(len(js), int)
        for a in range(0, len(js), block):
            r = irfft(self.F[i][None] * np.conj(self.F[js[a : a + block]]), self.nf, axis=1)
            for k, j in enumerate(js[a : a + block]):
                L = np.arange(self.m - n[j], n[i] - self.m + 1)
                s, e = np.maximum(L, 0), np.minimum(n[i], n[j] + L)
                v = np.abs(r[k][L % self.nf]) / np.sqrt(
                    np.maximum(
                        (self.E[i][e] - self.E[i][s]) * (self.E[j][e - L] - self.E[j][s - L]), 1e-12
                    )
                )
                q = int(v.argmax())
                best[a + k], lag[a + k] = v[q], L[q]
        return best, lag


def shared_excerpts(X, k):
    """Files that are cut from one recording and overlap in time.

    X holds the decoded 16-bit samples. The result lists (i, j, shift, overlap) for the pairs in
    which the first k samples of file j occur in file i and both files agree in every sample of
    their overlap. A file is skipped when its first k samples take fewer than 10 values, because
    silence matches silence; this is the case for no file of the two corpora.
    """
    B = [np.asarray(x, "<i2").tobytes() for x in X]
    out = []
    for j, y in enumerate(X):
        if np.unique(y[:k]).size < 10:
            print("not searched:", j)
            continue
        for i in range(len(X)):
            p = B[i].find(B[j][: 2 * k]) if i != j else -1
            while p >= 0:
                L = p // 2
                o = min(len(X[i]) - L, len(y))
                if p % 2 == 0 and np.array_equal(X[i][L : L + o], y[:o]):
                    out.append((i, j, L, o))
                    break
                p = B[i].find(B[j][: 2 * k], p + 1)
    return out
