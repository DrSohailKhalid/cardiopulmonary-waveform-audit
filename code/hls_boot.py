"""Dependency-cluster bootstrap of the AUROC.

Components are drawn with replacement, and all recordings of a drawn component are kept. With W
the number of times each component was drawn, the AUROC of a draw is W A W' / W B W'. A holds the
wins and B the number of pairs between the abnormal recordings of one component and the normal
recordings of another.
"""

import numpy as np
from sklearn.metrics import roc_auc_score


class Boot:
    """Bootstrap draws of the components and the statistics computed from them.

    comp: component label of every recording; seed: seed of the generator; n: number of draws.
    """

    def __init__(self, comp, seed, n=10000):
        c = np.asarray(comp).astype(str)
        self.u = np.unique(c)
        self.ix = np.searchsorted(self.u, c)
        self.n = n
        self.rng = np.random.default_rng(seed)
        self.draw()

    def draw(self):
        """Makes a new set of draws: W[d, j] counts how often component j occurs in draw d."""
        k = len(self.u)
        I = np.stack([self.rng.choice(k, k, replace=True) for _ in range(self.n)])
        self.W = np.stack([(I == j).sum(1) for j in range(k)], 1).astype(float)
        return self

    def ratio(self, a, b, win):
        """Share of wins in every draw; a and b are the components of the two members of a pair."""
        k = len(self.u)
        A, B = np.zeros((k, k)), np.zeros((k, k))
        np.add.at(A, (a, b), win)
        np.add.at(B, (a, b), 1.0)
        num, den = (np.einsum("ij,jk,ik->i", self.W, M, self.W) for M in (A, B))
        return np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)

    def auc(self, y, s):
        """AUROC of the scores s for the labels y in every draw; missing scores are left out."""
        p, q = np.where((y == 1) & ~np.isnan(s))[0], np.where((y == 0) & ~np.isnan(s))[0]
        K = (s[p][:, None] > s[q][None, :]) + 0.5 * (s[p][:, None] == s[q][None, :])
        return self.ratio(
            self.ix[p][:, None].repeat(len(q), 1), self.ix[q][None, :].repeat(len(p), 0), K
        )

    def ci(self, y, s, mask=None):
        """(estimate, lower, upper, valid draws, draws) for the recordings in mask with a score."""
        s = np.array(s, float)
        if mask is not None:
            s[~mask] = np.nan
        m = ~np.isnan(s)
        v = self.auc(y, s)
        return (roc_auc_score(y[m], s[m]), *limits(v), v)


def limits(v):
    """2.5th and 97.5th percentiles of the valid draws, and the number of valid draws."""
    ok = ~np.isnan(v)
    return (*np.percentile(v[ok], [2.5, 97.5]), int(ok.sum()))


def diff(a, b):
    """Difference of two results of Boot.ci that used the same draws."""
    v = a[4] - b[4]
    return (a[0] - b[0], *limits(v), v)
