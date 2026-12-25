"""Shared excerpts and transformed copies among all distinct waveforms of HLS-CMDS.

The exact search finds files that overlap in time. The correlation screen (Eq. 2) finds rescaled,
inverted, and time-shifted copies.
"""

import itertools
import os

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import hls_core as hc
import hls_eval as he
from hls_ncc import NCC, shared_excerpts

P = lambda f: os.path.join(hc.OUT, f)


def matrix(A):
    """Largest correlation and its lag for all pairs of distinct waveforms."""
    rep = A.drop_duplicates("sha256_pcm").reset_index(drop=True)
    E = NCC(np.stack([hc.signal(r.role, r.file) for r in rep.itertuples()]))
    n = len(rep)
    V = np.zeros((n, n))
    G = np.zeros((n, n), int)
    for i, b, l in Parallel(2, prefer="threads")(
        delayed(lambda i: (i, *E.row(i, np.arange(i + 1, n))))(i) for i in range(n - 1)
    ):
        V[i, i + 1 :] = b
        G[i, i + 1 :] = l
    return rep, V, G


def positive_control(A):
    """Screens a rescaled, inverted, shifted, and requantized copy of every distinct waveform.

    The largest correlation must be close to 1.
    """
    g_ = np.random.default_rng(0)
    out = []
    for r in A.drop_duplicates("sha256_pcm").itertuples():
        x = hc.pcm(r.role, r.file)[0].astype(float)
        g, s, sg = g_.uniform(0.25, 4), int(g_.integers(400, 40001)), g_.choice([-1, 1])
        g = min(g, 32767 / np.abs(x).max())
        y = np.round(sg * g * x)
        y = np.concatenate([y[s:], np.zeros(s)])
        v, l = NCC(np.stack([x - x.mean(), y - y.mean()])).row(0, [1])
        out.append(
            dict(role=r.role, file=r.file, gain=sg * g, shift=s, rho=float(v[0]), lag=int(l[0]))
        )
    return pd.DataFrame(out)


def sound_types(mix):
    """Sound types of every file: one for an isolated recording, two for a mixture."""
    t = {}
    for role, col in (("HS", "Heart Sound"), ("LS", "Lung Sound")):
        m = pd.read_csv(os.path.join(hc.META, role + ".csv"))
        m.columns = [c.strip() for c in m.columns]
        for i, v in zip(
            m[col + " ID"].astype(str).str.strip(), m[col + " Type"].astype(str).str.strip()
        ):
            # LS.csv codes fine and coarse crackles as C and G, the file names as FC and CC
            t[(role, i.replace("_C_", "_FC_").replace("_G_", "_CC_") if role == "LS" else i)] = {
                col[:5].strip() + " " + v
            }
    for r in mix.itertuples(index=False):
        q = dict(zip(mix.columns, r))
        h, l = "Heart " + q["Heart Sound Type"], "Lung " + q["Lung Sound Type"]
        t[("Mix1", q["Heart Sound ID"])] = {h}
        t[("Mix2", q["Lung Sound ID"])] = {l}
        t[("Mix3", q["Mixed Sound ID"])] = {h, l}
    return t


def main():
    """Writes the similarity_*.csv tables and similarity_pairs.npz."""
    d = he.load(features=False)
    A = pd.read_csv(P("file_digests.csv"))
    comp = pd.read_csv(P("mixture_provenance.csv")).computed.values.astype(bool)
    rep, V, G = matrix(A)
    pos = {s: i for i, s in enumerate(rep.sha256_pcm)}
    n = len(rep)
    iu = np.triu_indices(n, 1)
    v = V[iu]
    e = [
        (rep.role[i], rep.file[i], rep.role[j], rep.file[j], L, o)
        for i, j, L, o in shared_excerpts(
            [hc.pcm(r.role, r.file)[0] for r in rep.itertuples()], hc.SR // 20
        )
    ]
    pd.DataFrame(e, columns=["role_1", "file_1", "role_2", "file_2", "shift", "overlap"]).to_csv(
        P("similarity_shared_excerpts.csv"), index=False
    )
    print("pairs of distinct waveforms that share an excerpt:", len(e))
    pc = positive_control(A)
    pc.to_csv(P("similarity_positive_control.csv"), index=False)
    print("positive control: smallest rho %.4f of %d copies" % (pc.rho.min(), len(pc)))
    own = {
        tuple(sorted((pos[d.M[i]], pos[s]))): d.ids[i]
        for i in np.where(comp)[0]
        for s in (d.H[i], d.L[i])
    }
    isown = np.array([(a, b) in own for a, b in zip(*iu)])
    np.savez_compressed(
        P("similarity_pairs.npz"),
        other=v[~isown].astype(np.float32),
        own=v[isown].astype(np.float32),
    )
    name = [f"{r.role} {r.file}" for r in rep.itertuples()]
    o = np.argsort(-v)
    st = sound_types(d.mix)
    ty = [st[(r.role, r.file)] for r in rep.itertuples()]
    q = np.array([bool(ty[a] & ty[b]) for a, b in zip(*iu)])
    print(
        "pairs above 0.7 outside own sources:",
        int(((v > 0.7) & ~isown).sum()),
        "sharing a sound type:",
        int(((v > 0.7) & ~isown & q).sum()),
        "| share among all other pairs %.3f" % q[~isown].mean(),
    )
    top = pd.DataFrame(
        [
            dict(
                waveform_1=name[iu[0][k]],
                waveform_2=name[iu[1][k]],
                rho=v[k],
                lag=G[iu[0][k], iu[1][k]],
                computed_mixture_with_own_source=bool(isown[k]),
                mixture=own.get((iu[0][k], iu[1][k]), ""),
                shared_sound_type=bool(ty[iu[0][k]] & ty[iu[1][k]]),
            )
            for k in o[: max(60, int((v > 0.7).sum()))]
        ]
    )
    top.to_csv(P("similarity_top_pairs.csv"), index=False)
    print(
        "pairs",
        len(v),
        "above 0.9:",
        int((v > 0.9).sum()),
        "of which computed mixture with own source:",
        int(((v > 0.9) & isown).sum()),
        "largest other %.4f" % v[~isown].max(),
    )
    # components when links above a threshold are added
    V = V + V.T
    tri = [{pos[d.H[i]], pos[d.L[i]], pos[d.M[i]]} for i in range(145)]
    by = {}
    rows = []
    for i in range(145):
        for k in tri[i]:
            by.setdefault(k, []).append(i)
    for tau in (0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.60, 0.50):
        extra = [{("w", k) for k in tri[i]} for i in range(145)]
        for a, b in itertools.combinations(sorted(by), 2):
            if V[a, b] > tau:
                extra[by[a][0]].add((a, b))
                extra[by[b][0]].add((a, b))
        g, sz = hc.components(extra)
        rows.append(
            dict(
                threshold=tau,
                components=len(sz),
                largest=sz[0],
                single=sum(s == 1 for s in sz),
                cardiac_normal=len(set(g[d.yh == 0])),
                pulmonary_normal=len(set(g[d.yl == 0])),
            )
        )
    pd.DataFrame(rows).to_csv(P("similarity_thresholds.csv"), index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    # every mixture against its declared sources, relative to all other sources of the same role
    rows = []
    for i in range(145):
        for role, src, pool in (
            ("cardiac", d.H, sorted(set(d.H))),
            ("pulmonary", d.L, sorted(set(d.L))),
        ):
            w = np.array([V[pos[d.M[i]], pos[s]] for s in pool])
            q = V[pos[d.M[i]], pos[src[i]]]
            oth = np.array([s != src[i] for s in pool])
            rows.append(
                dict(
                    id=d.ids[i],
                    computed=comp[i],
                    role=role,
                    rho_declared=q,
                    share_of_other_sources_below=float((w[oth] < q).mean()),
                )
            )
    q = pd.DataFrame(rows)
    q.to_csv(P("similarity_declared_sources.csv"), index=False)
    print(
        q.groupby(["computed", "role"])[["rho_declared", "share_of_other_sources_below"]]
        .median()
        .round(3)
        .to_string()
    )


if __name__ == "__main__":
    main()
