"""Waveform audit of HLS-CMDS: digests, dependency components, provenance, and partitions."""

import hashlib
import json
import os

import numpy as np
import pandas as pd

import hls_core as hc
import hls_eval as he


def files():
    """Format and SHA-256 digest of the decoded samples of every WAV file."""
    rows = []
    for role in hc.ROLES:
        for f in sorted(x for x in os.listdir(os.path.join(hc.RAW, role)) if x.endswith(".wav")):
            s, fmt = hc.pcm(role, f[:-4])
            rows.append(
                dict(
                    role=role,
                    file=f[:-4],
                    channels=fmt[0],
                    bytes_per_sample=fmt[1],
                    rate_hz=fmt[2],
                    samples=fmt[3],
                    sha256_pcm=hashlib.sha256(s.tobytes()).hexdigest(),
                )
            )
    return pd.DataFrame(rows)


def sources(mix, i):
    """Samples of the cardiac source, the pulmonary source, and the mixture of case i."""
    r = mix.iloc[i]
    return [
        hc.pcm(a, r[b])[0].astype(np.int64)
        for a, b in (
            ("Mix1", "Heart Sound ID"),
            ("Mix2", "Lung Sound ID"),
            ("Mix3", "Mixed Sound ID"),
        )
    ]


def computed_mixture(h, l):
    """Eq. (3) in single precision: scaled sum of the sources, truncated to 16-bit integers."""
    s = np.float32(h / 32768) + np.float32(l / 32768)
    return np.trunc(s / np.max(np.abs(s)) * np.float32(32767)).astype(np.int64)


def provenance(mix):
    """Tests Eq. (3) for every mixture and describes its level and its fit to the two sources.

    A mixture is labeled as computed when it equals the scaled sum of its sources in every sample.
    """
    rows = []
    for i in range(len(mix)):
        h, l, m = sources(mix, i)
        e = np.abs(computed_mixture(h, l) - m)
        s = h + l
        e2 = np.abs(np.trunc(s * 32767.0 / np.abs(s).max()) - m)
        x = m.astype(float)
        Z = np.stack([np.ones(len(x)), h, l], 1)
        b = np.linalg.lstsq(Z, x, rcond=None)[0]
        r = x - Z @ b
        rows.append(
            dict(
                id=mix["Mixed Sound ID"][i],
                n_dev_single=int((e > 0).sum()),
                max_dev_single=int(e.max()),
                n_dev_double=int((e2 > 0).sum()),
                max_dev_double=int(e2.max()),
                peak=int(np.abs(m).max()),
                gain=32767.0 / np.abs(s).max(),
                rms_dbfs=20 * np.log10(x.std() / 32768),
                peak_dbfs=20 * np.log10(np.abs(m).max() / 32768),
                coef_cardiac=b[1],
                coef_pulmonary=b[2],
                r2=1 - (r**2).sum() / ((x - x.mean()) ** 2).sum(),
            )
        )
    p = pd.DataFrame(rows)
    p["computed"] = p.n_dev_single == 0
    return p


def conversions(mix, idx):
    """Samples that differ from the scaled sum under four ways of converting it to integers."""
    f32 = lambda h, l: (lambda s: s / np.max(np.abs(s)) * np.float32(32767))(
        np.float32(h / 32768) + np.float32(l / 32768)
    )
    f64 = lambda h, l: (h + l) * 32767.0 / np.abs(h + l).max()
    rules = {
        "truncation, single precision": lambda h, l: np.trunc(f32(h, l)),
        "truncation, double precision": lambda h, l: np.trunc(f64(h, l)),
        "rounding to nearest, double precision": lambda h, l: np.round(f64(h, l)),
        "rounding down, double precision": lambda h, l: np.floor(f64(h, l)),
    }
    S = [sources(mix, i) for i in idx]
    rows = []
    for k, g in rules.items():
        e = [np.abs(g(h, l) - m) for h, l, m in S]
        rows.append(
            dict(
                rule=k,
                samples=sum(map(len, e)),
                differing=int(sum((x > 0).sum() for x in e)),
                files=int(sum((x > 0).any() for x in e)),
                largest=int(max(x.max() for x in e)),
            )
        )
    return pd.DataFrame(rows)


def main():
    """Writes file_digests, mixture_provenance, conversion_rules, case_table, and locked_folds."""
    os.makedirs(hc.OUT, exist_ok=True)
    A = files()
    A.to_csv(os.path.join(hc.OUT, "file_digests.csv"), index=False)
    d = he.load(features=False)
    mix = d.mix
    assert len(A) == 535 and set(
        map(tuple, A[["channels", "bytes_per_sample", "rate_hz", "samples"]].values)
    ) == {(1, 2, 4000, 60000)}
    rs = hc.components([{("h", h), ("l", l), ("m", m)} for h, l, m in zip(d.H, d.L, d.M)])[1]
    print(
        "distinct waveforms",
        A.sha256_pcm.nunique(),
        A.groupby("role").sha256_pcm.nunique().to_dict(),
    )
    print(
        "components: role-independent",
        len(d.sizes),
        max(d.sizes),
        "role-specific",
        len(rs),
        max(rs),
    )
    p = provenance(mix)
    p.to_csv(os.path.join(hc.OUT, "mixture_provenance.csv"), index=False)
    print(
        "computed mixtures",
        int(p.computed.sum()),
        "recorded: fewest differing samples",
        int(p.n_dev_single[~p.computed].min()),
    )
    q = conversions(mix, np.where(p.computed)[0])
    q.to_csv(os.path.join(hc.OUT, "conversion_rules.csv"), index=False)
    print(q.to_string(index=False))
    # partitions, saved once so that every model uses identical folds
    L = dict(
        ids=list(d.ids),
        yh=[int(v) for v in d.yh],
        yl=[int(v) for v in d.yl],
        comp=[str(v) for v in d.comp],
        folds={},
    )
    sets = [{h, l, m} for h, l, m in zip(d.H, d.L, d.M)]
    union = lambda ix: set().union(*[sets[i] for i in ix])
    c = pd.DataFrame(
        dict(
            id=d.ids,
            heart_source=mix["Heart Sound ID"],
            lung_source=mix["Lung Sound ID"],
            heart_type=mix["Heart Sound Type"],
            lung_type=mix["Lung Sound Type"],
            site=mix["Location"],
            sex_label=mix["Gender"],
            cardiac_abnormal=d.yh,
            pulmonary_abnormal=d.yl,
            state=[
                {"11": "both", "10": "ponly", "01": "conly", "00": "none"}[f"{a}{b}"]
                for a, b in zip(d.yh, d.yl)
            ],
            component=d.comp,
            t1_group=d.trip,
        )
    )
    for t in ("T1", "T2", "T3"):
        fl = list(he.target(d, t))
        L["folds"][t] = [
            dict(train=[int(i) for i in tr], test=[int(i) for i in te], inner=[int(i) for i in ia])
            for tr, te, ia in fl
        ]
        shared = [len(union(tr) & union(te)) for tr, te, _ in fl]
        print(t, "waveforms shared by development and test, per fold:", shared)
        if t == "T2":
            assert max(shared) == 0
        if t != "T1":
            assert all(not union(tr[ia == 0]) & union(tr[ia == 1]) for tr, _, ia in fl)
        c[f"{t.lower()}_fold"] = -1
        for f, (_, te, _) in enumerate(fl):
            c.loc[te, f"{t.lower()}_fold"] = f
    c["computed"] = p.computed
    c["heart_sha256"], c["lung_sha256"], c["mixture_sha256"] = d.H, d.L, d.M
    c.to_csv(os.path.join(hc.OUT, "case_table.csv"), index=False)
    json.dump(L, open(os.path.join(hc.OUT, "locked_folds.json"), "w"))


if __name__ == "__main__":
    main()
