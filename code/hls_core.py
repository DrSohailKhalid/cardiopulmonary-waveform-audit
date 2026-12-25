"""Shared definitions: audio decoding, digests, metadata, and dependency components.

Every array is keyed on the Mixed Sound ID (canonical order: sorted Mixed Sound ID).
Folders are read from the environment:
HLS_RAW    WAV files in the subfolders HS, LS, Mix1, Mix2, and Mix3 (default data/raw)
HLS_META   HS.csv, LS.csv, and Mix.csv (default data/meta)
HLS_OUT    result files (default results)
"""

import hashlib
import os
import wave
from collections import OrderedDict, defaultdict

import numpy as np
import pandas as pd

RAW = os.environ.get("HLS_RAW", "data/raw")
META = os.environ.get("HLS_META", "data/meta")
OUT = os.environ.get("HLS_OUT", "results")
ROLES = ("HS", "LS", "Mix1", "Mix2", "Mix3")
SR = 4000  # sampling rate (Hz)
N_WIN, WIN = 3, 20000  # windows per recording and their length in samples (5 s)
N_FFT, HOP = 512, 160  # frame length and hop of the short-time analysis (samples)
N_MELS, FMIN, FMAX = 64, 20, 2000  # Mel bands and their frequency range (Hz)


def pcm(role, name):
    """Decoded 16-bit samples of one WAV file and (channels, bytes per sample, rate, frames)."""
    with wave.open(os.path.join(RAW, role, name + ".wav"), "rb") as w:
        fmt = (w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes())
        b = w.readframes(w.getnframes())
    return np.frombuffer(b, dtype="<i2"), fmt


def signal(role, name):
    """Float signal with the mean of the whole recording removed."""
    x = pcm(role, name)[0].astype(np.float32) / 32768.0
    return x - x.mean()


def digest(role, name):
    """SHA-256 digest of the decoded samples of one WAV file."""
    return hashlib.sha256(pcm(role, name)[0].tobytes()).hexdigest()


def load_meta():
    """Mix.csv as text without surrounding blanks, sorted by Mixed Sound ID."""
    mix = pd.read_csv(os.path.join(META, "Mix.csv"))
    mix.columns = [c.strip() for c in mix.columns]
    for c in mix.columns:
        mix[c] = mix[c].astype(str).str.strip()
    mix = mix.sort_values("Mixed Sound ID").reset_index(drop=True)
    assert mix["Mixed Sound ID"].is_unique and len(mix) == 145
    return mix


def components(keysets):
    """Connected components of cases that share any key (Eq. 1).

    Returns the label of every case (DC001, DC002, ... by decreasing size) and the component sizes.
    """
    n = len(keysets)
    parent = list(range(n))

    def find(a):
        """Root of the tree that holds a."""
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    by = defaultdict(list)
    for i, ks in enumerate(keysets):
        for k in ks:
            by[k].append(i)
    for v in by.values():
        for j in v[1:]:
            a, b = find(v[0]), find(j)
            if a != b:
                parent[b] = a
    c = OrderedDict()
    for i in range(n):
        c.setdefault(find(i), []).append(i)
    order = sorted(c.values(), key=len, reverse=True)
    g = np.empty(n, dtype=object)
    for k, mem in enumerate(order, 1):
        for i in mem:
            g[i] = f"DC{k:03d}"
    return g, [len(m) for m in order]
