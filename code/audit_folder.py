"""Audit of any folder of WAV files for dependent recordings.

Usage: python code/audit_folder.py FOLDER [--out components.csv] [--threshold 0.9] [--overlap 1.0]

Files are linked when they hold the same samples, when they share an excerpt sample by sample, or
when their largest absolute normalized cross-correlation (Eq. 2) exceeds the threshold. The output
lists every file with its digest and its component. Files of one component should stay on the same
side of every split. The files must be mono 16-bit recordings with one sampling rate; the running
time grows with the square of their number.
"""

import argparse
import glob
import hashlib
import os
import sys
import wave

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from hls_core import components
from hls_ncc import NCCVar, shared_excerpts


def read(path):
    """Decoded samples and sampling rate of one WAV file."""
    with wave.open(path, "rb") as w:
        if (w.getnchannels(), w.getsampwidth()) != (1, 2):
            sys.exit(f"{path}: a mono 16-bit file is needed")
        return np.frombuffer(w.readframes(w.getnframes()), dtype="<i2"), w.getframerate()


def audit(X, rate, threshold=0.9, overlap=1.0):
    """Components of the signals X (decoded 16-bit samples).

    Returns digests, component labels, component sizes, pairs with a shared excerpt, and pairs
    above the threshold. overlap is the smallest overlap in seconds for the correlation screen.
    """
    digests = [hashlib.sha256(x.tobytes()).hexdigest() for x in X]
    excerpts = [(i, j) for i, j, _, _ in shared_excerpts(X, rate // 20)]
    screen = NCCVar([x - x.mean() for x in (y.astype(float) for y in X)], int(overlap * rate))
    n = len(X)
    rows = Parallel(-1, prefer="threads")(
        delayed(screen.row)(i, np.arange(i + 1, n)) for i in range(n - 1)
    )
    copies = [
        (i, i + 1 + int(k)) for i, (r, _) in enumerate(rows) for k in np.where(r > threshold)[0]
    ]
    keys = [{("digest", d)} for d in digests]
    for i, j in excerpts + copies:
        keys[i].add((i, j))
        keys[j].add((i, j))
    labels, sizes = components(keys)
    return digests, labels, sizes, excerpts, copies


def main():
    """Reads the folder, runs the audit, and writes one row per file."""
    p = argparse.ArgumentParser(description="Audit of a folder of WAV files.")
    p.add_argument("folder", help="folder with WAV files; subfolders are included")
    p.add_argument("--out", default="components.csv", help="output table")
    p.add_argument("--threshold", type=float, default=0.9, help="correlation that links two files")
    p.add_argument("--overlap", type=float, default=1.0, help="smallest overlap in seconds")
    a = p.parse_args()
    paths = sorted(glob.glob(os.path.join(a.folder, "**", "*.wav"), recursive=True))
    if len(paths) < 2:
        sys.exit("fewer than two WAV files found")
    X, rates = zip(*(read(f) for f in paths))
    if len(set(rates)) > 1:
        sys.exit("the files have different sampling rates")
    shortest = min(len(x) for x in X) / rates[0]
    if shortest < a.overlap:
        sys.exit(f"the shortest file lasts {shortest:.2f} s; choose a smaller --overlap")
    if any(x.min() == x.max() for x in X):
        sys.exit("a file with constant samples cannot be screened")
    digests, labels, sizes, excerpts, copies = audit(X, rates[0], a.threshold, a.overlap)
    names = [os.path.relpath(f, a.folder) for f in paths]
    pd.DataFrame(dict(file=names, sha256_pcm=digests, component=labels)).to_csv(a.out, index=False)
    print(f"{len(X)} files, {len(set(digests))} distinct waveforms")
    print(f"{len(excerpts)} pairs share an excerpt, {len(copies)} pairs are above {a.threshold:g}")
    print(f"{len(sizes)} components, the largest with {sizes[0]} files; table written to {a.out}")


if __name__ == "__main__":
    main()
