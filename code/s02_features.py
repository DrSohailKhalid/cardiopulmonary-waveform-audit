"""Features of HLS-CMDS. All of them are deterministic; nothing is fitted here.

hand          145 x 3 x 101         window features of the mixtures
norm          145 x 3 x 101         the same after scaling every recording to one RMS level
heart, lung   145 x 3 x 101         window features of the isolated source files
logmel        145 x 3 x 64 x 126    log-Mel spectrograms of the mixtures
acq           145 x 6               amplitude descriptors of the mixtures
"""

import os

import librosa
import numpy as np

import hls_core as hc
from hls_core import FMAX, FMIN, HOP, N_FFT, N_MELS, N_WIN, SR, WIN


def windows(x):
    """The three consecutive 5-s windows of a recording."""
    return [x[i * WIN : (i + 1) * WIN] for i in range(N_WIN)]


def logmel(w):
    """Natural logarithm of the Mel power spectrogram of one window, floored at 1e-10."""
    S = librosa.feature.melspectrogram(
        y=w, sr=SR, n_fft=N_FFT, hop_length=HOP, n_mels=N_MELS, fmin=FMIN, fmax=FMAX, power=2.0
    )
    return np.log(np.maximum(S, 1e-10))


def handcrafted(w):
    """The 101 features of one window (listed in the first table of the supplement)."""
    f = []
    M = librosa.feature.mfcc(
        y=w, sr=SR, n_mfcc=13, n_fft=N_FFT, hop_length=HOP, n_mels=N_MELS, fmin=FMIN, fmax=FMAX
    )
    for B in (M, librosa.feature.delta(M), librosa.feature.delta(M, order=2)):
        f += list(B.mean(1)) + list(B.std(1))  # 78
    S = np.abs(librosa.stft(w, n_fft=N_FFT, hop_length=HOP))
    for v in (
        librosa.feature.spectral_centroid(S=S, sr=SR),
        librosa.feature.spectral_bandwidth(S=S, sr=SR),
        librosa.feature.spectral_rolloff(S=S, sr=SR),
        librosa.feature.spectral_flatness(S=S),
    ):
        f += [float(v.mean()), float(v.std())]  # 8
    z = librosa.feature.zero_crossing_rate(w, frame_length=N_FFT, hop_length=HOP)
    f += [float(z.mean()), float(z.std())]  # 2
    r = librosa.feature.rms(S=S, frame_length=N_FFT)
    f += [
        float(r.mean()),
        float(r.std()),
        float(np.percentile(r, 10)),
        float(np.percentile(r, 90)),
    ]  # 4
    fr = librosa.fft_frequencies(sr=SR, n_fft=N_FFT)
    P = (S**2).sum(1)
    tot = P.sum() + 1e-12
    for lo, hi in [(20, 60), (60, 120), (120, 250), (250, 500), (500, 1000), (1000, 2000)]:
        f.append(float(P[(fr >= lo) & (fr < hi)].sum() / tot))  # 6
    e = r[0] - r[0].mean()
    ac = np.correlate(e, e, "full")[len(e) - 1 :]
    ac = ac / (ac[0] + 1e-12)
    f += [float(ac[5:60].max()), float(np.argmax(ac[5:60]) + 5), float(ac[5:60].mean())]  # 3
    return np.array(f, dtype=np.float64)  # 101


def acquisition(x):
    """Six amplitude descriptors of a recording.

    RMS level and peak level (dB), share of 0.1-s frames with an RMS below 0.001, share of samples
    above 0.999 of full scale, standard deviation, and mean absolute difference between samples.
    """
    fr = x[: len(x) // 400 * 400].reshape(-1, 400)
    e = np.sqrt((fr**2).mean(1))
    return np.array(
        [
            20 * np.log10(np.sqrt(np.mean(x**2)) + 1e-12),
            20 * np.log10(np.max(np.abs(x)) + 1e-12),
            float((e < 1e-3).mean()),
            float((np.abs(x) > 0.999).mean()),
            float(x.std()),
            float(np.mean(np.abs(np.diff(x)))),
        ]
    )


def sound(role, name, level=False):
    """Window features of one recording, optionally after scaling it to an RMS level of 0.05."""
    x = hc.signal(role, name)
    if level:
        x = x / np.sqrt(np.mean(x**2)) * 0.05
    return np.stack([handcrafted(v) for v in windows(x)])


def main():
    """Computes all features in the canonical order of the cases and writes features.npz."""
    mix = hc.load_meta()
    ids = list(mix["Mixed Sound ID"])
    hand = np.stack([sound("Mix3", m) for m in ids])
    norm = np.stack([sound("Mix3", m, True) for m in ids])
    heart = np.stack([sound("Mix1", h) for h in mix["Heart Sound ID"]])
    lung = np.stack([sound("Mix2", l) for l in mix["Lung Sound ID"]])
    lm = np.stack(
        [np.stack([logmel(v) for v in windows(hc.signal("Mix3", m))]) for m in ids]
    ).astype(np.float32)
    acq = np.stack([acquisition(hc.signal("Mix3", m)) for m in ids])
    for v in (hand, norm, heart, lung):
        assert np.isfinite(v).all() and v.shape == (145, 3, 101)
    assert lm.shape == (145, 3, 64, 126) and acq.shape == (145, 6)
    os.makedirs(hc.OUT, exist_ok=True)
    np.savez_compressed(
        os.path.join(hc.OUT, "features.npz"),
        ids=np.array(ids, dtype="U8"),
        hand=hand,
        norm=norm,
        heart=heart,
        lung=lung,
        logmel=lm,
        acq=acq,
    )
    print("features", hand.shape, "log-Mel", lm.shape, "amplitude", acq.shape)


if __name__ == "__main__":
    main()
