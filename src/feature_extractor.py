"""Extract audio features using librosa to match the GTZAN dataset columns."""

import os
import warnings

import numpy as np
import librosa
import pandas as pd

from src.config import FEATURE_COLUMNS, SAMPLE_RATE, DURATION


def _extract_from_signal(y, sr):
    """Extract the 57-feature vector from a single audio signal array."""
    f = {}

    chroma = librosa.feature.chroma_stft(y=y, sr=sr)
    f["chroma_stft_mean"] = np.mean(chroma)
    f["chroma_stft_var"] = np.var(chroma)

    rms = librosa.feature.rms(y=y)
    f["rms_mean"] = np.mean(rms)
    f["rms_var"] = np.var(rms)

    cent = librosa.feature.spectral_centroid(y=y, sr=sr)
    f["spectral_centroid_mean"] = np.mean(cent)
    f["spectral_centroid_var"] = np.var(cent)

    bw = librosa.feature.spectral_bandwidth(y=y, sr=sr)
    f["spectral_bandwidth_mean"] = np.mean(bw)
    f["spectral_bandwidth_var"] = np.var(bw)

    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)
    f["rolloff_mean"] = np.mean(rolloff)
    f["rolloff_var"] = np.var(rolloff)

    zcr = librosa.feature.zero_crossing_rate(y)
    f["zero_crossing_rate_mean"] = np.mean(zcr)
    f["zero_crossing_rate_var"] = np.var(zcr)

    harmony, perceptr = librosa.effects.hpss(y)
    f["harmony_mean"] = np.mean(harmony)
    f["harmony_var"] = np.var(harmony)
    f["perceptr_mean"] = np.mean(perceptr)
    f["perceptr_var"] = np.var(perceptr)

    tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
    if isinstance(tempo, np.ndarray):
        tempo = tempo[0]
    f["tempo"] = float(tempo)

    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
    for i in range(20):
        f[f"mfcc{i + 1}_mean"] = np.mean(mfccs[i])
        f[f"mfcc{i + 1}_var"] = np.var(mfccs[i])

    return f


def extract_features(file_path, duration=DURATION):
    """Load an audio file, split into segments, and return a feature DataFrame.

    Long files are split into non-overlapping `duration`-second segments so the
    features match the training data distribution. Returns one row per segment.
    """
    if not os.path.isfile(file_path):
        raise FileNotFoundError(f"Audio file not found: {file_path}")

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            y_full, sr = librosa.load(file_path, sr=SAMPLE_RATE, duration=None)
    except Exception as exc:
        msg = str(exc).strip()
        raise RuntimeError(
            f"Could not decode '{file_path}'. "
            f"{'(' + msg + ') ' if msg else ''}"
            "Is it a valid audio file?"
        ) from exc

    seg_len = sr * duration
    rows = []

    for start in range(0, len(y_full), seg_len):
        seg = y_full[start : start + seg_len]
        if len(seg) < seg_len * 0.5:
            continue  # skip very short tail segments
        if len(seg) < seg_len:
            seg = np.pad(seg, (0, seg_len - len(seg)))
        rows.append(_extract_from_signal(seg, sr))

    # fallback: if the file is shorter than one full segment
    if not rows:
        rows.append(_extract_from_signal(y_full, sr))

    return pd.DataFrame(rows, columns=FEATURE_COLUMNS)
