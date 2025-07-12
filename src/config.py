"""Project-wide constants and paths."""

import os

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(PROJECT_ROOT, "models")
DATA_DIR = os.path.join(PROJECT_ROOT, "data")

MODEL_PATH = os.path.join(MODEL_DIR, "xgb_genre_classifier.joblib")
SCALER_PATH = os.path.join(MODEL_DIR, "scaler.joblib")
LABEL_ENCODER_PATH = os.path.join(MODEL_DIR, "label_encoder.joblib")

SAMPLE_RATE = 22050
DURATION = 3  # seconds, matches the GTZAN 3-sec clips used for training

GENRES = [
    "blues", "classical", "country", "disco", "hiphop",
    "jazz", "metal", "pop", "reggae", "rock",
]

# Feature column names matching the GTZAN CSVs (minus filename, length, label)
FEATURE_COLUMNS = [
    "chroma_stft_mean", "chroma_stft_var",
    "rms_mean", "rms_var",
    "spectral_centroid_mean", "spectral_centroid_var",
    "spectral_bandwidth_mean", "spectral_bandwidth_var",
    "rolloff_mean", "rolloff_var",
    "zero_crossing_rate_mean", "zero_crossing_rate_var",
    "harmony_mean", "harmony_var",
    "perceptr_mean", "perceptr_var",
    "tempo",
]
for _i in range(1, 21):
    FEATURE_COLUMNS += [f"mfcc{_i}_mean", f"mfcc{_i}_var"]
