"""Load the trained model pipeline and run predictions."""

import os
from collections import Counter

import joblib
import numpy as np

from src.config import MODEL_PATH, SCALER_PATH, LABEL_ENCODER_PATH


def load_pipeline():
    """Load the saved model, scaler, and label encoder from disk."""
    for path, name in [
        (MODEL_PATH, "model"),
        (SCALER_PATH, "scaler"),
        (LABEL_ENCODER_PATH, "label encoder"),
    ]:
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Could not find the saved {name} at {path}. "
                "Run `python -m src.train` first."
            )

    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    label_encoder = joblib.load(LABEL_ENCODER_PATH)
    return model, scaler, label_encoder


def predict(features_df):
    """Predict genre from a feature DataFrame (one or more rows).

    For multi-row inputs (multiple segments), uses majority voting across
    segments and averages the class probabilities.
    """
    model, scaler, label_encoder = load_pipeline()

    X_scaled = scaler.transform(features_df)
    proba_all = model.predict_proba(X_scaled)
    all_classes = label_encoder.classes_.tolist()

    if len(proba_all) == 1:
        proba = proba_all[0]
        pred_idx = int(np.argmax(proba))
    else:
        # majority vote across segments
        preds = np.argmax(proba_all, axis=1)
        vote_counts = Counter(preds.tolist())
        pred_idx = vote_counts.most_common(1)[0][0]
        proba = proba_all.mean(axis=0)

    label = label_encoder.inverse_transform([pred_idx])[0]
    confidence = float(proba[pred_idx]) * 100

    return {
        "label": label,
        "confidence": confidence,
        "all_classes": all_classes,
        "probabilities": proba,
    }
