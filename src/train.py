"""Train the XGBoost classifier on GTZAN feature CSVs."""

import os
import argparse
from typing import Optional

import joblib
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from xgboost import XGBClassifier

from src.config import (
    MODEL_DIR, MODEL_PATH, SCALER_PATH, LABEL_ENCODER_PATH,
    DATA_DIR, FEATURE_COLUMNS,
)


def train(csv_path: Optional[str] = None):
    """Train XGBoost on the GTZAN feature CSV and save the artifacts."""

    if csv_path is None:
        csv_path = os.path.join(DATA_DIR, "features_3_sec.csv")

    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            f"Dataset not found at {csv_path}.\n"
            f"Place features_3_sec.csv inside '{DATA_DIR}/' or run: "
            "python -m src.download_data"
        )

    print(f"Loading dataset from {csv_path}")
    data = pd.read_csv(csv_path)

    for col in ("filename", "length"):
        if col in data.columns:
            data = data.drop(columns=[col])

    y = data["label"]
    X = data.drop(columns=["label"])

    # warn if columns don't match the expected feature set
    missing = set(FEATURE_COLUMNS) - set(X.columns)
    extra = set(X.columns) - set(FEATURE_COLUMNS)
    if missing:
        print(f"Warning: missing columns vs FEATURE_COLUMNS: {missing}")
    if extra:
        print(f"Warning: extra columns (will be dropped): {extra}")
        X = X[[c for c in FEATURE_COLUMNS if c in X.columns]]

    # scale + encode
    scaler = MinMaxScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)

    le = LabelEncoder()
    y_encoded = le.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y_encoded, test_size=0.3, random_state=42,
    )

    print("Training XGBoost classifier...")
    model = XGBClassifier(
        n_estimators=1000,
        learning_rate=0.05,
        random_state=42,
        eval_metric="mlogloss",
    )
    model.fit(X_train, y_train)

    # evaluate
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"\nAccuracy: {acc:.4f}\n")
    print(classification_report(
        le.inverse_transform(y_test),
        le.inverse_transform(y_pred),
    ))
    print("Confusion matrix:")
    print(confusion_matrix(
        le.inverse_transform(y_test),
        le.inverse_transform(y_pred),
    ))

    # save artifacts
    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    joblib.dump(le, LABEL_ENCODER_PATH)

    print(f"\nModel saved to {MODEL_PATH}")
    print(f"Scaler saved to {SCALER_PATH}")
    print(f"Encoder saved to {LABEL_ENCODER_PATH}")
    print("Done.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the TrackType classifier.")
    parser.add_argument(
        "--csv", type=str, default=None,
        help="Path to a GTZAN feature CSV (default: data/features_3_sec.csv)",
    )
    args = parser.parse_args()
    train(csv_path=args.csv)
