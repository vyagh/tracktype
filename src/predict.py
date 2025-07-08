"""CLI tool for predicting the genre of an audio file."""

import argparse
import sys

import numpy as np

from src.feature_extractor import extract_features
from src.model import predict


def main():
    parser = argparse.ArgumentParser(description="Predict the genre of an audio file.")
    parser.add_argument("audio", help="Path to an audio file (wav, mp3, ogg, flac, etc.)")
    args = parser.parse_args()

    print(f"Extracting features from: {args.audio}")
    try:
        features_df = extract_features(args.audio)
    except Exception as exc:
        print(f"Error: {exc}")
        sys.exit(1)

    try:
        result = predict(features_df)
    except FileNotFoundError as exc:
        print(f"Error: {exc}")
        sys.exit(1)

    print(f"\n{'=' * 40}")
    print(f"  Predicted Genre : {result['label']}")
    print(f"  Confidence      : {result['confidence']:.1f}%")
    print(f"{'=' * 40}\n")

    proba = result["probabilities"]
    classes = result["all_classes"]
    sorted_idx = np.argsort(proba)[::-1]

    print("Top predictions:")
    for rank, idx in enumerate(sorted_idx[:3], start=1):
        print(f"  {rank}. {classes[idx]:12s} {proba[idx] * 100:5.1f}%")


if __name__ == "__main__":
    main()
