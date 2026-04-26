"""
Train a forehand/backhand/volley classifier from extracted stroke features.

Example:
    python train_stroke_classifier.py \
        --features data/stroke_features.csv \
        --model models/stroke_classifier.joblib
"""

from __future__ import annotations

import argparse
import json

from stroke_classifier import train_classifier_from_features


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", default="data/stroke_features.csv")
    parser.add_argument("--model", default="models/stroke_classifier.joblib")
    parser.add_argument("--window-size", type=int, default=12)
    args = parser.parse_args()

    metadata = train_classifier_from_features(
        feature_csv=args.features,
        model_path=args.model,
        window_size=args.window_size,
    )
    print(json.dumps({
        "model_path": metadata["model_path"],
        "report_path": metadata["report_path"],
        "classes": metadata["classes"],
        "class_counts": metadata["class_counts"],
        "classification_report": metadata["classification_report"],
        "confusion_matrix": metadata["confusion_matrix"],
        "confusion_matrix_labels": metadata["confusion_matrix_labels"],
    }, indent=2))


if __name__ == "__main__":
    main()
