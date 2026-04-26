"""
Extract pose/ball features for forehand/backhand/volley clip classification.

Input CSV columns:
    video_path,label,source_label

Example:
    python extract_stroke_features.py \
        --index data/stroke_videos.csv \
        --output data/stroke_features.csv \
        --max-videos 60
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from stroke_classifier import StrokeFeatureExtractor, StrokeVideoFeatureExtractor, write_feature_csv
from tennis_analyzer import PoseEstimator, RFDETRDetector


def read_index(path: str | Path) -> list[dict]:
    with Path(path).open(newline="") as f:
        return list(csv.DictReader(f))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", default="data/stroke_videos.csv")
    parser.add_argument("--output", default="data/stroke_features.csv")
    parser.add_argument("--max-videos", type=int, default=None)
    parser.add_argument("--window-size", type=int, default=12)
    parser.add_argument("--max-frames", type=int, default=24)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--rfdetr-res", type=int, default=960)
    parser.add_argument("--person-thr", type=float, default=0.35)
    parser.add_argument("--ball-thr", type=float, default=0.30)
    parser.add_argument("--vitpose", default="usyd-community/vitpose-base-simple")
    args = parser.parse_args()

    rows = read_index(args.index)
    if args.max_videos:
        rows = rows[: args.max_videos]

    detector = RFDETRDetector(
        device=args.device,
        person_thr=args.person_thr,
        ball_thr=args.ball_thr,
        resolution=args.rfdetr_res,
    )
    pose = PoseEstimator(args.vitpose, args.device)
    extractor = StrokeVideoFeatureExtractor(
        detector=detector,
        pose_estimator=pose,
        window_size=args.window_size,
        max_frames=args.max_frames,
    )
    feature_names = StrokeFeatureExtractor(window_size=args.window_size).feature_names

    feature_rows = []
    for idx, row in enumerate(rows, start=1):
        video_path = row["video_path"]
        label = row["label"]
        try:
            features, meta = extractor.extract_video(video_path)
        except Exception as exc:
            print(f"[{idx}/{len(rows)}] SKIP {video_path}: {exc}")
            continue

        output_row = {
            "video_path": video_path,
            "label": label,
            "source_label": row.get("source_label", ""),
            "feature_quality": meta.get("feature_quality", 0.0),
            "usable_frames": meta.get("usable_frames", 0),
            "person_detection_rate": meta.get("person_detection_rate", 0.0),
            "pose_detection_rate": meta.get("pose_detection_rate", 0.0),
        }
        for name, value in zip(feature_names, features):
            output_row[name] = float(value)
        feature_rows.append(output_row)
        print(
            f"[{idx}/{len(rows)}] {label:<8} "
            f"quality={output_row['feature_quality']:.2f} "
            f"frames={output_row['usable_frames']} "
            f"{video_path}"
        )

    write_feature_csv(feature_rows, args.output, feature_names)
    print(f"Wrote {len(feature_rows)} feature rows to {args.output}")


if __name__ == "__main__":
    main()
