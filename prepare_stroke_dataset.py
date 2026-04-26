"""
Build a forehand/backhand/volley video index from a THETIS-style dataset.

Example:
    python prepare_stroke_dataset.py \
        --rgb-root /path/to/THETIS/VIDEO_RGB \
        --output data/stroke_videos.csv
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from stroke_classifier import STROKE_CLASSES, infer_label_from_path, normalize_stroke_label


VIDEO_EXTENSIONS = {".avi", ".mp4", ".mov", ".mkv"}


def build_index(rgb_root: str | Path) -> list[dict]:
    root = Path(rgb_root)
    if not root.exists():
        raise FileNotFoundError(root)

    rows = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in VIDEO_EXTENSIONS:
            continue
        source_label = path.parent.name
        label = normalize_stroke_label(source_label) or infer_label_from_path(path)
        if label not in STROKE_CLASSES:
            continue
        rows.append({
            "video_path": str(path),
            "label": label,
            "source_label": source_label,
        })
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rgb-root", required=True, help="Path to THETIS VIDEO_RGB or any class-folder video root.")
    parser.add_argument("--output", default="data/stroke_videos.csv")
    args = parser.parse_args()

    rows = build_index(args.rgb_root)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["video_path", "label", "source_label"])
        writer.writeheader()
        writer.writerows(rows)

    counts = {}
    for row in rows:
        counts[row["label"]] = counts.get(row["label"], 0) + 1
    print(f"Wrote {len(rows)} videos to {output}")
    for label in STROKE_CLASSES:
        print(f"  {label}: {counts.get(label, 0)}")


if __name__ == "__main__":
    main()
