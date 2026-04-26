"""
Stroke classification utilities for forehand/backhand/volley.

The classifier is intentionally feature-based: it consumes the same player pose,
box, and ball observations produced by tennis_analyzer.py and trains a compact
scikit-learn model. This keeps the training path understandable and lets the
runtime analyzer load a small local artifact instead of another deep network.
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import cv2
import numpy as np


STROKE_CLASSES = ("forehand", "backhand", "volley")
FEATURE_VERSION = "stroke_features_v1"

THETIS_LABEL_MAP = {
    "foreflat": "forehand",
    "forehand_flat": "forehand",
    "foreopen": "forehand",
    "forehand_openstands": "forehand",
    "forehand_open_stance": "forehand",
    "fslice": "forehand",
    "forehand_slice": "forehand",
    "backhand": "backhand",
    "backhand2h": "backhand",
    "backhand2hands": "backhand",
    "backhand_two_hands": "backhand",
    "bslice": "backhand",
    "backhand_slice": "backhand",
    "fvolley": "volley",
    "forehand_volley": "volley",
    "bvolley": "volley",
    "backhand_volley": "volley",
}


def normalize_stroke_label(raw_label: str | Path | None) -> Optional[str]:
    if raw_label is None:
        return None
    value = Path(str(raw_label)).stem.lower().strip()
    value = value.replace("-", "_").replace(" ", "_")
    if value in STROKE_CLASSES:
        return value
    return THETIS_LABEL_MAP.get(value)


def infer_label_from_path(path: str | Path) -> Optional[str]:
    file_path = Path(path)
    candidates = [file_path.parent.name, file_path.stem]
    for candidate in candidates:
        label = normalize_stroke_label(candidate)
        if label:
            return label
    return None


@dataclass
class StrokePrediction:
    label: str
    confidence: float
    probabilities: dict[str, float]
    feature_quality: float

    def as_dict(self) -> dict:
        return {
            "label": self.label,
            "confidence": round(float(self.confidence), 4),
            "probabilities": {
                key: round(float(value), 4)
                for key, value in sorted(self.probabilities.items())
            },
            "feature_quality": round(float(self.feature_quality), 4),
        }


class StrokeFeatureExtractor:
    def __init__(self, window_size: int = 12, keypoints: int = 17):
        self.window_size = int(window_size)
        self.keypoints = int(keypoints)
        self.feature_names = self._build_feature_names()

    def _build_feature_names(self) -> list[str]:
        names = []
        per_frame = []
        for idx in range(self.keypoints):
            per_frame.extend([
                f"kp{idx}_x",
                f"kp{idx}_y",
                f"kp{idx}_conf",
            ])
        per_frame.extend([
            "box_w_over_h",
            "box_area_over_h2",
            "racket_dx",
            "racket_dy",
            "racket_present",
            "ball_dx",
            "ball_dy",
            "ball_present",
        ])
        for step in range(self.window_size):
            names.extend([f"t{step}_{name}" for name in per_frame])
        names.extend([
            "visible_keypoint_rate",
            "wrist_span_mean",
            "wrist_span_delta",
            "left_wrist_speed_mean",
            "right_wrist_speed_mean",
            "ball_dx_delta",
            "ball_dy_delta",
            "ball_speed_mean",
            "racket_present_rate",
        ])
        return names

    @staticmethod
    def _player_from_result(result, role: str):
        for player in result.players:
            if player.role == role:
                return player
        return None

    def _sample_window(self, results: list) -> list:
        if not results:
            return []
        if len(results) == self.window_size:
            return results
        if len(results) == 1:
            return results * self.window_size
        indices = np.linspace(0, len(results) - 1, self.window_size)
        return [results[int(round(i))] for i in indices]

    def _frame_features(self, result, role: str) -> tuple[list[float], dict]:
        player = self._player_from_result(result, role)
        if player is None:
            return [0.0] * (self.keypoints * 3 + 8), {
                "visible": 0,
                "wrist_span": 0.0,
                "left_wrist": None,
                "right_wrist": None,
                "ball": None,
                "racket_present": 0.0,
            }

        box = player.box
        scale = max(float(box.h), 1.0)
        features: list[float] = []
        visible = 0
        left_wrist = None
        right_wrist = None

        if player.keypoints is None:
            kp = np.zeros((self.keypoints, 3), dtype=np.float32)
        else:
            kp = np.asarray(player.keypoints, dtype=np.float32)
            if kp.shape[0] < self.keypoints:
                pad = np.zeros((self.keypoints - kp.shape[0], 3), dtype=np.float32)
                kp = np.vstack([kp, pad])
            kp = kp[:self.keypoints]

        for idx in range(self.keypoints):
            conf = float(kp[idx, 2]) if kp.shape[1] >= 3 else 0.0
            if conf >= 0.2:
                visible += 1
            nx = float((kp[idx, 0] - box.cx) / scale) if conf > 0 else 0.0
            ny = float((kp[idx, 1] - box.cy) / scale) if conf > 0 else 0.0
            features.extend([nx, ny, conf])
            if idx == 9 and conf >= 0.2:
                left_wrist = (nx, ny)
            elif idx == 10 and conf >= 0.2:
                right_wrist = (nx, ny)

        racket_dx = 0.0
        racket_dy = 0.0
        racket_present = 0.0
        if getattr(player, "racket", None) is not None:
            racket_present = 1.0
            racket_dx = float((player.racket.cx - box.cx) / scale)
            racket_dy = float((player.racket.cy - box.cy) / scale)

        ball_dx = 0.0
        ball_dy = 0.0
        ball_present = 0.0
        ball_pos = None
        if result.ball is not None:
            ball_present = 1.0
            ball_dx = float((result.ball.cx - box.cx) / scale)
            ball_dy = float((result.ball.cy - box.cy) / scale)
            ball_pos = (ball_dx, ball_dy)

        features.extend([
            float(box.w / scale),
            float(box.area / (scale * scale)),
            racket_dx,
            racket_dy,
            racket_present,
            ball_dx,
            ball_dy,
            ball_present,
        ])

        wrist_span = 0.0
        if left_wrist is not None and right_wrist is not None:
            wrist_span = float(np.hypot(left_wrist[0] - right_wrist[0], left_wrist[1] - right_wrist[1]))

        return features, {
            "visible": visible,
            "wrist_span": wrist_span,
            "left_wrist": left_wrist,
            "right_wrist": right_wrist,
            "ball": ball_pos,
            "racket_present": racket_present,
        }

    @staticmethod
    def _mean_speed(points: list[Optional[tuple[float, float]]]) -> float:
        speeds = []
        prev = None
        for point in points:
            if point is not None and prev is not None:
                speeds.append(float(np.hypot(point[0] - prev[0], point[1] - prev[1])))
            if point is not None:
                prev = point
        return float(np.mean(speeds)) if speeds else 0.0

    @staticmethod
    def _delta(points: list[Optional[tuple[float, float]]], axis: int) -> float:
        known = [point for point in points if point is not None]
        if len(known) < 2:
            return 0.0
        return float(known[-1][axis] - known[0][axis])

    def extract(self, results: Iterable, role: str = "p1") -> tuple[np.ndarray, dict]:
        sampled = self._sample_window(list(results))
        if not sampled:
            return np.zeros(len(self.feature_names), dtype=np.float32), {
                "feature_quality": 0.0,
                "visible_keypoint_rate": 0.0,
            }

        flat: list[float] = []
        meta = []
        for result in sampled:
            frame_features, frame_meta = self._frame_features(result, role)
            flat.extend(frame_features)
            meta.append(frame_meta)

        total_keypoints = max(1, self.window_size * self.keypoints)
        visible_rate = sum(item["visible"] for item in meta) / total_keypoints
        wrist_spans = [item["wrist_span"] for item in meta if item["wrist_span"] > 0]
        left_wrist_points = [item["left_wrist"] for item in meta]
        right_wrist_points = [item["right_wrist"] for item in meta]
        ball_points = [item["ball"] for item in meta]
        racket_rate = float(np.mean([item["racket_present"] for item in meta])) if meta else 0.0

        summary = [
            float(visible_rate),
            float(np.mean(wrist_spans)) if wrist_spans else 0.0,
            float((wrist_spans[-1] - wrist_spans[0]) if len(wrist_spans) >= 2 else 0.0),
            self._mean_speed(left_wrist_points),
            self._mean_speed(right_wrist_points),
            self._delta(ball_points, 0),
            self._delta(ball_points, 1),
            self._mean_speed(ball_points),
            racket_rate,
        ]
        features = np.asarray(flat + summary, dtype=np.float32)
        return features, {
            "feature_quality": float(visible_rate),
            "visible_keypoint_rate": float(visible_rate),
            "racket_present_rate": racket_rate,
        }


class StrokeClassifier:
    def __init__(self, model_path: str | Path):
        self.model_path = Path(model_path)
        try:
            import joblib
        except ImportError as exc:
            raise RuntimeError("Install joblib/scikit-learn to use stroke classification.") from exc

        payload = joblib.load(self.model_path)
        if isinstance(payload, dict) and "model" in payload:
            self.model = payload["model"]
            self.metadata = payload.get("metadata", {})
        else:
            self.model = payload
            self.metadata = {}

        self.window_size = int(self.metadata.get("window_size", 12))
        self.extractor = StrokeFeatureExtractor(window_size=self.window_size)
        self.classes = list(getattr(self.model, "classes_", STROKE_CLASSES))

    def predict(self, results: Iterable, role: str = "p1") -> Optional[StrokePrediction]:
        features, meta = self.extractor.extract(results, role)
        if not np.any(features):
            return None

        x = features.reshape(1, -1)
        label = str(self.model.predict(x)[0])
        probabilities = {label: 1.0}
        confidence = 1.0
        if hasattr(self.model, "predict_proba"):
            proba = self.model.predict_proba(x)[0]
            probabilities = {
                str(cls): float(prob)
                for cls, prob in zip(self.model.classes_, proba)
            }
            confidence = float(probabilities.get(label, max(probabilities.values())))

        return StrokePrediction(
            label=label,
            confidence=confidence,
            probabilities=probabilities,
            feature_quality=float(meta.get("feature_quality", 0.0)),
        )


class StrokeVideoFeatureExtractor:
    """
    Extract one clip-level feature row from a labeled stroke video.

    This is intended for THETIS-style clips where each video contains one stroke.
    It samples frames across the clip, detects the largest player, estimates pose,
    and then uses StrokeFeatureExtractor to build the final fixed-size vector.
    """

    def __init__(
        self,
        detector,
        pose_estimator,
        window_size: int = 12,
        max_frames: int = 24,
    ):
        self.detector = detector
        self.pose_estimator = pose_estimator
        self.window_size = window_size
        self.max_frames = max_frames
        self.extractor = StrokeFeatureExtractor(window_size=window_size)

    def _sample_indices(self, total_frames: int) -> list[int]:
        total = max(1, int(total_frames))
        count = min(self.max_frames, total)
        return sorted({int(round(i)) for i in np.linspace(0, total - 1, count)})

    def extract_video(self, video_path: str | Path) -> tuple[np.ndarray, dict]:
        from tennis_analyzer import Box, FrameResult, Player

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise FileNotFoundError(video_path)

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1
        frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 1
        indices = self._sample_indices(total_frames)
        results = []
        detections = 0
        poses = 0

        for frame_idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue

            persons, balls, rackets = self.detector(frame)
            if not persons:
                continue

            box = max(persons, key=lambda item: item.area)
            detections += 1
            racket = None
            if rackets:
                racket = min(rackets, key=lambda item: np.hypot(item.cx - box.cx, item.cy - box.cy))

            keypoints = None
            if self.pose_estimator is not None:
                pose_results = self.pose_estimator(frame, [("p1", box, racket)])
                keypoints = pose_results[0] if pose_results else None
                if keypoints is not None:
                    poses += 1

            ball = None
            if balls:
                small_balls = [
                    candidate for candidate in balls
                    if np.hypot(candidate.w, candidate.h) <= frame_w * 0.08
                ]
                candidates = small_balls or balls
                ball = max(candidates, key=lambda item: item.score)

            results.append(FrameResult(
                frame_idx,
                [Player("p1", box, racket, keypoints)],
                ball,
                0.0,
                {},
            ))

        cap.release()
        features, meta = self.extractor.extract(results, "p1")
        meta.update({
            "video_path": str(video_path),
            "sampled_frames": len(indices),
            "usable_frames": len(results),
            "person_detection_rate": detections / max(1, len(indices)),
            "pose_detection_rate": poses / max(1, len(results)),
            "frame_w": frame_w,
            "frame_h": frame_h,
        })
        return features, meta


def write_feature_csv(rows: list[dict], output_path: str | Path, feature_names: list[str]):
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["video_path", "label", "source_label"] + feature_names + [
        "feature_quality",
        "usable_frames",
        "person_detection_rate",
        "pose_detection_rate",
    ]
    with output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def read_feature_csv(path: str | Path) -> tuple[np.ndarray, np.ndarray, list[str]]:
    with Path(path).open(newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        feature_names = [name for name in (reader.fieldnames or []) if name.startswith("t") or name in {
            "visible_keypoint_rate",
            "wrist_span_mean",
            "wrist_span_delta",
            "left_wrist_speed_mean",
            "right_wrist_speed_mean",
            "ball_dx_delta",
            "ball_dy_delta",
            "ball_speed_mean",
            "racket_present_rate",
        }]

    x = np.asarray([[float(row[name] or 0.0) for name in feature_names] for row in rows], dtype=np.float32)
    y = np.asarray([row["label"] for row in rows])
    return x, y, feature_names


def train_classifier_from_features(
    feature_csv: str | Path,
    model_path: str | Path,
    window_size: int = 12,
    random_state: int = 42,
) -> dict:
    try:
        import joblib
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.metrics import classification_report, confusion_matrix
        from sklearn.model_selection import train_test_split
    except ImportError as exc:
        raise RuntimeError("Install scikit-learn and joblib before training the stroke classifier.") from exc

    x, y, feature_names = read_feature_csv(feature_csv)
    class_counts = Counter(y)
    if len(class_counts) < 2:
        raise ValueError("Need at least two stroke classes in the feature CSV to train.")
    if len(x) < 6:
        raise ValueError("Need at least 6 labeled clips to train a useful stroke classifier.")

    stratify = y if min(class_counts.values()) >= 2 else None
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.25,
        random_state=random_state,
        stratify=stratify,
    )
    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=random_state,
        n_jobs=-1,
    )
    model.fit(x_train, y_train)

    predictions = model.predict(x_test)
    labels = sorted(class_counts)
    report = classification_report(y_test, predictions, labels=labels, output_dict=True, zero_division=0)
    matrix = confusion_matrix(y_test, predictions, labels=labels).tolist()

    metadata = {
        "feature_version": FEATURE_VERSION,
        "window_size": window_size,
        "classes": labels,
        "feature_names": feature_names,
        "class_counts": dict(class_counts),
        "classification_report": report,
        "confusion_matrix": matrix,
        "confusion_matrix_labels": labels,
    }
    payload = {"model": model, "metadata": metadata}
    output = Path(model_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(payload, output)

    report_path = output.with_suffix(".report.json")
    report_path.write_text(json.dumps(metadata, indent=2))
    return metadata | {"model_path": str(output), "report_path": str(report_path)}
