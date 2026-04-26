"""
Tennis Analysis Pipeline  v7
=============================
Upgraded based on RF-DETR author's approach:

  ① RF-DETR Large   — 1920×1080 input (no downscale!), COCO out-of-box
  ② Exclusion zones — polygon masks kill false positives at source
  ③ Ball: post-processing logic to find the "real" ball each frame
          + fallback path tracing when occluded
          + interpolation + smoothing for clean trail
  ④ ViTPose per-player (separate crops, padded)
  ⑤ No tracker — court-side assignment every frame
"""

import argparse, json, subprocess, time, warnings
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np
import torch
from PIL import Image
warnings.filterwarnings("ignore")

try:
    from court_line_detector import CourtLineDetector
    _COURT_MODEL_AVAILABLE = True
except ImportError:
    _COURT_MODEL_AVAILABLE = False

try:
    from court_projector import CourtProjector
    _COURT_AVAILABLE = True
except ImportError:
    _COURT_AVAILABLE = False

# COCO keypoint skeleton
COCO_SKELETON = [
    (0,1),(0,2),(1,3),(2,4),
    (5,6),(5,7),(7,9),(6,8),(8,10),
    (5,11),(6,12),(11,12),
    (11,13),(13,15),(12,14),(14,16),
]
PLAYER_COLORS   = [(0, 200, 255), (255, 130, 0)]
SKELETON_COLORS = [(180, 255, 80), (80, 200, 255)]
BALL_COLOR      = (0, 255, 80)
TRAIL_COLOR     = (0, 220, 255)


COURT_KEYPOINT_WORLD = np.array([
    [-5.485, -11.885], [5.485, -11.885],
    [-5.485,  11.885], [5.485,  11.885],
    [-4.115, -11.885], [4.115, -11.885],
    [-4.115,  11.885], [4.115,  11.885],
    [-4.115,  -6.400], [4.115,  -6.400],
    [-4.115,   6.400], [4.115,   6.400],
    [-5.485,   0.000], [5.485,   0.000],
], dtype=np.float32)


# ─── RF-DETR class IDs ───────────────────────────────────────────────────────
# RF-DETR PostProcess: labels = topk_indexes % num_classes  (0-based, 90 slots)
# Mapping: model_id = COCO_id - 1  (simple offset, model has 90 contiguous slots)
# Verified from rfdetr.assets.coco_classes.COCO_CLASSES
COCO_PERSON_ID = 1    # COCO id 1  = person
COCO_BALL_ID   = 37   # COCO id 37 = sports ball
COCO_RACKET_ID = 43   # COCO id 43 = tennis racket (used for player verification)


# ─── Data classes ─────────────────────────────────────────────────────────────

@dataclass
class Box:
    x1:float; y1:float; x2:float; y2:float; score:float = 1.0
    @property
    def cx(self):    return (self.x1 + self.x2) / 2
    @property
    def cy(self):    return (self.y1 + self.y2) / 2
    @property
    def w(self):     return self.x2 - self.x1
    @property
    def h(self):     return self.y2 - self.y1
    @property
    def area(self):  return self.w * self.h
    def xyxy_int(self): return int(self.x1), int(self.y1), int(self.x2), int(self.y2)
    def as_list(self):  return [self.x1, self.y1, self.x2, self.y2]

@dataclass
class Player:
    role: str
    box:  Box
    racket: Optional[Box] = None
    keypoints: Optional[np.ndarray] = None

@dataclass
class FrameResult:
    idx:     int
    players: list               = field(default_factory=list)
    ball:    Optional[Box]      = None
    ms:      float              = 0.0
    hud:     dict               = field(default_factory=dict)


@dataclass
class AnalysisArtifacts:
    input_path: str
    output_video: str
    web_video: Optional[str]
    output_dir: str
    overlay_image: Optional[str]
    shot_images: list[str]
    summary: dict
    presentation_data: Optional[str] = None
    stroke_report: Optional[str] = None
    shot_debug_report: Optional[str] = None
    shot_debug_summary: Optional[dict] = None


class PredictedCourtOverlay:
    def __init__(self, detector: "CourtLineDetector"):
        self.detector = detector
        self.keypoints = None

    def fit(self, frame: np.ndarray):
        self.keypoints = self.detector.predict(frame)

    def set_keypoints(self, keypoints):
        self.keypoints = np.asarray(keypoints, dtype=np.float32).reshape(-1, 2)

    def draw(self, frame: np.ndarray) -> np.ndarray:
        if self.keypoints is None:
            self.fit(frame)
        return self.detector.draw(frame, self.keypoints)


# ─── ① RF-DETR Detector ──────────────────────────────────────────────────────

class RFDETRDetector:
    """
    Uses RF-DETR Large at FULL 1920×1080 resolution.
    Key insight from author: 1920×1080 input (not 640) is what makes
    small-ball detection reliable.
    """

    def __init__(self, device="auto", person_thr=0.35, ball_thr=0.30,
                 resolution=960):
        self.device = "cuda" if (device == "auto" and torch.cuda.is_available()) \
                      else (device if device != "auto" else "cpu")
        self.person_thr = person_thr
        self.ball_thr   = ball_thr

        print(f"[RF-DETR] Loading RFDETRLarge at res={resolution} on {self.device}...")
        from rfdetr import RFDETRLarge
        self.model = RFDETRLarge(resolution=resolution, device=self.device)
        self._move_model_to_device()
        print(f"[RF-DETR] Ready.")
        self._dbg = 0

        # Build id2label from RF-DETR COCO classes (0-based model idx = COCO_id - 1)
        from rfdetr.assets.coco_classes import COCO_CLASSES
        self.id2label = {(k): v for k, v in COCO_CLASSES.items()}

    def _move_model_to_device(self):
        targets = [self.model]
        for attr in ("model", "model_ema", "ema_model"):
            nested = getattr(self.model, attr, None)
            if nested is not None:
                targets.append(nested)
        for target in targets:
            move = getattr(target, "to", None)
            if callable(move):
                try:
                    move(self.device)
                except Exception:
                    pass

    def __call__(self, bgr: np.ndarray) -> tuple[list[Box], list[Box]]:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)

        # Use low threshold to get all candidates — we filter by class after
        raw_thr = min(self.person_thr, self.ball_thr) * 0.7
        dets = self.model.predict(pil, threshold=raw_thr)

        persons, balls, rackets = [], [], []
        if dets is None or len(dets) == 0:
            if self._dbg < 1:
                print(f"[RF-DETR] frame#0: no detections at thr={raw_thr:.3f}")
                self._dbg += 1
            return persons, balls

        for i in range(len(dets)):
            x1, y1, x2, y2 = dets.xyxy[i]
            score    = float(dets.confidence[i])
            class_id = int(dets.class_id[i])   # 0-based model index
            b = Box(float(x1), float(y1), float(x2), float(y2), score)

            if class_id == COCO_PERSON_ID and score >= self.person_thr:
                persons.append(b)
            elif class_id == COCO_BALL_ID and score >= self.ball_thr:
                balls.append(b)
            elif class_id == COCO_RACKET_ID and score >= 0.3:
                rackets.append(b)

        if self._dbg < 1:
            # Show top detections across ALL classes for debugging
            top_ids = sorted(range(len(dets)),
                             key=lambda i: dets.confidence[i], reverse=True)[:8]
            print(f"[RF-DETR] frame#0: {len(dets)} total dets, "                  f"{len(persons)} persons, {len(balls)} balls")
            for i in top_ids:
                cid  = int(dets.class_id[i])
                name = self.id2label.get(cid, f"cls_{cid}")
                print(f"  {dets.confidence[i]:.3f}  {name:<22}  "                      f"cls_id={cid}  "                      f"[{dets.xyxy[i][0]:.0f},{dets.xyxy[i][1]:.0f},"                      f"{dets.xyxy[i][2]:.0f},{dets.xyxy[i][3]:.0f}]")
            self._dbg += 1

        return persons, balls, rackets


# ─── ② Exclusion Zones ────────────────────────────────────────────────────────

class ExclusionZones:
    """
    Polygon-based exclusion zones that kill false positives at source.
    Much more precise than a simple top-N% crop.

    For a standard broadcast tennis view, we exclude:
      - The stands/crowd band across the top
      - Left and right sideline areas (ball boys, chairs, umpire)
      - A small bottom strip (camera crew)

    Zones are defined as fractions of frame dimensions so they work
    at any resolution. You can visualize them with --show-zones.

    The "active court" polygon is what REMAINS after exclusion.
    Only persons whose CENTER falls inside the active court are kept.
    """

    def __init__(self, frame_h: int, frame_w: int,
                 top_frac:    float = 0.15,   # top 15% = stands (was 0.20, too aggressive)
                 bottom_frac: float = 0.02,   # bottom 2% = floor crew
                 left_frac:   float = 0.08,   # left 8% = chairs/ballboys
                 right_frac:  float = 0.08):  # right 8% = chairs/ballboys
        H, W = frame_h, frame_w

        # Active court polygon (trapezoid approximating the court region)
        self.court_poly = np.array([
            [W * left_frac,       H * top_frac],
            [W * (1-right_frac),  H * top_frac],
            [W * (1-right_frac),  H * (1-bottom_frac)],
            [W * left_frac,       H * (1-bottom_frac)],
        ], dtype=np.int32)

        # Pre-render mask for fast point-in-polygon
        self._mask = np.zeros((H, W), dtype=np.uint8)
        cv2.fillPoly(self._mask, [self.court_poly], 255)

    def point_in_court(self, cx: float, cy: float) -> bool:
        x, y = int(np.clip(cx, 0, self._mask.shape[1]-1)), \
               int(np.clip(cy, 0, self._mask.shape[0]-1))
        return bool(self._mask[y, x])

    def filter_persons(self, persons: list[Box]) -> list[Box]:
        """
        Use the BOTTOM-CENTER of the bounding box (feet position) not the
        center. A far-end player's box center can be in the excluded top band
        while their feet are clearly on court. Feet never lie.
        """
        return [p for p in persons if self.point_in_court(p.cx, p.y2)]

    def draw(self, frame: np.ndarray, alpha=0.15) -> np.ndarray:
        """Overlay the active court zone (for debugging)."""
        ov = frame.copy()
        cv2.fillPoly(ov, [self.court_poly], (0, 255, 0))
        return cv2.addWeighted(ov, alpha, frame, 1-alpha, 0)


# ─── ③ Player Filter ─────────────────────────────────────────────────────────

class PlayerFilter:
    """
    From exclusion-zone survivors, pick exactly 2 actual players.

    Key insight: DO NOT use a height filter.
    The far-end player is small in pixels (~60-80px on 1080p) but perfectly
    valid. A height threshold of 10% frame_w = 192px kills them every time.

    Instead, rely entirely on:
      1. Exclusion zone already filtered out ball boys / spectators
      2. Take the 2 LARGEST by area from survivors — actual players are
         always the biggest remaining objects on court
    """

    def __init__(self, frame_w: int, min_height_frac: float = 0.0):
        # min_height_frac kept for API compat but intentionally defaulted to 0
        self.mid_x = frame_w / 2

    def __call__(self, persons: list[Box]) -> list[tuple[str, Box]]:
        if not persons:
            return []

        # Take 2 largest by area — no height gate, exclusion zone already
        # removed spectators/ball-boys so remaining persons ARE the players
        top2 = sorted(persons, key=lambda b: b.area, reverse=True)[:2]
        top2.sort(key=lambda b: b.cx)

        if len(top2) == 1:
            role = "left" if top2[0].cx < self.mid_x else "right"
            return [(role, top2[0])]
        return [("left", top2[0]), ("right", top2[1])]


class PlayerIdentityAssigner:
    """
    Convert per-frame side labels into persistent player IDs.

    Initialization uses court side:
      - leftmost player -> p1
      - rightmost player -> p2

    After that, identity is preserved by matching current detections to the
    previous player positions, so players can cross sides without swapping IDs.
    """

    def __init__(self):
        self.prev_positions: dict[str, tuple[float, float]] = {}

    def _anchor(self, box: Box) -> tuple[float, float]:
        return (box.cx, box.y2)

    def _distance(self, box: Box, pid: str) -> float:
        px, py = self.prev_positions[pid]
        cx, cy = self._anchor(box)
        return float(np.hypot(cx - px, cy - py))

    def __call__(self, side_assignments: list[tuple[str, Box]]) -> list[tuple[str, Box]]:
        if not side_assignments:
            return []

        boxes = [box for _, box in side_assignments]
        labeled: list[tuple[str, Box]]

        if not self.prev_positions:
            if len(boxes) == 1:
                pid = "p1" if side_assignments[0][0] == "left" else "p2"
                labeled = [(pid, boxes[0])]
            else:
                labeled = [("p1", boxes[0]), ("p2", boxes[1])]
        elif len(boxes) == 1:
            if len(self.prev_positions) == 1:
                pid = next(iter(self.prev_positions))
            else:
                pid = min(self.prev_positions, key=lambda player_id: self._distance(boxes[0], player_id))
            labeled = [(pid, boxes[0])]
        else:
            known_ids = [pid for pid in ("p1", "p2") if pid in self.prev_positions]
            if len(known_ids) < 2:
                if len(known_ids) == 1:
                    known_pid = known_ids[0]
                    first_pid = known_pid if self._distance(boxes[0], known_pid) <= self._distance(boxes[1], known_pid) else ("p2" if known_pid == "p1" else "p1")
                    if first_pid == known_pid:
                        labeled = [(known_pid, boxes[0]), ("p2" if known_pid == "p1" else "p1", boxes[1])]
                    else:
                        labeled = [("p1" if known_pid == "p2" else "p2", boxes[0]), (known_pid, boxes[1])]
                else:
                    labeled = [("p1", boxes[0]), ("p2", boxes[1])]
            else:
                keep_order_cost = self._distance(boxes[0], "p1") + self._distance(boxes[1], "p2")
                swap_order_cost = self._distance(boxes[0], "p2") + self._distance(boxes[1], "p1")
                if keep_order_cost <= swap_order_cost:
                    labeled = [("p1", boxes[0]), ("p2", boxes[1])]
                else:
                    labeled = [("p2", boxes[0]), ("p1", boxes[1])]

        for pid, box in labeled:
            self.prev_positions[pid] = self._anchor(box)

        labeled.sort(key=lambda item: item[0])
        return labeled


# ─── ④ Ball Tracker — post-processing + path tracing + trail ─────────────────

class BallTracker:
    """
    Implements the author's approach:
      - Post-processing logic to find the "real" ball each frame
      - Fallback path tracing when ball is occluded
      - Interpolation + smoothing for clean trail animation

    "Real ball" selection logic (in priority order):
      1. Size filter: diagonal must be small (< max_diag_frac * frame_w)
      2. Not inside a player box (eliminates head/knee detections)
      3. In active court zone (within exclusion zone bounds)
      4. If multiple candidates: pick one closest to predicted position
         from ball physics model (parabolic trajectory assumption)
      5. If no detection: interpolate from last N known positions
         (fallback path tracing)
    """

    def __init__(self, frame_w: int, frame_h: int,
                 max_diag_frac: float = 0.05,
                 trail_len: int = 25,
                 interp_max: int = 8):
        self.max_diag  = frame_w * max_diag_frac
        self.trail_len = trail_len
        self.interp_max = interp_max   # max frames to interpolate through occlusion

        # Trail: list of (cx, cy, is_interpolated)
        self._trail:  deque = deque(maxlen=trail_len)
        # Last N confirmed detections for trajectory prediction
        self._confirmed: deque = deque(maxlen=6)
        self._missing = 0   # consecutive frames without detection
        self._state = "lost"

    def _predicted_pos(self) -> Optional[tuple[float, float]]:
        """Simple linear extrapolation from last 2 confirmed points."""
        if len(self._confirmed) < 2:
            return None
        (x1,y1), (x2,y2) = self._confirmed[-2], self._confirmed[-1]
        return (x2 + (x2-x1), y2 + (y2-y1))

    def _dist(self, b: Box, pos: tuple[float,float]) -> float:
        return np.sqrt((b.cx - pos[0])**2 + (b.cy - pos[1])**2)

    def update(self, balls: list[Box],
               players: list[tuple[str, Box]],
               exclusion: Optional['ExclusionZones'] = None) -> Optional[Box]:

        player_boxes = [b for _, b, _ in players]

        # ── Step 1: size filter ───────────────────────────────────────────────
        sized = [b for b in balls
                 if np.sqrt(b.w**2 + b.h**2) <= self.max_diag]

        # ── Step 2: not inside player box ────────────────────────────────────
        clean = [b for b in sized
                 if not any(pb.x1 <= b.cx <= pb.x2 and pb.y1 <= b.cy <= pb.y2
                            for pb in player_boxes)]

        # ── Step 3: in court zone ─────────────────────────────────────────────
        if exclusion is not None:
            court = [b for b in clean if exclusion.point_in_court(b.cx, b.cy)]
            if court:
                clean = court   # prefer court candidates

        # ── Step 4: pick best candidate ───────────────────────────────────────
        best: Optional[Box] = None
        if clean:
            pred = self._predicted_pos()
            if pred and len(clean) > 1:
                # Pick closest to predicted trajectory
                best = min(clean, key=lambda b: self._dist(b, pred))
            else:
                best = max(clean, key=lambda b: b.score)

        # ── Step 5: fallback path tracing (interpolation) ─────────────────────
        if best is not None:
            self._confirmed.append((best.cx, best.cy))
            self._trail.append((best.cx, best.cy, False))  # confirmed
            self._missing = 0
            self._state = "in_play"
        else:
            self._missing += 1
            if self._missing <= self.interp_max and len(self._confirmed) >= 2:
                # Interpolate position along last trajectory
                pred = self._predicted_pos()
                if pred:
                    self._trail.append((pred[0], pred[1], True))  # interpolated
                    self._state = "in_play"
                    # Don't update _confirmed with interpolated pos
                else:
                    self._state = "lost"
            # else: ball truly lost, gap in trail
            else:
                self._state = "lost"

        return best

    def get_trail(self) -> list[tuple[float, float, bool]]:
        """Returns list of (cx, cy, is_interpolated) for drawing."""
        return list(self._trail)

    def get_state(self) -> str:
        return self._state

class PlayerTracker:
    def __init__(self, trail_len=50):
        self.trail_len = trail_len
        self.history = {
            "p1": deque(maxlen=trail_len),
            "p2": deque(maxlen=trail_len)
        }
        self.cumulative_distance = {
            "p1": 0.0,
            "p2": 0.0,
        }
        self.last_anchor = {}

        # 🔥 NEW: full history (entire match)
        self.full_history = {
            "p1": [],
            "p2": []
        }
        

    def update(self, players, frame_idx: Optional[int] = None):
        """
        players: list of Player objects
        """
        for p in players:
            cx, cy = p.box.cx, p.box.cy

            # Use feet position (IMPORTANT for realism)
            foot_y = p.box.y2

            if p.role in self.last_anchor:
                prev_x, prev_y = self.last_anchor[p.role]
                self.cumulative_distance[p.role] += float(np.hypot(cx - prev_x, foot_y - prev_y))
            self.last_anchor[p.role] = (cx, foot_y)
            self.history[p.role].append((cx, foot_y))

            self.full_history[p.role].append({
                "frame": frame_idx,
                "cx": cx,
                "cy": foot_y,
                "box": p.box.as_list(),
            })

    def get_trail(self, role):
        return list(self.history[role])

    def get_cumulative_distance(self, role):
        return float(self.cumulative_distance.get(role, 0.0))

# ─── ⑤ ViTPose Estimator ─────────────────────────────────────────────────────

class PoseEstimator:
    """
    Per-player pose estimation by directly cropping the player pixel region.

    Approach: crop the BGR frame to the detection bounding box first,
    then pass that crop to ViTPose as a standalone image with a full-image
    box [0, 0, w, h]. This guarantees:
      - ViTPose only ever sees one player — zero bleed from the other player,
        referee, court lines, or spectators
      - The crop is the exact region RF-DETR is confident about
      - Keypoints returned are in crop-local coords; we offset them back to
        full-frame coords for drawing

    Small fixed padding is added before cropping so feet/arms at box edges
    are not cut off. Clamped to frame boundaries.
    """

    def __init__(self, model_id="usyd-community/vitpose-base-simple",
                 device="auto", kp_thr=0.3, pad_px=10):
        self.device  = "cuda" if (device=="auto" and torch.cuda.is_available()) \
                       else (device if device != "auto" else "cpu")
        self.kp_thr  = kp_thr
        self.pad_px  = pad_px
        print(f"[Pose] Loading {model_id}...")
        from transformers import VitPoseForPoseEstimation, VitPoseImageProcessor
        self.proc  = VitPoseImageProcessor.from_pretrained(model_id)
        self.model = VitPoseForPoseEstimation.from_pretrained(model_id).to(self.device)
        self.model.eval()
        print("[Pose] Ready.")

    @torch.inference_mode()
    def __call__(self, bgr: np.ndarray,
                 assignments: list[tuple[str, Box]]) -> list[Optional[np.ndarray]]:
        if not assignments: return []
        fH, fW = bgr.shape[:2]
        p = self.pad_px
        results = []

        for role, box, _ in assignments:
            # ── 1. Crop the player pixel region from the frame ────────────────
            x1 = max(0,  int(box.x1) - p)
            y1 = max(0,  int(box.y1) - p)
            x2 = min(fW, int(box.x2) + p)
            y2 = min(fH, int(box.y2) + p)

            crop_bgr = bgr[y1:y2, x1:x2]
            if crop_bgr.size == 0 or (x2-x1) < 10 or (y2-y1) < 10:
                results.append(None)
                continue

            crop_h, crop_w = crop_bgr.shape[:2]
            crop_pil  = Image.fromarray(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB))

            # ── 2. Run ViTPose on the crop with a full-image box ──────────────
            # ViTPose sees only this player — no other person in frame at all
            full_box = [0, 0, crop_w, crop_h]
            try:
                inputs   = self.proc(crop_pil, boxes=[[full_box]],
                                     return_tensors="pt").to(self.device)
                outputs  = self.model(**inputs)
                pose_res = self.proc.post_process_pose_estimation(
                    outputs, boxes=[[full_box]])[0]

                if not pose_res:
                    results.append(None)
                    continue

                kps = pose_res[0]["keypoints"].cpu().numpy()  # (17,2) crop coords
                sc  = pose_res[0]["scores"].cpu().numpy()     # (17,)

                # ── 3. Offset keypoints back to full-frame coordinates ────────
                kps[:, 0] += x1   # x offset
                kps[:, 1] += y1   # y offset

                results.append(np.concatenate([kps, sc[:, None]], axis=1))

            except Exception:
                results.append(None)

        return results

class ShotDetector:
    def __init__(self, debug: bool = False, debug_history_limit: int = 4000):
        self.ball_history = deque(maxlen=8)
        self.last_shot_frame = -100
        self.cooldown = 8
        self.shots = []
        self.shot_counts = {"p1": 0, "p2": 0}
        self.active_hitter = None
        self.active_hitter_until = -1
        self.debug = debug
        self.debug_history = deque(maxlen=debug_history_limit)

    def _safe_float(self, value):
        if value == float("inf"):
            return None
        return round(float(value), 3)

    def _json_ready(self, value):
        if isinstance(value, dict):
            return {str(k): self._json_ready(v) for k, v in value.items()}
        if isinstance(value, (list, tuple, deque)):
            return [self._json_ready(v) for v in value]
        if isinstance(value, np.ndarray):
            return self._json_ready(value.tolist())
        if isinstance(value, np.bool_):
            return bool(value)
        if isinstance(value, np.integer):
            return int(value)
        if isinstance(value, np.floating):
            return float(value)
        return value

    def _record_debug(self, entry: dict):
        if self.debug:
            self.debug_history.append(self._json_ready(entry))

    def _build_debug_summary(self):
        summary = {
            "total_events": len(self.debug_history),
            "shots_detected": 0,
            "cooldown_suppressed": 0,
            "missing_ball": 0,
            "insufficient_history": 0,
            "no_players": 0,
            "rejected": 0,
            "by_reason": {},
        }
        for entry in self.debug_history:
            reason = entry.get("reason", "unknown")
            summary["by_reason"][reason] = summary["by_reason"].get(reason, 0) + 1
            if entry.get("shot_detected"):
                summary["shots_detected"] += 1
            elif reason == "cooldown_suppressed":
                summary["cooldown_suppressed"] += 1
            elif reason == "missing_ball":
                summary["missing_ball"] += 1
            elif reason == "insufficient_history":
                summary["insufficient_history"] += 1
            elif reason == "no_players":
                summary["no_players"] += 1
            else:
                summary["rejected"] += 1
        return summary

    def export_debug_report(self, output_path: str) -> Optional[dict]:
        if not self.debug:
            return None
        report = {
            "summary": self._build_debug_summary(),
            "shots": self.shots,
            "events": list(self.debug_history),
        }
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        safe_report = self._json_ready(report)
        path.write_text(json.dumps(safe_report, indent=2))
        return safe_report

    def get_overlay_state(self, frame_idx: int) -> dict:
        return {
            "active_hitter": self.active_hitter if frame_idx <= self.active_hitter_until else None,
            "shot_counts": dict(self.shot_counts),
        }

    def _distance(self, a, b):
        return np.linalg.norm(np.array(a) - np.array(b))

    def _box_center(self, box):
        return (box.cx, box.cy)

    def _point_to_box_distance(self, pt, box):
        x, y = pt
        dx = max(box.x1 - x, 0, x - box.x2)
        dy = max(box.y1 - y, 0, y - box.y2)
        return float(np.hypot(dx, dy))

    def _angle_deg(self, v1, v2):
        n1 = float(np.hypot(v1[0], v1[1]))
        n2 = float(np.hypot(v2[0], v2[1]))
        if n1 < 1e-6 or n2 < 1e-6:
            return 0.0
        cosang = float(np.dot(v1, v2) / (n1 * n2))
        cosang = float(np.clip(cosang, -1.0, 1.0))
        return float(np.degrees(np.arccos(cosang)))

    def _player_proximity(self, ball_pos, player):
        ball_x, ball_y = ball_pos
        wrist_dist = float("inf")
        if player.keypoints is not None:
            for wrist_idx in (9, 10):  # left wrist, right wrist
                if player.keypoints[wrist_idx, 2] >= 0.2:
                    wrist_pt = player.keypoints[wrist_idx, :2]
                    wrist_dist = min(wrist_dist, self._distance(ball_pos, wrist_pt))

        racket_dist = float("inf")
        if player.racket is not None:
            racket_dist = self._distance(ball_pos, self._box_center(player.racket))

        box_dist = self._point_to_box_distance(ball_pos, player.box)

        wrist_gate = max(24.0, player.box.h * 0.32)
        racket_gate = max(30.0, player.box.h * 0.42)
        box_gate = max(18.0, player.box.h * 0.14)

        score = 0.0
        if wrist_dist < float("inf"):
            score = max(score, 1.0 - wrist_dist / wrist_gate)
        if racket_dist < float("inf"):
            score = max(score, 1.0 - racket_dist / racket_gate)
        score = max(score, 1.0 - box_dist / box_gate)

        # Add softer proximity falloff beyond the strict gates so borderline
        # contact frames still retain ranking signal instead of collapsing to 0.
        if wrist_dist < float("inf"):
            score = max(score, 1.0 - wrist_dist / (wrist_gate * 2.2))
        if racket_dist < float("inf"):
            score = max(score, 1.0 - racket_dist / (racket_gate * 1.9))
        score = max(score, 1.0 - box_dist / (box_gate * 2.6))

        min_contact_dist = min(wrist_dist, racket_dist, box_dist)
        below_box = float(ball_y - player.box.y2)
        lateral_offset = float(abs(ball_x - player.box.cx))
        low_ball_zone = ball_y >= (player.box.cy + player.box.h * 0.12)
        center_lane = lateral_offset <= max(player.box.w * 0.55, 48.0)
        front_court_bounce_zone = (
            low_ball_zone and
            center_lane and
            below_box >= (-0.06 * player.box.h) and
            below_box <= (0.38 * player.box.h)
        )

        return {
            "player": player.role,
            "score": float(max(0.0, score)),
            "wrist_dist": wrist_dist,
            "racket_dist": racket_dist,
            "box_dist": box_dist,
            "min_contact_dist": min_contact_dist,
            "wrist_gate": wrist_gate,
            "racket_gate": racket_gate,
            "box_gate": box_gate,
            "below_box": below_box,
            "lateral_offset": lateral_offset,
            "front_court_bounce_zone": front_court_bounce_zone,
        }

    def update(self, ball, players, frame_idx):
        if ball is None:
            self._record_debug({
                "frame": frame_idx,
                "shot_detected": False,
                "reason": "missing_ball",
            })
            return False, None

        curr = (ball.cx, ball.cy)
        self.ball_history.append((frame_idx, np.array(curr, dtype=np.float32)))
        if len(self.ball_history) < 3:
            self._record_debug({
                "frame": frame_idx,
                "ball_pos": [round(curr[0], 2), round(curr[1], 2)],
                "shot_detected": False,
                "reason": "insufficient_history",
                "ball_history_len": len(self.ball_history),
            })
            return False, None

        (_, p0), (_, p1), (_, p2) = self.ball_history[-3], self.ball_history[-2], self.ball_history[-1]
        v1 = p1 - p0
        v2 = p2 - p1
        speed1 = float(np.hypot(v1[0], v1[1]))
        speed2 = float(np.hypot(v2[0], v2[1]))
        angle = self._angle_deg(v1, v2)
        accel = abs(speed2 - speed1)

        proximity = [self._player_proximity(curr, p) for p in players]
        if not proximity:
            self._record_debug({
                "frame": frame_idx,
                "ball_pos": [round(curr[0], 2), round(curr[1], 2)],
                "shot_detected": False,
                "reason": "no_players",
                "speed_before": round(speed1, 3),
                "speed_after": round(speed2, 3),
                "angle": round(angle, 3),
                "accel": round(accel, 3),
            })
            return False, None
        best = max(
            proximity,
            key=lambda item: (
                item["score"],
                -self._safe_float(item["min_contact_dist"]) if item["min_contact_dist"] < float("inf") else float("-inf"),
            ),
        )

        strong_proximity = best["score"] >= 0.55
        moderate_proximity = best["score"] >= 0.30
        trajectory_kink = angle >= 32.0 and max(speed1, speed2) >= 4.0
        acceleration_spike = accel >= 7.0 and max(speed1, speed2) >= 4.0
        near_contact = (
            best["wrist_dist"] < max(42.0, best["wrist_gate"] * 1.15) or
            best["racket_dist"] < max(52.0, best["racket_gate"] * 1.10) or
            best["box_dist"] < max(28.0, best["box_gate"] * 1.55)
        )
        contact_window = (
            best["wrist_dist"] < max(58.0, best["wrist_gate"] * 1.6) or
            best["racket_dist"] < max(68.0, best["racket_gate"] * 1.45) or
            best["box_dist"] < max(36.0, best["box_gate"] * 2.0)
        )
        hand_or_racket_contact = (
            best["wrist_dist"] < max(36.0, best["wrist_gate"] * 0.95) or
            best["racket_dist"] < max(44.0, best["racket_gate"] * 0.95)
        )
        box_only_near_contact = near_contact and not hand_or_racket_contact
        decelerating_ball = speed2 < speed1 * 0.92
        low_near_player_zone = (
            best["lateral_offset"] <= max(0.42 * players[[p.role for p in players].index(best["player"])].box.w, 42.0)
            if players else False
        )
        likely_near_player_bounce = (
            best["player"] == "p1" and
            (
                best["front_court_bounce_zone"] or
                (best["box_dist"] < max(50.0, best["box_gate"] * 2.1) and low_near_player_zone)
            ) and
            decelerating_ball and
            not trajectory_kink and
            not hand_or_racket_contact and
            best["box_dist"] < max(42.0, best["box_gate"] * 1.9)
        )
        box_only_bounce_kink = (
            best["player"] == "p1" and
            box_only_near_contact and
            decelerating_ball and
            trajectory_kink and
            not hand_or_racket_contact and
            best["box_dist"] < max(46.0, best["box_gate"] * 2.0)
        )

        is_shot = (
            (strong_proximity and (trajectory_kink or acceleration_spike or near_contact)) or
            (moderate_proximity and trajectory_kink and acceleration_spike) or
            (near_contact and max(speed1, speed2) >= 6.0) or
            (contact_window and acceleration_spike and max(speed1, speed2) >= 6.0) or
            (contact_window and trajectory_kink and best["score"] >= 0.22)
        )
        if best["player"] == "p1" and box_only_near_contact and not trajectory_kink and not hand_or_racket_contact:
            is_shot = False
        if box_only_bounce_kink:
            is_shot = False
        if likely_near_player_bounce:
            is_shot = False

        debug_entry = {
            "frame": frame_idx,
            "ball_pos": [round(curr[0], 2), round(curr[1], 2)],
            "shot_detected": False,
            "reason": "rejected",
            "player_count": len(players),
            "best_player": best["player"],
            "best_score": round(best["score"], 3),
            "speed_before": round(speed1, 3),
            "speed_after": round(speed2, 3),
            "angle": round(angle, 3),
            "accel": round(accel, 3),
            "conditions": {
                "strong_proximity": strong_proximity,
                "moderate_proximity": moderate_proximity,
                "trajectory_kink": trajectory_kink,
                "acceleration_spike": acceleration_spike,
                "near_contact": near_contact,
                "contact_window": contact_window,
                "hand_or_racket_contact": hand_or_racket_contact,
                "box_only_near_contact": box_only_near_contact,
                "decelerating_ball": decelerating_ball,
                "low_near_player_zone": low_near_player_zone,
                "box_only_bounce_kink": box_only_bounce_kink,
                "likely_near_player_bounce": likely_near_player_bounce,
            },
            "best_distances": {
                "wrist_dist": self._safe_float(best["wrist_dist"]),
                "racket_dist": self._safe_float(best["racket_dist"]),
                "box_dist": self._safe_float(best["box_dist"]),
                "min_contact_dist": self._safe_float(best["min_contact_dist"]),
                "below_box": self._safe_float(best["below_box"]),
                "lateral_offset": self._safe_float(best["lateral_offset"]),
            },
            "best_gates": {
                "wrist_gate": self._safe_float(best["wrist_gate"]),
                "racket_gate": self._safe_float(best["racket_gate"]),
                "box_gate": self._safe_float(best["box_gate"]),
            },
            "player_proximity": [
                {
                    "player": item["player"],
                    "score": round(item["score"], 3),
                    "wrist_dist": self._safe_float(item["wrist_dist"]),
                    "racket_dist": self._safe_float(item["racket_dist"]),
                    "box_dist": self._safe_float(item["box_dist"]),
                    "min_contact_dist": self._safe_float(item["min_contact_dist"]),
                    "wrist_gate": self._safe_float(item["wrist_gate"]),
                    "racket_gate": self._safe_float(item["racket_gate"]),
                    "box_gate": self._safe_float(item["box_gate"]),
                    "below_box": self._safe_float(item["below_box"]),
                    "lateral_offset": self._safe_float(item["lateral_offset"]),
                    "front_court_bounce_zone": item["front_court_bounce_zone"],
                }
                for item in proximity
            ],
        }

        if is_shot and (frame_idx - self.last_shot_frame > self.cooldown):
            self.last_shot_frame = frame_idx
            self.active_hitter = best["player"]
            self.active_hitter_until = frame_idx + 18
            self.shot_counts[best["player"]] = self.shot_counts.get(best["player"], 0) + 1

            shot_event = {
                "frame": frame_idx,
                "pos": [round(curr[0], 2), round(curr[1], 2)],
                "player": best["player"],
                "angle": round(angle, 1),
                "speed_before": round(speed1, 1),
                "speed_after": round(speed2, 1),
                "proximity_score": round(best["score"], 3),
            }
            self.shots.append(shot_event)
            debug_entry["shot_detected"] = True
            debug_entry["reason"] = "shot_detected"
            self._record_debug(debug_entry)

            return True, best["player"]

        if is_shot:
            debug_entry["reason"] = "cooldown_suppressed"
            debug_entry["cooldown_remaining"] = int(self.cooldown - (frame_idx - self.last_shot_frame))
        self._record_debug(debug_entry)

        return False, None
# ─── ⑥ Visualizer ─────────────────────────────────────────────────────────────

class Visualizer:
    @staticmethod
    def _draw_frosted_panel(canvas: np.ndarray, x1: int, y1: int, x2: int, y2: int,
                            fill=(8, 18, 34), alpha=0.78, border=(255, 255, 255)):
        overlay = canvas.copy()
        cv2.rectangle(overlay, (x1, y1), (x2, y2), fill, -1, cv2.LINE_AA)
        cv2.addWeighted(overlay, alpha, canvas, 1 - alpha, 0, canvas)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), border, 1, cv2.LINE_AA)

    @staticmethod
    def _format_distance(value: float) -> str:
        if value >= 10000:
            return f"{value/1000:.1f}k"
        return f"{value:.0f}"

    @staticmethod
    def _draw_distance_bar(canvas: np.ndarray, x1: int, y1: int, x2: int, y2: int,
                           value: float, max_value: float, color: tuple[int, int, int]):
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (42, 54, 74), -1, cv2.LINE_AA)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (86, 100, 122), 1, cv2.LINE_AA)
        if max_value <= 1e-6:
            return
        fill_ratio = float(np.clip(value / max_value, 0.0, 1.0))
        fill_w = max(8, int((x2 - x1) * fill_ratio))
        fill_x2 = min(x2, x1 + fill_w)
        cv2.rectangle(canvas, (x1, y1), (fill_x2, y2), color, -1, cv2.LINE_AA)
        gloss_h = max(2, (y2 - y1) // 3)
        cv2.rectangle(canvas, (x1, y1), (fill_x2, min(y2, y1 + gloss_h)), (255, 255, 255), -1, cv2.LINE_AA)
        overlay = canvas.copy()
        cv2.rectangle(overlay, (x1, y1), (fill_x2, y2), color, -1, cv2.LINE_AA)
        cv2.addWeighted(overlay, 0.18, canvas, 0.82, 0, canvas)

    @staticmethod
    def _draw_path_arrows(canvas: np.ndarray, points, color, stride=6,
                          arrow_len=16, tip_len=0.4, thickness=2):
        if points is None or len(points) < 2:
            return
        pts = np.array(points, dtype=np.int32)
        if len(pts) < 2:
            return
        arrow_indices = range(max(1, stride), len(pts), stride)
        for idx in arrow_indices:
            end = pts[idx]
            prev_idx = max(0, idx - 2)
            start = pts[prev_idx]
            direction = end.astype(np.float32) - start.astype(np.float32)
            norm = float(np.hypot(direction[0], direction[1]))
            if norm < 6:
                continue
            unit = direction / norm
            arrow_end = tuple(end.tolist())
            arrow_start = tuple((end - unit * arrow_len).astype(np.int32).tolist())
            cv2.arrowedLine(
                canvas,
                arrow_start,
                arrow_end,
                (255, 255, 255),
                thickness + 2,
                cv2.LINE_AA,
                tipLength=tip_len,
            )
            cv2.arrowedLine(
                canvas,
                arrow_start,
                arrow_end,
                color,
                thickness,
                cv2.LINE_AA,
                tipLength=tip_len,
            )

    @staticmethod
    def _draw_path_arrows_dense(canvas: np.ndarray, points, color,
                                min_arrows=4, max_arrows=9,
                                arrow_len=16, tip_len=0.45, thickness=2):
        if points is None or len(points) < 2:
            return
        pts = np.array(points, dtype=np.int32)
        if len(pts) < 2:
            return

        # Choose a stride that guarantees several direction cues on long paths
        # while keeping short paths uncluttered.
        target_arrows = int(np.clip(len(pts) // 20, min_arrows, max_arrows))
        stride = max(4, len(pts) // max(1, target_arrows))
        Visualizer._draw_path_arrows(
            canvas,
            pts,
            color,
            stride=stride,
            arrow_len=arrow_len,
            tip_len=tip_len,
            thickness=thickness,
        )

    @staticmethod
    def _draw_standalone_arrowheads(canvas: np.ndarray, points, color,
                                    min_arrows=5, max_arrows=10,
                                    arrow_len=20, arrow_width=10):
        if points is None or len(points) < 2:
            return
        pts = np.array(points, dtype=np.float32)
        if len(pts) < 2:
            return

        seg = pts[1:] - pts[:-1]
        seg_len = np.hypot(seg[:, 0], seg[:, 1])
        total_len = float(seg_len.sum())
        if total_len < 30:
            return

        target_arrows = int(np.clip(total_len / 120.0, min_arrows, max_arrows))
        spacing = total_len / (target_arrows + 1)
        if spacing <= 0:
            return

        cumulative = np.concatenate([[0.0], np.cumsum(seg_len)])

        for k in range(1, target_arrows + 1):
            dist_target = k * spacing
            idx = int(np.searchsorted(cumulative, dist_target, side="left"))
            idx = int(np.clip(idx, 1, len(pts) - 1))

            tip = pts[idx]

            back_idx = idx - 1
            while back_idx > 0 and np.hypot(*(tip - pts[back_idx])) < arrow_len * 0.9:
                back_idx -= 1

            direction = tip - pts[back_idx]
            norm = float(np.hypot(direction[0], direction[1]))
            if norm < 8:
                continue

            unit = direction / norm
            normal = np.array([-unit[1], unit[0]], dtype=np.float32)
            base = tip - unit * arrow_len
            left = base + normal * arrow_width
            right = base - normal * arrow_width

            halo = np.array(
                [
                    tip + unit * 2,
                    left - unit * 2 + normal * 2,
                    right - unit * 2 - normal * 2,
                ],
                dtype=np.int32,
            )
            arrow = np.array([tip, left, right], dtype=np.int32)

            cv2.fillConvexPoly(canvas, halo, (255, 255, 255), cv2.LINE_AA)
            cv2.fillConvexPoly(canvas, arrow, color, cv2.LINE_AA)

    @staticmethod
    def draw(frame: np.ndarray, r: FrameResult,
             trail: list = None,
             show_zones: bool = False,
             exclusion: 'ExclusionZones' = None, player_trails=None, shot=None) -> np.ndarray:
        vis = frame.copy()
        player_names = (r.hud or {}).get("player_names", {"p1": "P1", "p2": "P2"})

        # Exclusion zone overlay (debug)
        if show_zones and exclusion is not None:
            vis = exclusion.draw(vis)

        # Ball trail — fading dots
        if trail:
            n = len(trail)
            for idx, (cx, cy, interp) in enumerate(trail):
                alpha  = (idx + 1) / n
                radius = max(2, int(6 * alpha))
                color  = (100, 100, 255) if interp else TRAIL_COLOR
                opacity = int(255 * alpha * 0.7)
                cv2.circle(vis, (int(cx), int(cy)), radius, color, -1)

        if player_trails:
            for role, pts in player_trails.items():
                color = (0, 255, 255) if role == "p1" else (255, 0, 255)

                for i in range(1, len(pts)):
                    alpha = i / len(pts)

                    thickness = max(1, int(4 * alpha))

                    cv2.line(
                        vis,
                        (int(pts[i-1][0]), int(pts[i-1][1])),
                        (int(pts[i][0]), int(pts[i][1])),
                        color,
                        thickness
                    )
                Visualizer._draw_path_arrows(vis, pts, color, stride=6, arrow_len=14, tip_len=0.45, thickness=2)

        # Current ball
        if r.ball is not None:
            cx, cy = int(r.ball.cx), int(r.ball.cy)
            cv2.circle(vis, (cx, cy), 8,  BALL_COLOR, -1)
            cv2.circle(vis, (cx, cy), 10, (255,255,255), 2)

        # Players
        for p in r.players:
            ci  = 0 if p.role == "p1" else 1
            col = PLAYER_COLORS[ci]
            sk  = SKELETON_COLORS[ci]
            x1, y1, x2, y2 = p.box.xyxy_int()
            cv2.rectangle(vis, (x1,y1), (x2,y2), col, 2)
            cv2.putText(vis, f"{player_names.get(p.role, p.role.upper())} {p.box.score:.2f}",
                        (x1, y1-8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
            if p.keypoints is not None:
                kp = p.keypoints
                for i, j in COCO_SKELETON:
                    if kp[i,2] >= 0.3 and kp[j,2] >= 0.3:
                        cv2.line(vis,
                                 (int(kp[i,0]), int(kp[i,1])),
                                 (int(kp[j,0]), int(kp[j,1])), sk, 2)
                for x, y, c in kp:
                    if c >= 0.3:
                        cv2.circle(vis, (int(x),int(y)), 4, (255,255,255), -1)
                        cv2.circle(vis, (int(x),int(y)), 5, sk, 1)
            
            # Draw racket
            if p.racket is not None:
                rx1, ry1, rx2, ry2 = p.racket.xyxy_int()
                cv2.rectangle(vis, (rx1, ry1), (rx2, ry2), (255, 0, 255), 2)  # purple
                cv2.putText(vis, "RACKET",
                            (rx1, ry1-5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                            (255, 0, 255), 1)
                
            if shot:
                cv2.putText(vis, "SHOT", (60, 150),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.2,
                            (0, 0, 255), 3)

        # Broadcast HUD
        hud = r.hud or {}
        active_hitter = hud.get("active_hitter")
        active_stroke = hud.get("active_stroke") or {}
        active_stroke_label = active_stroke.get("label")
        active_stroke_conf = active_stroke.get("confidence")
        shot_counts = hud.get("shot_counts", {})
        distance_covered = hud.get("distance_covered", {})
        h, w = vis.shape[:2]

        # Top-center active hitter ribbon
        ribbon_w = min(360, max(220, w // 3))
        ribbon_h = 56
        ribbon_x1 = (w - ribbon_w) // 2
        ribbon_y1 = 18
        ribbon_x2 = ribbon_x1 + ribbon_w
        ribbon_y2 = ribbon_y1 + ribbon_h
        hitter_color = (70, 70, 70)
        hitter_label = "RALLY LIVE"
        hitter_sub = "No fresh strike"
        if active_hitter == "p1":
            hitter_color = (0, 215, 255)
            hitter_label = active_stroke_label.upper() if active_stroke_label else "ACTIVE HITTER"
            hitter_sub = f"{player_names.get('p1', 'P1')} controls the rally"
        elif active_hitter == "p2":
            hitter_color = (255, 90, 220)
            hitter_label = active_stroke_label.upper() if active_stroke_label else "ACTIVE HITTER"
            hitter_sub = f"{player_names.get('p2', 'P2')} controls the rally"
        if active_stroke_label and active_stroke_conf is not None:
            hitter_sub = f"{hitter_sub} · {float(active_stroke_conf):.0%}"
        Visualizer._draw_frosted_panel(vis, ribbon_x1, ribbon_y1, ribbon_x2, ribbon_y2, fill=(10, 18, 30), alpha=0.82)
        cv2.rectangle(vis, (ribbon_x1 + 10, ribbon_y1 + 10), (ribbon_x1 + 22, ribbon_y2 - 10), hitter_color, -1, cv2.LINE_AA)
        cv2.putText(vis, hitter_label, (ribbon_x1 + 36, ribbon_y1 + 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.62, (238, 244, 255), 2, cv2.LINE_AA)
        cv2.putText(vis, hitter_sub, (ribbon_x1 + 36, ribbon_y1 + 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.58, hitter_color, 2, cv2.LINE_AA)

        # Bottom player cards
        card_w = 245
        card_h = 122
        card_y2 = h - 22
        card_y1 = card_y2 - card_h
        max_distance = max(
            float(distance_covered.get("p1", 0.0)),
            float(distance_covered.get("p2", 0.0)),
            1.0,
        )
        player_specs = [
            ("p1", 20, (0, 215, 255), player_names.get("p1", "P1")),
            ("p2", w - card_w - 20, (255, 90, 220), player_names.get("p2", "P2")),
        ]
        for role, x1, color, label in player_specs:
            x2 = x1 + card_w
            Visualizer._draw_frosted_panel(vis, x1, card_y1, x2, card_y2, fill=(10, 16, 28), alpha=0.8)
            cv2.rectangle(vis, (x1 + 12, card_y1 + 14), (x1 + 24, card_y1 + 104), color, -1, cv2.LINE_AA)
            cv2.putText(vis, label, (x1 + 38, card_y1 + 34),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (245, 248, 255), 2, cv2.LINE_AA)
            if active_hitter == role:
                cv2.putText(vis, "LIVE", (x2 - 64, card_y1 + 34),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.62, color, 2, cv2.LINE_AA)

            Visualizer._draw_distance_bar(
                vis,
                x1 + 38,
                card_y1 + 44,
                x2 - 18,
                card_y1 + 58,
                float(distance_covered.get(role, 0.0)),
                max_distance,
                color,
            )

            cv2.putText(vis, "SHOTS", (x1 + 38, card_y1 + 82),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.52, (155, 170, 190), 1, cv2.LINE_AA)
            cv2.putText(vis, str(shot_counts.get(role, 0)), (x1 + 38, card_y1 + 110),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)

            cv2.putText(vis, "COVERED", (x1 + 122, card_y1 + 82),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.52, (155, 170, 190), 1, cv2.LINE_AA)
            cv2.putText(vis, Visualizer._format_distance(distance_covered.get(role, 0.0)), (x1 + 122, card_y1 + 110),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.88, color, 2, cv2.LINE_AA)
        return vis


# ─── ⑦ Pipeline ───────────────────────────────────────────────────────────────

class Pipeline:
    def __init__(
        self,
        vitpose            = "usyd-community/vitpose-base-simple",
        device             = "auto",
        person_thr         = 0.35,
        ball_thr           = 0.30,
        run_pose           = True,
        rfdetr_res         = 960,
        top_frac           = 0.15,
        bottom_frac        = 0.02,
        left_frac          = 0.08,
        right_frac         = 0.08,
        min_height_frac    = 0.0,
        max_ball_diag_frac = 0.05,
        trail_len          = 25,
        show_zones         = False,
        output_dir         = "output",
        annotate_court     = True,
        court_model_path   = "models/keypoints_model.pth",
        court_keypoints_override = None,
        player_names       = None,
        shot_debug         = False,
        enable_stroke_classifier = False,
        stroke_model_path  = "models/stroke_classifier.joblib",
        stroke_window      = 12,
    ):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.shots_dir = self.output_dir / "shots"
        self.shot_paths: list[str] = []
        self.device = "cuda" if (device == "auto" and torch.cuda.is_available()) else (device if device != "auto" else "cpu")
        self.det    = RFDETRDetector(self.device, person_thr, ball_thr, rfdetr_res)
        self.pose   = PoseEstimator(vitpose, self.device) if run_pose else None
        self.show_zones = show_zones
        self.viz    = Visualizer()
        self.player_names = {
            "p1": "P1",
            "p2": "P2",
        }
        if player_names:
            for role in ("p1", "p2"):
                value = str(player_names.get(role, "")).strip()
                if value:
                    self.player_names[role] = value

        # Lazy-init (need frame dims)
        self._exclusion     = None
        self._player_filter = None
        self._identity_assigner = PlayerIdentityAssigner()
        self._ball_tracker  = None
        self._player_tracker = PlayerTracker(trail_len=50)
        self._cfg = dict(top_frac=top_frac, bottom_frac=bottom_frac,
                         left_frac=left_frac, right_frac=right_frac,
                         min_height_frac=min_height_frac,
                         max_ball_diag_frac=max_ball_diag_frac,
                         trail_len=trail_len)

        # Court lines via homography — drawn every frame at ~0ms cost
        self.court = None
        court_model_file = Path(court_model_path)
        if annotate_court and _COURT_MODEL_AVAILABLE and court_model_file.exists():
            self.court = PredictedCourtOverlay(CourtLineDetector(str(court_model_file), device=self.device))
            if court_keypoints_override is not None:
                self.court.set_keypoints(court_keypoints_override)
            print(f"[Court] Keypoint model loaded from {court_model_file}")
        elif annotate_court and not court_model_file.exists():
            print(f"[Court] Court model not found at {court_model_file} — skipping court annotation")
        elif annotate_court and not _COURT_MODEL_AVAILABLE:
            print("[Court] court_line_detector module unavailable — skipping court annotation")
        elif _COURT_AVAILABLE:
            proj = CourtProjector()
            if proj.load("court_calib.json"):
                self.court = proj
                print("[Court] Calibration loaded — court lines enabled")
            else:
                print("[Court] No court_calib.json. Run: python tennis_analyzer.py --calibrate --input video.mp4")

        self._shot_detector = ShotDetector(debug=shot_debug)
        self.stroke_classifier = None
        self.stroke_model_path = str(stroke_model_path) if stroke_model_path else None
        self._stroke_history = deque(maxlen=max(2, int(stroke_window)))
        self._stroke_predictions: list[dict] = []
        self._stroke_counts = {
            "forehand": 0,
            "backhand": 0,
            "volley": 0,
        }
        self._active_stroke = None
        self._active_stroke_until = -1

        if enable_stroke_classifier:
            model_file = Path(stroke_model_path)
            if model_file.exists():
                try:
                    from stroke_classifier import StrokeClassifier
                    self.stroke_classifier = StrokeClassifier(model_file)
                    history_len = max(self._stroke_history.maxlen or 2, self.stroke_classifier.window_size)
                    self._stroke_history = deque(maxlen=history_len)
                    print(f"[Stroke] Classifier loaded from {model_file}")
                except Exception as exc:
                    print(f"[Stroke] Could not load classifier from {model_file}: {exc}")
            else:
                print(f"[Stroke] Classifier model not found at {model_file} — skipping stroke labels")

    def _init(self, H: int, W: int):
        c = self._cfg
        self._exclusion     = ExclusionZones(H, W, c["top_frac"], c["bottom_frac"],
                                             c["left_frac"], c["right_frac"])
        self._player_filter = PlayerFilter(W, c["min_height_frac"])
        self._ball_tracker  = BallTracker(W, H, c["max_ball_diag_frac"], c["trail_len"])

    def assign_rackets(self, players, rackets):
        assigned = []

        for role, pbox in players:
            best_racket = None
            min_dist = 1e9

            for r in rackets:
                # distance between centers
                dist = ((pbox.cx - r.cx)**2 + (pbox.cy - r.cy)**2)**0.5

                # also ensure racket is near player
                if dist < min_dist and dist < pbox.h:  # threshold
                    min_dist = dist
                    best_racket = r

            assigned.append((role, pbox, best_racket))

        return assigned
    
    def save_shot_frame(self, frame, players, hitter, frame_idx):
        import numpy as np
        import cv2

        self.shots_dir.mkdir(parents=True, exist_ok=True)

        for p in players:
            if p.role != hitter:
                continue

            if p.keypoints is None:
                return

            x1, y1, x2, y2 = p.box.xyxy_int()

            # ─── Padding (important for full pose) ───
            pad = 40
            H, W = frame.shape[:2]

            x1 = max(0, x1 - pad)
            y1 = max(0, y1 - pad)
            x2 = min(W, x2 + pad)
            y2 = min(H, y2 + pad)

            h = y2 - y1
            w = x2 - x1

            # Render at higher resolution first, then downsample for a cleaner,
            # more broadcast-style pose card.
            scale = 2
            hh, ww = max(1, h * scale), max(1, w * scale)
            pose_img = np.zeros((hh, ww, 3), dtype=np.uint8)

            kp = p.keypoints

            # ─── Broadcast-inspired palette ───
            bg_top = np.array([10, 18, 34], dtype=np.float32)
            bg_bottom = np.array([2, 5, 12], dtype=np.float32)
            for row in range(hh):
                t = row / max(1, hh - 1)
                pose_img[row, :, :] = ((1 - t) * bg_top + t * bg_bottom).astype(np.uint8)

            # Subtle spotlight to avoid flat black debug-card look
            yy, xx = np.mgrid[0:hh, 0:ww]
            cx, cy = ww / 2.0, hh / 2.0
            rx, ry = max(ww * 0.7, 1), max(hh * 0.9, 1)
            radial = 1.0 - np.clip(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2, 0, 1)
            pose_img = np.clip(pose_img.astype(np.float32) + radial[..., None] * 20.0, 0, 255).astype(np.uint8)

            joint_color = (82, 227, 255)      # electric cyan
            bone_color = (255, 176, 66)       # broadcast amber
            accent_color = (255, 255, 255)    # white highlight
            glow_color = (255, 210, 120)      # warm glow

            # ─── Draw skeleton (with glow) ───
            for i, j in COCO_SKELETON:
                if kp[i,2] > 0.3 and kp[j,2] > 0.3:
                    pt1 = (int((kp[i,0] - x1) * scale), int((kp[i,1] - y1) * scale))
                    pt2 = (int((kp[j,0] - x1) * scale), int((kp[j,1] - y1) * scale))

                    cv2.line(pose_img, pt1, pt2, glow_color, 10, cv2.LINE_AA)
                    cv2.line(pose_img, pt1, pt2, bone_color, 6, cv2.LINE_AA)
                    cv2.line(pose_img, pt1, pt2, accent_color, 2, cv2.LINE_AA)

            # ─── Draw joints (with glow) ───
            for x, y, c in kp:
                if c > 0.3:
                    cx = int((x - x1) * scale)
                    cy = int((y - y1) * scale)

                    cv2.circle(pose_img, (cx, cy), 11, glow_color, -1, cv2.LINE_AA)
                    cv2.circle(pose_img, (cx, cy), 7, accent_color, -1, cv2.LINE_AA)
                    cv2.circle(pose_img, (cx, cy), 5, joint_color, -1, cv2.LINE_AA)

            # Downsample for smoother, sleeker lines
            pose_img = cv2.resize(pose_img, (w, h), interpolation=cv2.INTER_AREA)

            # Thin outer frame for a more polished card finish
            cv2.rectangle(pose_img, (0, 0), (max(0, w - 1), max(0, h - 1)), (36, 66, 98), 2, cv2.LINE_AA)

            # ─── Save image ───
            filename = self.shots_dir / f"{hitter}_pose_{frame_idx}.png"
            cv2.imwrite(str(filename), pose_img)
            self.shot_paths.append(str(filename))

            print(f"✅ Saved pose: {filename}")

    def save_shot_debug_report(self):
        report_path = self.output_dir / "shot_debug_report.json"
        report = self._shot_detector.export_debug_report(str(report_path))
        if report is None:
            return None, None
        return str(report_path), report.get("summary")

    def _classify_stroke(self, hitter: str, frame_idx: int):
        if self.stroke_classifier is None:
            return None
        prediction = self.stroke_classifier.predict(list(self._stroke_history), hitter)
        if prediction is None:
            return None

        record = {
            "frame": int(frame_idx),
            "player": hitter,
            **prediction.as_dict(),
        }
        self._stroke_predictions.append(record)
        self._stroke_counts[prediction.label] = self._stroke_counts.get(prediction.label, 0) + 1
        self._active_stroke = record
        self._active_stroke_until = frame_idx + 18

        if self._shot_detector.shots:
            self._shot_detector.shots[-1]["stroke"] = prediction.label
            self._shot_detector.shots[-1]["stroke_confidence"] = round(float(prediction.confidence), 4)
            self._shot_detector.shots[-1]["stroke_probabilities"] = record["probabilities"]

        return record

    def save_stroke_report(self):
        if not self._stroke_predictions:
            return None
        report_path = self.output_dir / "stroke_predictions.json"
        report = {
            "model_path": self.stroke_model_path,
            "classes": ["forehand", "backhand", "volley"],
            "counts": dict(self._stroke_counts),
            "predictions": self._stroke_predictions,
        }
        report_path.write_text(json.dumps(report, indent=2))
        return str(report_path)

    def save_presentation_data(
        self,
        input_path: str,
        results: list[FrameResult],
        summary: dict,
        max_frames: int = 2000,
    ) -> str:
        cap = cv2.VideoCapture(input_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        cap.release()

        stride = max(1, int(np.ceil(len(results) / max(1, max_frames))))

        court_payload = None
        court_keypoints = getattr(self.court, "keypoints", None)
        if court_keypoints is not None:
            image_points = np.asarray(court_keypoints, dtype=np.float32).reshape(-1, 2)
            usable = min(len(image_points), len(COURT_KEYPOINT_WORLD))
            if usable >= 4:
                homography, _ = cv2.findHomography(
                    image_points[:usable],
                    COURT_KEYPOINT_WORLD[:usable],
                    method=cv2.RANSAC,
                    ransacReprojThreshold=1.2,
                )
                if homography is not None:
                    court_payload = {
                        "image_keypoints": [
                            [round(float(x), 2), round(float(y), 2)]
                            for x, y in image_points[:usable]
                        ],
                        "world_keypoints": [
                            [round(float(x), 4), round(float(z), 4)]
                            for x, z in COURT_KEYPOINT_WORLD[:usable]
                        ],
                        "image_to_court_homography": [
                            [float(v) for v in row]
                            for row in homography.tolist()
                        ],
                        "units": "meters",
                    }

        def box_payload(box: Optional[Box]):
            if box is None:
                return None
            return {
                "x1": round(float(box.x1), 2),
                "y1": round(float(box.y1), 2),
                "x2": round(float(box.x2), 2),
                "y2": round(float(box.y2), 2),
                "cx": round(float(box.cx), 2),
                "cy": round(float(box.cy), 2),
                "score": round(float(box.score), 4),
            }

        def keypoints_payload(keypoints):
            if keypoints is None:
                return []
            points = np.asarray(keypoints, dtype=np.float32)
            return [
                [
                    round(float(x), 2),
                    round(float(y), 2),
                    round(float(conf), 4),
                ]
                for x, y, conf in points
            ]

        frames = []
        for pos, result in enumerate(results):
            if pos % stride != 0 and pos != len(results) - 1:
                continue
            frames.append({
                "idx": int(result.idx),
                "ms": round(float(result.ms), 2),
                "players": [
                    {
                        "role": player.role,
                        "name": self.player_names.get(player.role, player.role.upper()),
                        "box": box_payload(player.box),
                        "racket": box_payload(player.racket),
                        "keypoints": keypoints_payload(player.keypoints),
                    }
                    for player in result.players
                ],
                "ball": box_payload(result.ball),
                "hud": result.hud or {},
            })

        report = {
            "metadata": {
                "input_path": str(input_path),
                "fps": round(float(fps), 3),
                "frame_width": width,
                "frame_height": height,
                "total_frames": total_frames,
                "exported_frames": len(frames),
                "export_stride": stride,
                "player_names": dict(self.player_names),
                "pipeline": {
                    "detector": "RF-DETR Large",
                    "pose": "ViTPose" if self.pose is not None else "disabled",
                    "identity": "court-side assignment",
                    "projection": "court homography" if court_payload else "fallback pixel scaling",
                    "stroke_classifier": bool(self.stroke_classifier is not None),
                },
            },
            "court": court_payload,
            "summary": summary,
            "frames": frames,
            "shots": list(self._shot_detector.shots),
            "strokes": list(self._stroke_predictions),
        }

        report_path = self.output_dir / "presentation_data.json"
        report_path.write_text(json.dumps(self._shot_detector._json_ready(report), indent=2))
        return str(report_path)

    def save_player_positions_overlay(self, video_path, interval_sec=2, output_path=None):
        import cv2
        import numpy as np

        self.output_dir.mkdir(parents=True, exist_ok=True)

        cap = cv2.VideoCapture(video_path)

        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        step = max(1, int(fps * interval_sec))

        ret, base_frame = cap.read()
        if not ret:
            cap.release()
            print("❌ No frames collected")
            return

        canvas = base_frame.copy()

        def nearest_samples(role: str):
            history = self._player_tracker.full_history[role]
            if not history:
                return []
            targets = list(range(0, total_frames, step))
            samples = []
            used_frames = set()
            for target in targets:
                candidate = min(
                    history,
                    key=lambda item: abs((item.get("frame") or 0) - target),
                )
                frame_id = candidate.get("frame")
                if frame_id is None or frame_id in used_frames:
                    continue
                used_frames.add(frame_id)
                samples.append(candidate)
            return samples

        def blend_cutout(dst, frame, sample, color, alpha=0.78):
            x1, y1, x2, y2 = [int(v) for v in sample["box"]]
            pad = 18
            h, w = dst.shape[:2]
            x1 = max(0, x1 - pad)
            y1 = max(0, y1 - pad)
            x2 = min(w, x2 + pad)
            y2 = min(h, y2 + pad)
            if x2 <= x1 or y2 <= y1:
                return

            crop = frame[y1:y2, x1:x2]
            base_crop = base_frame[y1:y2, x1:x2]
            diff = cv2.absdiff(crop, base_crop)
            gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
            _, mask = cv2.threshold(gray, 32, 255, cv2.THRESH_BINARY)
            kernel = np.ones((5, 5), np.uint8)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
            mask = cv2.dilate(mask, kernel, iterations=2)

            if cv2.countNonZero(mask) < 40:
                return

            # Build a softer, more photographic motion echo instead of a silhouette.
            mask_blur = cv2.GaussianBlur(mask, (0, 0), 7)
            alpha_mask = (mask_blur.astype(np.float32) / 255.0) * alpha
            alpha_mask = alpha_mask[..., None]

            # Lift the sampled player slightly so it pops from the base frame.
            crop_float = crop.astype(np.float32)
            boosted = crop_float * 1.18 + 12.0

            # Add a subtle player tint without turning the result into an outline.
            tint = np.zeros_like(crop_float)
            tint[:, :] = np.array(color, dtype=np.float32)
            boosted = boosted * 0.88 + tint * 0.12
            boosted = np.clip(boosted, 0, 255)

            base_region = dst[y1:y2, x1:x2].astype(np.float32)
            composite = boosted * alpha_mask + base_region * (1 - alpha_mask)
            dst[y1:y2, x1:x2] = np.clip(composite, 0, 255).astype(np.uint8)

        frame_cache = {}
        colors = {
            "p1": (80, 240, 255),
            "p2": (255, 120, 255),
        }

        def smooth_path(history, samples_per_segment=10):
            pts = np.array([(float(p["cx"]), float(p["cy"])) for p in history], dtype=np.float32)
            if len(pts) < 2:
                return pts
            smoothed = [pts[0]]
            for i in range(len(pts) - 1):
                p0 = pts[i - 1] if i > 0 else pts[i]
                p1 = pts[i]
                p2 = pts[i + 1]
                p3 = pts[i + 2] if i + 2 < len(pts) else pts[i + 1]
                for t in np.linspace(0, 1, samples_per_segment, endpoint=False):
                    t2 = t * t
                    t3 = t2 * t
                    point = 0.5 * (
                        (2 * p1)
                        + (-p0 + p2) * t
                        + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2
                        + (-p0 + 3 * p1 - 3 * p2 + p3) * t3
                    )
                    smoothed.append(point)
            smoothed.append(pts[-1])
            return np.array(smoothed, dtype=np.float32)

        def draw_sleek_trail(dst, history, color):
            if len(history) < 2:
                return

            pts = smooth_path(history)
            if len(pts) < 2:
                return

            glow_layer = dst.copy()
            core_layer = dst.copy()
            accent_layer = dst.copy()
            n = len(pts)

            for i in range(1, n):
                progress = i / max(1, n - 1)
                pt1 = tuple(pts[i - 1].astype(np.int32))
                pt2 = tuple(pts[i].astype(np.int32))

                glow_thickness = max(6, int(14 * progress))
                core_thickness = max(2, int(6 * progress))
                accent_thickness = max(1, int(2 * progress))

                glow_color = tuple(int(c * 0.45) for c in color)
                core_color = color
                accent_color = (255, 255, 255)

                cv2.line(glow_layer, pt1, pt2, glow_color, glow_thickness, cv2.LINE_AA)
                cv2.line(core_layer, pt1, pt2, core_color, core_thickness, cv2.LINE_AA)
                cv2.line(accent_layer, pt1, pt2, accent_color, accent_thickness, cv2.LINE_AA)

            cv2.addWeighted(glow_layer, 0.28, dst, 0.72, 0, dst)
            cv2.addWeighted(core_layer, 0.80, dst, 0.20, 0, dst)
            cv2.addWeighted(accent_layer, 0.20, dst, 0.80, 0, dst)

            start = tuple(pts[0].astype(np.int32))
            end = tuple(pts[-1].astype(np.int32))

            cv2.circle(dst, start, 9, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(dst, start, 6, (40, 255, 120), -1, cv2.LINE_AA)

            cv2.circle(dst, end, 12, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.circle(dst, end, 7, (0, 70, 255), -1, cv2.LINE_AA)

            direction = pts[-1] - pts[-2]
            norm = float(np.hypot(direction[0], direction[1]))
            if norm > 1:
                unit = direction / norm
                tip = end
                left = (
                    int(end[0] - unit[0] * 18 - unit[1] * 8),
                    int(end[1] - unit[1] * 18 + unit[0] * 8),
                )
                right = (
                    int(end[0] - unit[0] * 18 + unit[1] * 8),
                    int(end[1] - unit[1] * 18 - unit[0] * 8),
                )
                cv2.fillConvexPoly(dst, np.array([tip, left, right], dtype=np.int32), color, cv2.LINE_AA)
            Visualizer._draw_standalone_arrowheads(
                dst,
                pts,
                color,
                min_arrows=5,
                max_arrows=10,
                arrow_len=18,
                arrow_width=8,
            )

        for role in ["p1", "p2"]:
            for sample in nearest_samples(role):
                frame_id = int(sample["frame"])
                if frame_id not in frame_cache:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_id)
                    ok, sampled_frame = cap.read()
                    if not ok:
                        continue
                    frame_cache[frame_id] = sampled_frame
                blend_cutout(canvas, frame_cache[frame_id], sample, colors[role])

        # ─────────────────────────────────────────────
        # 🎾 Draw trajectories
        # ─────────────────────────────────────────────

        colors = {
            "p1": (0, 255, 255),   # cyan/yellow
            "p2": (255, 0, 255)    # magenta
        }

        tracker = self._player_tracker

        for role in ["p1", "p2"]:
            history = tracker.full_history[role]

            if len(history) < 2:
                continue

            draw_sleek_trail(canvas, history, colors[role])

        cap.release()

        # ─── Save ───
        out_path = Path(output_path) if output_path else self.output_dir / "player_positions_overlay.png"
        cv2.imwrite(str(out_path), canvas)

        print(f"✅ Saved final overlay: {out_path}")
        return str(out_path)
    
    def step(self, bgr: np.ndarray, idx: int = 0) -> tuple[FrameResult, list]:
        H, W = bgr.shape[:2]
        if self._exclusion is None:
            self._init(H, W)
        t0 = time.perf_counter()
        persons, raw_balls, rackets = self.det(bgr)
        court_persons = self._exclusion.filter_persons(persons)
        side_assignments = self._player_filter(court_persons)
        assignments = self._identity_assigner(side_assignments)
        assignments = self.assign_rackets(assignments, rackets)
        ball          = self._ball_tracker.update(raw_balls, assignments, self._exclusion)
        trail         = self._ball_tracker.get_trail()
        players = []
        if self.pose and assignments:
            kps_list = self.pose(bgr, assignments)
            for (role, box, racket), kps in zip(assignments, kps_list):
                players.append(Player(role, box, racket, kps))
        else:
            for role, box, racket in assignments:
                players.append(Player(role, box, racket))
        ms = (time.perf_counter() - t0) * 1000
        self._player_tracker.update(players, frame_idx=idx)
        player_trails = {
            "p1": self._player_tracker.get_trail("p1"),
            "p2": self._player_tracker.get_trail("p2")
        }
        r = FrameResult(idx, players, ball, ms, {})
        self._stroke_history.append(r)
        shot, hitter = self._shot_detector.update(ball, players, idx)
        stroke_prediction = None
        if shot:
            stroke_prediction = self._classify_stroke(hitter, idx)
            self.save_shot_frame(bgr, players, hitter, idx)
        hud = self._shot_detector.get_overlay_state(idx)
        if self._active_stroke is not None and idx <= self._active_stroke_until:
            hud["active_stroke"] = dict(self._active_stroke)
        if stroke_prediction is not None:
            hud["stroke_prediction"] = dict(stroke_prediction)
        hud["stroke_counts"] = dict(self._stroke_counts)
        hud["distance_covered"] = {
            "p1": self._player_tracker.get_cumulative_distance("p1"),
            "p2": self._player_tracker.get_cumulative_distance("p2"),
        }
        hud["player_names"] = dict(self.player_names)
        r.hud = hud
        return r, trail, player_trails, shot


    def run(self, src: str, dst: Optional[str] = None, max_frames=None, skip=1,
            progress_callback: Optional[Callable[[dict], None]] = None):
        cap = cv2.VideoCapture(src)
        if not cap.isOpened(): raise FileNotFoundError(src)
        fps   = cap.get(cv2.CAP_PROP_FPS) or 30
        W     = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        Hv    = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        print(f"\n[Pipeline] {W}×{Hv} @ {fps:.1f}fps  total={total}")
        if dst is None:
            dst = str(self.output_dir / "out.mp4")
        Path(dst).parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(dst, cv2.VideoWriter_fourcc(*"mp4v"), fps/skip, (W, Hv))
        results, fi, proc = [], 0, 0
        while True:
            ret, frame = cap.read()
            if not ret or (max_frames and proc >= max_frames): break
            if fi % skip != 0: fi += 1; continue
            r, trail, player_trails, shot = self.step(frame, fi)
            # Court lines drawn first (background), detections on top
            base = self.court.draw(frame) if self.court else frame
            vis = self.viz.draw(
                base, r,
                trail,
                self.show_zones,
                self._exclusion,
                player_trails,
                shot
            )
            writer.write(vis)
            results.append(r); proc += 1; fi += 1
            if progress_callback is not None:
                progress_callback({
                    "processed_frames": proc,
                    "source_frame_index": fi,
                    "total_frames": total,
                    "current_ms": r.ms,
                    "avg_ms": float(np.mean([x.ms for x in results])) if results else 0.0,
                })
            if proc % 30 == 0:
                avg = np.mean([x.ms for x in results])
                print(f"  frame {fi:5d} | {r.ms:5.1f}ms | avg {avg:.1f}ms "
                      f"({1000/avg:.1f}fps) | "
                      f"players={len(r.players)} ball={'yes' if r.ball else 'no'}")
        cap.release(); writer.release()
        print(f"[Pipeline] done · {proc} frames → {dst}")
        return results, dst

    def live(self, cam=0):
        cap = cv2.VideoCapture(cam); fi = 0
        while True:
            ret, frame = cap.read()
            if not ret: break
            r, trail, player_trails, shot = self.step(frame, fi)
            base = self.court.draw(frame) if self.court else frame
            vis  = self.viz.draw(base, r, trail, self.show_zones, self._exclusion)
            cv2.imshow("Tennis", vis)
            if cv2.waitKey(1) & 0xFF == ord('q'): break
            fi += 1
        cap.release(); cv2.destroyAllWindows()


def build_summary(results: list[FrameResult]) -> dict:
    n = len(results)
    avg = np.mean([r.ms for r in results]) if results else 0
    return {
        "frames": n,
        "frames_2_players": sum(1 for r in results if len(r.players) == 2),
        "frames_ball": sum(1 for r in results if r.ball),
        "ball_det_rate": round(sum(1 for r in results if r.ball) / max(n, 1), 3),
        "avg_ms": round(float(avg), 2),
        "eff_fps": round(float(1000 / avg), 1) if avg else 0,
    }


def make_web_video(source_path: str, output_path: Optional[str] = None) -> Optional[str]:
    src = Path(source_path)
    dst = Path(output_path) if output_path else src.with_name(f"{src.stem}_web.mp4")

    try:
        import imageio_ffmpeg
    except ImportError:
        return None

    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ffmpeg_exe,
        "-y",
        "-i", str(src),
        "-an",
        "-vcodec", "libx264",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(dst),
    ]
    try:
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None
    return str(dst)


def _is_cuda_oom(exc: BaseException) -> bool:
    message = str(exc).lower()
    return (
        "cuda out of memory" in message or
        "outofmemoryerror" in message or
        isinstance(exc, torch.cuda.OutOfMemoryError)
    )


def analyze_video(
    input_path: str,
    output_dir: str = "output",
    output_video_name: str = "out.mp4",
    progress_callback: Optional[Callable[[dict], None]] = None,
    **pipeline_kwargs,
) -> AnalysisArtifacts:
    output_root = Path(output_dir)
    output_root.mkdir(parents=True, exist_ok=True)

    run_max_frames = pipeline_kwargs.pop("max_frames", None)
    run_skip = pipeline_kwargs.pop("skip", 1)

    def run_pipeline(kwargs: dict):
        pipe = Pipeline(output_dir=str(output_root), **kwargs)
        output_video = str(output_root / output_video_name)
        results, output_video = pipe.run(
            input_path,
            output_video,
            max_frames=run_max_frames,
            skip=run_skip,
            progress_callback=progress_callback,
        )
        return pipe, results, output_video

    try:
        pipe, results, output_video = run_pipeline(dict(pipeline_kwargs))
    except Exception as exc:
        requested_device = pipeline_kwargs.get("device", "auto")
        can_retry_cpu = requested_device in ("auto", "cuda")
        if not (can_retry_cpu and _is_cuda_oom(exc)):
            raise
        print("[Pipeline] CUDA out of memory. Retrying analysis on CPU...")
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass
        cpu_kwargs = dict(pipeline_kwargs)
        cpu_kwargs["device"] = "cpu"
        pipe, results, output_video = run_pipeline(cpu_kwargs)

    overlay_image = pipe.save_player_positions_overlay(input_path, interval_sec=2)
    web_video = make_web_video(output_video, output_root / "annotated_web.mp4")
    stroke_report = pipe.save_stroke_report()
    shot_debug_report, shot_debug_summary = pipe.save_shot_debug_report()
    summary = build_summary(results)
    presentation_data = pipe.save_presentation_data(input_path, results, summary)

    return AnalysisArtifacts(
        input_path=input_path,
        output_video=output_video,
        web_video=web_video,
        output_dir=str(output_root),
        overlay_image=overlay_image,
        shot_images=list(pipe.shot_paths),
        summary=summary,
        presentation_data=presentation_data,
        stroke_report=stroke_report,
        shot_debug_report=shot_debug_report,
        shot_debug_summary=shot_debug_summary,
    )


# ─── CLI ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input",          default="0")
    ap.add_argument("--output",         default="output/out.mp4")
    ap.add_argument("--vitpose",        default="usyd-community/vitpose-base-simple")
    ap.add_argument("--device",         default="auto")
    ap.add_argument("--skip",           type=int,   default=1)
    ap.add_argument("--max",            type=int,   default=None)
    ap.add_argument("--person-thr",     type=float, default=0.35)
    ap.add_argument("--ball-thr",       type=float, default=0.30)
    ap.add_argument("--rfdetr-res",     type=int,   default=960)
    ap.add_argument("--top-frac",       type=float, default=0.15)
    ap.add_argument("--bottom-frac",    type=float, default=0.02)
    ap.add_argument("--left-frac",      type=float, default=0.08)
    ap.add_argument("--right-frac",     type=float, default=0.08)
    ap.add_argument("--min-height",     type=float, default=0.0)
    ap.add_argument("--max-ball-diag",  type=float, default=0.05)
    ap.add_argument("--trail-len",      type=int,   default=25)
    ap.add_argument("--show-zones",     action="store_true")
    ap.add_argument("--shot-debug",     action="store_true")
    ap.add_argument("--stroke-classifier", action="store_true",
                    help="Classify detected shots as forehand/backhand/volley using a trained model")
    ap.add_argument("--stroke-model",   default="models/stroke_classifier.joblib")
    ap.add_argument("--no-pose",        action="store_true")
    ap.add_argument("--calibrate",      action="store_true",
                    help="Interactive court calibration on first frame, saves court_calib.json")
    a = ap.parse_args()

    # ── Court calibration mode ────────────────────────────────────────────────
    if a.calibrate:
        from court_projector import CourtProjector

        # 🔥 PUT YOUR POINTS HERE
        pts = [
            (577, 302),  # far-left
            (1334, 302),  # far-right
            (364, 857),  # near-left
            (1565, 857),  # near-right
        ]

        proj = CourtProjector()
        proj.calibrate_from_points(pts)
        proj.save("court_calib.json")

        print("\n✅ Calibration saved using hardcoded points!")
        exit(0)

    # ── Normal pipeline ───────────────────────────────────────────────────────
    pipe = Pipeline(
        vitpose=a.vitpose, device=a.device,
        person_thr=a.person_thr, ball_thr=a.ball_thr,
        run_pose=not a.no_pose, rfdetr_res=a.rfdetr_res,
        top_frac=a.top_frac, bottom_frac=a.bottom_frac,
        left_frac=a.left_frac, right_frac=a.right_frac,
        min_height_frac=a.min_height, max_ball_diag_frac=a.max_ball_diag,
        trail_len=a.trail_len, show_zones=a.show_zones,
        shot_debug=a.shot_debug,
        enable_stroke_classifier=a.stroke_classifier,
        stroke_model_path=a.stroke_model,
    )

    if a.input.isdigit():
        pipe.live(int(a.input))
    else:
        results, _ = pipe.run(a.input, a.output, a.max, a.skip)

        pipe.save_player_positions_overlay(a.input, interval_sec=2)
        pipe.save_stroke_report()
        pipe.save_shot_debug_report()
        print(json.dumps(build_summary(results), indent=2))
