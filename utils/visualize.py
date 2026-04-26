"""
Tennis Court Heatmap & Analytics Visualization
"""

import cv2
import numpy as np
from pathlib import Path
from typing import Optional
import json


# ─── Standard tennis court aspect ratio (baseline to baseline) ───────────────
# ITF: 23.77m × 10.97m → aspect ~2.167
COURT_W, COURT_H = 600, 277   # pixels for visualization canvas


def draw_court_background(w: int = COURT_W, h: int = COURT_H) -> np.ndarray:
    """Draw a top-down tennis court diagram."""
    img = np.ones((h, w, 3), dtype=np.uint8) * np.array([34, 139, 34], dtype=np.uint8)

    lw = 2  # line width
    white = (255, 255, 255)

    # Outer boundary
    margin_x, margin_y = 40, 20
    cv2.rectangle(img, (margin_x, margin_y), (w - margin_x, h - margin_y), white, lw)

    # Center line
    cx = w // 2
    cv2.line(img, (cx, margin_y), (cx, h - margin_y), white, lw)

    # Service boxes
    service_y_top = margin_y + int((h - 2*margin_y) * 0.21)
    service_y_bot = h - margin_y - int((h - 2*margin_y) * 0.21)
    service_x_l   = margin_x + (cx - margin_x) // 2
    service_x_r   = cx + (w - margin_x - cx) // 2
    cv2.line(img, (margin_x, service_y_top), (w - margin_x, service_y_top), white, lw)
    cv2.line(img, (margin_x, service_y_bot), (w - margin_x, service_y_bot), white, lw)
    cv2.line(img, (service_x_l, service_y_top), (service_x_l, service_y_bot), white, lw)
    cv2.line(img, (service_x_r, service_y_top), (service_x_r, service_y_bot), white, lw)

    # Net
    cv2.line(img, (margin_x, h//2), (w - margin_x, h//2), (200, 200, 200), 3)

    return img


class HeatmapGenerator:
    """
    Build per-player position heatmaps from position history.
    Maps frame-pixel coordinates → normalized court coordinates.
    """

    def __init__(self, frame_w: int, frame_h: int, court_w: int = COURT_W, court_h: int = COURT_H):
        self.frame_w  = frame_w
        self.frame_h  = frame_h
        self.court_w  = court_w
        self.court_h  = court_h

    def _map_to_court(self, cx: float, cy: float) -> tuple[int, int]:
        """Simple linear mapping: frame pixel → court canvas pixel."""
        x = int((cx / self.frame_w) * self.court_w)
        y = int((cy / self.frame_h) * self.court_h)
        return np.clip(x, 0, self.court_w - 1), np.clip(y, 0, self.court_h - 1)

    def generate(
        self,
        position_history: list[dict],  # list of {"frame", "cx", "cy"}
        color_map: int = cv2.COLORMAP_JET,
        blur_size: int = 31,
    ) -> np.ndarray:
        """
        Returns a colored heatmap image (court_h × court_w × 3).
        """
        accumulator = np.zeros((self.court_h, self.court_w), dtype=np.float32)
        for pt in position_history:
            x, y = self._map_to_court(pt["cx"], pt["cy"])
            accumulator[y, x] += 1.0

        # Smooth
        blurred = cv2.GaussianBlur(accumulator, (blur_size, blur_size), 0)
        if blurred.max() > 0:
            blurred /= blurred.max()

        heatmap_uint8 = (blurred * 255).astype(np.uint8)
        colored = cv2.applyColorMap(heatmap_uint8, color_map)
        return colored

    def overlay_on_court(
        self,
        position_history: list[dict],
        alpha: float = 0.6,
    ) -> np.ndarray:
        court  = draw_court_background(self.court_w, self.court_h)
        heatmap = self.generate(position_history)
        blended = cv2.addWeighted(heatmap, alpha, court, 1 - alpha, 0)
        return blended


class BallTrajectoryPlotter:
    """
    Visualize ball trajectory over the last N frames.
    """

    def __init__(self, trail_length: int = 20):
        self.trail_length = trail_length
        self._history: list[tuple[int, int]] = []

    def update(self, cx: Optional[float], cy: Optional[float]):
        if cx is not None:
            self._history.append((int(cx), int(cy)))
            if len(self._history) > self.trail_length:
                self._history.pop(0)

    def draw(self, frame: np.ndarray) -> np.ndarray:
        """Draw fading trail on frame (in-place)."""
        n = len(self._history)
        for i in range(1, n):
            alpha = i / n
            color = (
                int(0   * alpha),
                int(255 * alpha),
                int(100 * (1 - alpha)),
            )
            thickness = max(1, int(3 * alpha))
            cv2.line(frame, self._history[i-1], self._history[i], color, thickness)
        return frame


class AnalyticsDashboard:
    """
    Render a summary dashboard image from FrameResult analytics.
    """

    @staticmethod
    def render(
        results_json: dict,
        output_path: str = "output/dashboard.png",
        width: int = 800,
        height: int = 400,
    ) -> np.ndarray:
        img = np.ones((height, width, 3), dtype=np.uint8) * 20  # dark background
        font = cv2.FONT_HERSHEY_SIMPLEX

        # Title
        cv2.putText(img, "Tennis Analysis Dashboard", (20, 40),
                    font, 0.9, (200, 200, 50), 2)
        cv2.line(img, (20, 50), (width-20, 50), (80, 80, 80), 1)

        y = 80
        for key, val in results_json.items():
            label = key.replace("_", " ").title()
            text  = f"{label}: {val}"
            cv2.putText(img, text, (30, y), font, 0.55, (180, 220, 180), 1)
            y += 30

        if output_path:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(output_path, img)

        return img
