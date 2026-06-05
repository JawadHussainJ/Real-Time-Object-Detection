"""Draw detection / track boxes and FPS overlay."""

from __future__ import annotations

import colorsys

import cv2
import numpy as np


def _color_for(key: str) -> tuple[int, int, int]:
    h = (hash(key) % 360) / 360.0
    r, g, b = colorsys.hsv_to_rgb(h, 0.7, 0.95)
    return int(b * 255), int(g * 255), int(r * 255)  # OpenCV BGR


def draw_tracks(frame: np.ndarray, tracks, fps: float | None = None) -> np.ndarray:
    out = frame.copy()
    for tr in tracks:
        x1, y1, x2, y2 = tr.box
        color = _color_for(tr.cls_name)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        label = f"{tr.cls_name} #{tr.track_id} {tr.confidence:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(out, (x1, y1 - th - 6), (x1 + tw + 6, y1), color, -1)
        cv2.putText(out, label, (x1 + 3, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

    if fps is not None:
        text = f"FPS: {fps:5.1f}"
        cv2.putText(out, text, (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)
    return out


def draw_detections(frame, detections, fps: float | None = None):
    """Same renderer for the no-track case."""
    pseudo = [
        type("D", (), {
            "box": d.box, "cls_name": d.cls_name,
            "confidence": d.confidence, "track_id": 0,
        })()
        for d in detections
    ]
    return draw_tracks(frame, pseudo, fps=fps)
