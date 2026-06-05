"""Frame iterators: webcam index, video file, or image folder."""

from __future__ import annotations

from pathlib import Path

import cv2

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv"}


def open_stream(source: str):
    """Yield (frame, ok) where ok is False at end-of-stream."""
    if source.isdigit():
        yield from _capture_loop(cv2.VideoCapture(int(source)))
        return

    p = Path(source)
    if p.is_dir():
        files = sorted(f for f in p.iterdir() if f.suffix.lower() in IMAGE_EXTS)
        for f in files:
            img = cv2.imread(str(f))
            if img is None:
                continue
            yield img
        return

    if p.suffix.lower() in VIDEO_EXTS or p.exists():
        yield from _capture_loop(cv2.VideoCapture(str(p)))
        return

    raise FileNotFoundError(f"Cannot open source: {source}")


def _capture_loop(cap):
    if not cap.isOpened():
        raise RuntimeError("Failed to open capture device")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            yield frame
    finally:
        cap.release()
