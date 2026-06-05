"""Defaults — every value is overridable via CLI flags."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_NAME = "yolov8n.pt"
CONFIDENCE = 0.35
IOU_THRESHOLD = 0.45
IMG_SIZE = 640
DEVICE = "auto"  # "cpu", "cuda", "mps", or "auto"

TRACK_IOU = 0.35
TRACK_MAX_AGE = 30
