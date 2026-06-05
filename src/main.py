"""CLI entry point — orchestrates detector, tracker, visualizer, and stream."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2

from . import config
from .detector import Detector
from .stream import open_stream
from .tracker import IOUTracker
from .visualizer import draw_detections, draw_tracks


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Real-time object detection (YOLOv8 + OpenCV).")
    p.add_argument("--source", default="0",
                   help="Webcam index (0), video file, or image directory")
    p.add_argument("--model", default=config.MODEL_NAME)
    p.add_argument("--conf", type=float, default=config.CONFIDENCE)
    p.add_argument("--iou", type=float, default=config.IOU_THRESHOLD)
    p.add_argument("--imgsz", type=int, default=config.IMG_SIZE)
    p.add_argument("--device", default=config.DEVICE,
                   choices=["auto", "cpu", "cuda", "mps"])
    p.add_argument("--classes", default=None,
                   help="Comma-separated whitelist of class names, e.g. 'person,car'")
    p.add_argument("--no-track", dest="track", action="store_false")
    p.add_argument("--no-display", dest="display", action="store_false")
    p.add_argument("--save", default=None,
                   help="Path to write annotated MP4 (e.g. outputs/run.mp4)")
    p.add_argument("--log", default=None,
                   help="Path to write JSONL detection log")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    class_filter = {c.strip() for c in args.classes.split(",")} if args.classes else None

    detector = Detector(
        model_name=args.model,
        confidence=args.conf,
        iou=args.iou,
        imgsz=args.imgsz,
        device=args.device,
        class_filter=class_filter,
    )
    tracker = IOUTracker() if args.track else None

    writer = None
    log_fp = open(args.log, "w", encoding="utf-8") if args.log else None
    fps, t_prev = 0.0, time.perf_counter()
    alpha = 0.9  # smoothing

    try:
        for frame_idx, frame in enumerate(open_stream(args.source)):
            detections = detector.predict(frame)
            if tracker is not None:
                tracks = tracker.update(detections)
                annotated = draw_tracks(frame, tracks, fps=fps)
                payload = [{
                    "id": t.track_id, "cls": t.cls_name,
                    "conf": round(t.confidence, 3), "box": t.box,
                } for t in tracks]
            else:
                annotated = draw_detections(frame, detections, fps=fps)
                payload = [{
                    "cls": d.cls_name,
                    "conf": round(d.confidence, 3), "box": d.box,
                } for d in detections]

            if args.save:
                if writer is None:
                    Path(args.save).parent.mkdir(parents=True, exist_ok=True)
                    h, w = annotated.shape[:2]
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(args.save, fourcc, 25, (w, h))
                writer.write(annotated)

            if log_fp:
                log_fp.write(json.dumps({"frame": frame_idx, "objects": payload}) + "\n")

            if args.display:
                cv2.imshow("Real-Time Object Detection", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            t_now = time.perf_counter()
            inst = 1.0 / max(t_now - t_prev, 1e-6)
            fps = alpha * fps + (1 - alpha) * inst if frame_idx else inst
            t_prev = t_now
    finally:
        if writer is not None:
            writer.release()
        if log_fp is not None:
            log_fp.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
