"""Thin YOLOv8 wrapper returning (box, cls_name, conf) tuples."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import config


@dataclass
class Detection:
    box: tuple[int, int, int, int]  # x1, y1, x2, y2
    cls_id: int
    cls_name: str
    confidence: float


class Detector:
    def __init__(
        self,
        model_name: str = config.MODEL_NAME,
        confidence: float = config.CONFIDENCE,
        iou: float = config.IOU_THRESHOLD,
        imgsz: int = config.IMG_SIZE,
        device: str = config.DEVICE,
        class_filter: set[str] | None = None,
    ):
        # Lazy import keeps test suite light (no torch needed for tracker tests).
        from ultralytics import YOLO

        self._model = YOLO(model_name)
        self._confidence = confidence
        self._iou = iou
        self._imgsz = imgsz
        self._device = None if device == "auto" else device
        self._class_filter = {c.lower() for c in class_filter} if class_filter else None

    @property
    def names(self) -> dict[int, str]:
        return self._model.model.names if hasattr(self._model, "model") else self._model.names

    def predict(self, frame: np.ndarray) -> list[Detection]:
        results = self._model.predict(
            source=frame,
            conf=self._confidence,
            iou=self._iou,
            imgsz=self._imgsz,
            device=self._device,
            verbose=False,
        )
        detections: list[Detection] = []
        if not results:
            return detections
        r = results[0]
        if r.boxes is None or len(r.boxes) == 0:
            return detections

        names = self.names
        for box, cls, conf in zip(
            r.boxes.xyxy.cpu().numpy().astype(int),
            r.boxes.cls.cpu().numpy().astype(int),
            r.boxes.conf.cpu().numpy().astype(float),
        ):
            cls_name = names.get(int(cls), str(int(cls)))
            if self._class_filter and cls_name.lower() not in self._class_filter:
                continue
            x1, y1, x2, y2 = map(int, box.tolist())
            detections.append(Detection((x1, y1, x2, y2), int(cls), cls_name, float(conf)))
        return detections
