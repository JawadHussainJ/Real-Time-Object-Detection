"""Lightweight IOU-based tracker with persistent IDs and a TTL."""

from __future__ import annotations

from dataclasses import dataclass, field

from . import config


Box = tuple[int, int, int, int]


def iou(a: Box, b: Box) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_w = max(0, inter_x2 - inter_x1)
    inter_h = max(0, inter_y2 - inter_y1)
    inter = inter_w * inter_h
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


@dataclass
class Track:
    track_id: int
    box: Box
    cls_name: str
    confidence: float
    age: int = 0
    misses: int = 0


@dataclass
class IOUTracker:
    iou_threshold: float = config.TRACK_IOU
    max_age: int = config.TRACK_MAX_AGE
    _next_id: int = 1
    _tracks: list[Track] = field(default_factory=list)

    def update(self, detections) -> list[Track]:
        matched_track_idx: set[int] = set()
        matched_det_idx: set[int] = set()

        for d_idx, det in enumerate(detections):
            best_iou, best_t = 0.0, -1
            for t_idx, tr in enumerate(self._tracks):
                if t_idx in matched_track_idx or tr.cls_name != det.cls_name:
                    continue
                score = iou(tr.box, det.box)
                if score > best_iou:
                    best_iou, best_t = score, t_idx
            if best_t >= 0 and best_iou >= self.iou_threshold:
                tr = self._tracks[best_t]
                tr.box = det.box
                tr.confidence = det.confidence
                tr.age += 1
                tr.misses = 0
                matched_track_idx.add(best_t)
                matched_det_idx.add(d_idx)

        for d_idx, det in enumerate(detections):
            if d_idx in matched_det_idx:
                continue
            self._tracks.append(Track(
                track_id=self._next_id,
                box=det.box,
                cls_name=det.cls_name,
                confidence=det.confidence,
                age=1,
                misses=0,
            ))
            self._next_id += 1

        survivors: list[Track] = []
        for t_idx, tr in enumerate(self._tracks):
            if t_idx not in matched_track_idx:
                tr.misses += 1
            if tr.misses <= self.max_age:
                survivors.append(tr)
        self._tracks = survivors

        return [tr for tr in self._tracks if tr.misses == 0]
