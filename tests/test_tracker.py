"""Tracker unit tests — pure Python, no GPU or weights needed."""

from dataclasses import dataclass

from src.tracker import IOUTracker, iou


@dataclass
class FakeDet:
    box: tuple
    cls_name: str
    confidence: float


def test_iou_overlap():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    assert 0.0 < iou((0, 0, 10, 10), (5, 5, 15, 15)) < 1.0


def test_tracker_assigns_persistent_id():
    t = IOUTracker(iou_threshold=0.3, max_age=5)

    tracks1 = t.update([FakeDet((10, 10, 50, 50), "person", 0.9)])
    assert len(tracks1) == 1
    id_first = tracks1[0].track_id

    tracks2 = t.update([FakeDet((12, 12, 52, 52), "person", 0.91)])
    assert len(tracks2) == 1
    assert tracks2[0].track_id == id_first


def test_tracker_drops_track_after_max_age():
    t = IOUTracker(iou_threshold=0.3, max_age=2)
    t.update([FakeDet((0, 0, 10, 10), "cat", 0.8)])
    for _ in range(5):
        t.update([])
    assert t.update([]) == []


def test_tracker_different_class_creates_new_id():
    t = IOUTracker(iou_threshold=0.1, max_age=5)
    t.update([FakeDet((0, 0, 10, 10), "person", 0.9)])
    out = t.update([FakeDet((0, 0, 10, 10), "dog", 0.9)])
    classes = {tr.cls_name for tr in out}
    assert "dog" in classes
