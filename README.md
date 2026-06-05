# Real-Time Object Detection System

A real-time computer-vision pipeline that detects and tracks objects in live video using **YOLOv8** and **OpenCV**, with dynamic bounding-box visualisation, confidence scoring, FPS overlay, and optional simple IOU-based object tracking.

---

## Table of Contents

1. [Overview](#overview)
2. [Features](#features)
3. [Tech Stack](#tech-stack)
4. [Project Structure](#project-structure)
5. [Installation](#installation)
6. [Usage](#usage)
7. [Architecture](#architecture)
8. [Configuration](#configuration)
9. [Performance Notes](#performance-notes)
10. [Future Improvements](#future-improvements)
11. [License](#license)

---

## Overview

`yolo-stream` is a thin, well-organised wrapper around **Ultralytics YOLOv8** that:

- Reads frames from a **webcam**, **video file**, or **image folder**
- Runs inference at configurable confidence and IOU thresholds
- Draws dynamic bounding boxes with class label + confidence
- Optionally **tracks** detections across frames using IOU matching with persistent IDs
- Renders **live FPS** in the overlay
- Optionally **writes** an annotated MP4 to disk
- Logs detection events as JSONL for downstream analytics

It works with any of the official YOLOv8 weights (`yolov8n.pt`, `yolov8s.pt`, `yolov8m.pt`, ...) or with a custom-trained `best.pt`.

---

## Features

| Feature | Status |
|---|---|
| Live webcam capture | ✅ |
| Video-file inference | ✅ |
| Image-folder batch inference | ✅ |
| IOU-based persistent tracking | ✅ |
| Class filter (whitelist) | ✅ |
| Confidence + FPS overlay | ✅ |
| MP4 export | ✅ |
| JSONL event log | ✅ |
| CLI configuration | ✅ |

---

## Tech Stack

- **Python 3.9+**
- **[Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)**
- **OpenCV** — video I/O, drawing, codec handling
- **NumPy** — array math
- **PyTorch** (installed transitively by Ultralytics)

---

## Project Structure

```
Real-Time-Object-Detection/
├── assets/
│   └── README.md              # Where to place demo videos and screenshots
├── outputs/
│   └── .gitkeep               # Generated MP4 + JSONL land here
├── src/
│   ├── __init__.py
│   ├── config.py              # Default thresholds, paths
│   ├── detector.py            # YOLOv8 wrapper
│   ├── tracker.py             # Lightweight IOU tracker with persistent IDs
│   ├── visualizer.py          # Bounding-box drawing + FPS overlay
│   ├── stream.py              # Webcam / file / folder frame iterators
│   └── main.py                # CLI entry point
├── tests/
│   ├── __init__.py
│   └── test_tracker.py        # Pure-Python unit tests (no GPU)
├── requirements.txt
├── LICENSE
├── .gitignore
└── README.md
```

---

## Installation

```bash
git clone https://github.com/jawadprodev/Real-Time-Object-Detection.git
cd Real-Time-Object-Detection

python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux

pip install -r requirements.txt
```

The first run automatically downloads the pretrained `yolov8n.pt` weights (~6 MB) from the Ultralytics CDN — no manual setup required.

---

## Usage

### Live webcam

```bash
python -m src.main --source 0
```

### Video file

```bash
python -m src.main --source path/to/video.mp4 --save outputs/annotated.mp4
```

### Image folder

```bash
python -m src.main --source path/to/images/ --no-display
```

### Filter to specific classes only

```bash
python -m src.main --source 0 --classes person,car,dog
```

### Adjust thresholds

```bash
python -m src.main --source 0 --conf 0.45 --iou 0.5
```

### Disable tracking

```bash
python -m src.main --source 0 --no-track
```

Press **`q`** in the display window to quit.

---

## Architecture

```
┌────────────────────────────────────────────────────────────┐
│                    CLI (src/main.py)                       │
└────────────────────────────────────────────────────────────┘
                            │
       ┌────────────────────┼────────────────────┐
       ▼                    ▼                    ▼
┌───────────────┐  ┌─────────────────┐  ┌─────────────────┐
│ stream.py     │  │ detector.py     │  │ visualizer.py   │
│ Webcam/File/  │  │ YOLOv8 wrapper  │  │ Boxes + FPS     │
│ Folder iter   │  │ predict()       │  │ overlay         │
└───────────────┘  └─────────────────┘  └─────────────────┘
                            │                    ▲
                            ▼                    │
                  ┌─────────────────┐            │
                  │ tracker.py      │────────────┘
                  │ IOU matcher +   │
                  │ persistent IDs  │
                  └─────────────────┘
```

Per-frame loop:

```
frame = next(stream)
detections = detector.predict(frame)        # [(box, cls, conf), ...]
tracks = tracker.update(detections)         # [(box, cls, conf, id), ...]
annotated = visualizer.draw(frame, tracks)
writer.write(annotated)
display(annotated)
log.write_jsonl(tracks)
```

---

## Configuration

Defaults live in [`src/config.py`](src/config.py) and can be overridden via CLI flags.

| Setting | Default | Purpose |
|---|---|---|
| `MODEL_NAME` | `yolov8n.pt` | Weights file or HuggingFace name |
| `CONFIDENCE` | `0.35` | Minimum detection confidence |
| `IOU_THRESHOLD` | `0.45` | NMS IOU threshold |
| `IMG_SIZE` | `640` | Inference resolution |
| `DEVICE` | `auto` | `cpu`, `cuda`, `mps`, or `auto` |
| `TRACK_IOU` | `0.35` | IOU for cross-frame association |
| `TRACK_MAX_AGE` | `30` | Frames a track survives without a match |

---

## Performance Notes

Approximate FPS on common hardware (yolov8n.pt, 640 px):

| Hardware | FPS |
|---|---|
| CPU (i5-1135G7) | 8–10 |
| CUDA (RTX 3060) | 90–110 |
| Apple Silicon (M1, MPS) | 35–45 |

For CPU-only deployment, drop to `yolov8n.pt` + `--imgsz 416`.

---

## Future Improvements

- Plug in **ByteTrack** or **DeepSORT** for production-grade tracking
- Add **ROI masks** for region-specific counting
- Stream annotated frames over **RTSP / WebRTC**
- Containerise with a CPU and GPU Dockerfile
- Train a **custom domain model** on a small annotated set

---

## License

MIT — see [LICENSE](LICENSE).

---

**Author**: Jawad Hussain · [jawadproftech@gmail.com](mailto:jawadproftech@gmail.com)
