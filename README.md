# Bus Number Detection System

An intelligent computer vision system that detects public buses in real time and automatically reads their route numbers — no fixed class list, no manual updates required.

---

## Overview

This project began as a polytechnic final project centred on bus route classification using a fixed MobileNetV2 classifier trained on a small set of predefined classes. While the original approach worked within a controlled scope, it had a fundamental limitation: adding a new bus route required retraining the entire model.

This version rebuilds the system from the ground up, replacing the hardcoded classifier with an OCR-based recognition engine. The result is a production-ready pipeline that generalises to any bus route number without retraining.

---

## How It Works

```
Input (Webcam / Image / Video)
        │
        ▼
  YOLOv5 Detection
  Locates the bus destination panel
  in the frame with >90% confidence
        │
        ▼
  Region Crop
  Extracts the panel area precisely
        │
        ▼
  EasyOCR Recognition
  Reads the route number directly
  from the cropped panel image
        │
        ▼
  Annotated Output
  Bounding box + route number
  overlaid on the original frame
```

---

## Key Improvements Over the Original

| | Original (Polytechnic Project) | Current System |
|---|---|---|
| Detection model | YOLOv4-tiny (Darknet) | YOLOv5 (PyTorch) |
| Number recognition | MobileNetV2 classifier | EasyOCR |
| Supported bus routes | 6 hardcoded classes | Any route number |
| Adding a new route | Requires model retraining | Works out of the box |
| Framework | OpenCV DNN + TensorFlow | PyTorch + EasyOCR |

---

## Features

- **Real-time detection** via webcam feed
- **Image processing** — annotates and saves a result image
- **Video processing** — processes frame-by-frame, writes annotated output file
- **High-precision filtering** — only draws detections above 90% YOLO confidence, eliminating false positives
- **Intelligent number extraction** — merges adjacent OCR fragments (e.g. `10` + `6` → `106`) and prioritises the largest numeric text in the panel
- **Robust preprocessing** — contrast enhancement (CLAHE) and upscaling applied to crops before OCR for improved accuracy on LED displays
- **Graceful degradation** — handles missing GUI environments, falls back to saving annotated files and opening them in the system viewer

---

## Technology Stack

| Component | Technology |
|---|---|
| Language | Python 3.10+ |
| Object Detection | YOLOv5 (via `torch.hub`) |
| OCR Engine | EasyOCR |
| Image Processing | OpenCV |
| Deep Learning Runtime | PyTorch |

---

## Project Structure

```
Bus-Classification/
├── models/
│   └── best.pt          # YOLOv5 custom weights (bus panel detector)
├── src/
│   ├── main.py          # Main detection and OCR pipeline
│   └── diagnose.py      # Diagnostic tool for debugging detections
└── README.md
```

> **Note:** Model weights (`best.pt`) are not included in this repository due to file size. The YOLOv5 model was trained on a custom dataset of Singapore bus destination panels.

---

## Installation

```bash
pip install torch torchvision easyocr opencv-python tqdm pandas PyYAML
```

---

## Usage

**Webcam — real-time detection:**
```bash
python src/main.py --source webcam
```

**Image file:**
```bash
python src/main.py --source image --input path/to/bus.jpg
```

**Video file:**
```bash
python src/main.py --source video --input path/to/footage.mp4
```

**Save output to a specific path:**
```bash
python src/main.py --source video --input footage.mp4 --output result.mp4
```

**Headless / batch mode (no preview window):**
```bash
python src/main.py --source video --input footage.mp4 --no-display
```

---

## Potential Applications

- **Transit authority monitoring** — automated logging of bus routes at stops or depots
- **Accessibility tools** — assistive technology for visually impaired commuters identifying approaching buses
- **Smart city infrastructure** — integration with bus stop displays or passenger information systems
- **Fleet management** — automated vehicle identification without relying on GPS or transponder data

---

## Acknowledgements

- YOLOv5 bus panel detection model: [crushedmonster/Detection_of_Bus_Number_in_Bus_Panel](https://github.com/crushedmonster/Detection_of_Bus_Number_in_Bus_Panel)
- Built on [Ultralytics YOLOv5](https://github.com/ultralytics/yolov5) and [JaidedAI EasyOCR](https://github.com/JaidedAI/EasyOCR)
