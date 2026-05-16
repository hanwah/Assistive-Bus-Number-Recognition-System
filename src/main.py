import argparse
import os
import sys
import warnings
from pathlib import Path
from typing import List, Optional, Tuple  # noqa: UP035

warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import cv2
import numpy as np
import torch
import easyocr

# Detect at startup whether cv2.imshow is usable on this system
def _check_gui() -> bool:
    try:
        test = np.zeros((2, 2, 3), dtype=np.uint8)
        cv2.imshow("__gui_test__", test)
        cv2.waitKey(1)
        cv2.destroyWindow("__gui_test__")
        return True
    except cv2.error:
        return False

_GUI_AVAILABLE = _check_gui()

# =============================================================================
# PATHS
# =============================================================================
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"

YOLO_WEIGHTS = MODELS_DIR / "best.pt"   # YOLOv5 custom weights

# =============================================================================
# CONSTANTS
# =============================================================================
DISPLAY_SIZE = (800, 600)   # Resolution used for display and video output
CONF_THRESHOLD = 0.9        # Minimum YOLO confidence to keep a detection
OCR_MIN_CONF = 0.2          # Minimum EasyOCR confidence to display a result

BBOX_COLOR = (255, 0, 255)  # Magenta bounding boxes
TEXT_COLOR = (255, 0, 255)

# =============================================================================
# MODEL LOADING
# =============================================================================

def load_yolo(weights_path: Path):
    """
    Load a YOLOv5 model saved with the original ultralytics/yolov5 repo.
    Uses torch.hub so the original model code is fetched automatically.
    """
    if not weights_path.exists():
        raise FileNotFoundError(
            f"YOLOv5 weights not found: {weights_path}\n"
            "Copy best.pt into the models/ folder."
        )
    model = torch.hub.load(
        "ultralytics/yolov5",
        "custom",
        path=str(weights_path),
        force_reload=False,
        verbose=False,
        trust_repo=True,
    )
    model.eval()
    print(f"YOLOv5 loaded — classes: {model.names}")
    return model


def load_ocr() -> easyocr.Reader:
    """
    Initialise EasyOCR for English text.
    Model weights (~100 MB) are downloaded automatically on first run
    and cached in ~/.EasyOCR/.
    """
    print("Loading EasyOCR (first run downloads models ~100 MB)...")
    reader = easyocr.Reader(["en"], gpu=False, verbose=False)
    print("EasyOCR ready.")
    return reader


def load_models():
    """Load YOLO and EasyOCR, return (yolo, ocr_reader)."""
    print("Loading YOLOv5 model...")
    yolo = load_yolo(YOLO_WEIGHTS)

    print()
    ocr = load_ocr()

    print("\nAll models ready.\n")
    return yolo, ocr


# =============================================================================
# INFERENCE HELPERS
# =============================================================================

def _bbox_area(bbox) -> float:
    """Return pixel area of an EasyOCR bounding box (list of 4 corner points)."""
    xs = [p[0] for p in bbox]
    ys = [p[1] for p in bbox]
    return (max(xs) - min(xs)) * (max(ys) - min(ys))


def _bbox_right(bbox) -> float:
    return max(p[0] for p in bbox)


def _bbox_left(bbox) -> float:
    return min(p[0] for p in bbox)


def _bbox_top(bbox) -> float:
    return min(p[1] for p in bbox)


def _merge_adjacent_numeric(results, gap_threshold: float = 30.0) -> list:
    """
    Merge OCR tokens that are numeric and sit close to each other on the
    same horizontal line — e.g. ['10', '6'] → ['106'].

    gap_threshold: max pixel gap between right edge of one token and left
                   edge of the next to be considered adjacent.
    """
    # Only consider numeric-looking tokens
    numeric = [
        r for r in results
        if r[1].strip() and sum(ch.isdigit() for ch in r[1]) >= len(r[1].strip()) * 0.5
    ]

    if not numeric:
        return results

    # Sort left-to-right by the left edge of the bounding box
    numeric.sort(key=lambda r: _bbox_left(r[0]))

    merged = []
    current_bbox, current_text, current_conf = numeric[0]

    for bbox, text, conf in numeric[1:]:
        gap = _bbox_left(bbox) - _bbox_right(current_bbox)
        # Vertically aligned (same row) and horizontally close
        same_row = abs(_bbox_top(bbox) - _bbox_top(current_bbox)) < 20
        if gap <= gap_threshold and same_row:
            # Merge: concatenate text, keep min confidence, extend bbox
            current_text = current_text.strip() + text.strip()
            current_conf = min(current_conf, conf)
            # Extend bounding box to cover both tokens
            all_pts = current_bbox + bbox
            xs = [p[0] for p in all_pts]
            ys = [p[1] for p in all_pts]
            current_bbox = [
                [min(xs), min(ys)], [max(xs), min(ys)],
                [max(xs), max(ys)], [min(xs), max(ys)],
            ]
        else:
            merged.append((current_bbox, current_text, current_conf))
            current_bbox, current_text, current_conf = bbox, text, conf

    merged.append((current_bbox, current_text, current_conf))
    return merged


def read_panel_text(
    roi: np.ndarray,
    reader: easyocr.Reader,
) -> Optional[str]:
    """
    Run EasyOCR on the cropped bus panel and return the bus number.

    Strategy:
      1. Merge adjacent numeric tokens (e.g. '10' + '6' → '106').
      2. Prefer short numeric/alphanumeric tokens (1–4 chars).
      3. Among candidates pick the visually largest (biggest bbox area).
      4. Fall back to highest-confidence result if no numeric token found.
    """
    if roi is None or roi.size == 0 or roi.shape[0] == 0 or roi.shape[1] == 0:
        return None

    try:
        # Upscale small crops and boost contrast — helps OCR on LED panels
        h, w = roi.shape[:2]
        if w < 200:
            roi = cv2.resize(roi, (w * 3, h * 3), interpolation=cv2.INTER_CUBIC)

        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 4))
        gray = clahe.apply(gray)
        roi = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

        results = reader.readtext(roi, detail=1)

        if not results:
            return None

        # Filter to confident results only
        results = [r for r in results if r[2] >= OCR_MIN_CONF and r[1].strip()]
        if not results:
            return None

        # Merge numeric fragments that belong to the same number
        results = _merge_adjacent_numeric(results)

        # Prefer short tokens that are mostly digits (bus number pattern)
        numeric = [
            r for r in results
            if len(r[1].strip()) <= 4
            and sum(ch.isdigit() for ch in r[1]) >= len(r[1].strip()) * 0.5
        ]

        pool = numeric if numeric else results

        # Among the pool pick the visually largest text (biggest bbox area)
        best = max(pool, key=lambda r: _bbox_area(r[0]))
        text, confidence = best[1].strip().upper(), best[2]

        return f"{text} ({int(confidence * 100)}%)"

    except Exception:
        return None


def safe_imshow(title: str, image: np.ndarray) -> None:
    """Show image if GUI is available; silently skip if not."""
    if _GUI_AVAILABLE:
        cv2.imshow(title, image)


def draw_label(
    image: np.ndarray,
    text: str,
    x: int,
    y: int,
    color: Tuple[int, int, int] = TEXT_COLOR,
) -> None:
    """Draw text above the bounding box with a dark background for readability."""
    (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
    top_left = (x, max(0, y - th - baseline - 4))
    bottom_right = (x + tw, max(th, y))
    cv2.rectangle(image, top_left, bottom_right, (0, 0, 0), cv2.FILLED)
    cv2.putText(
        image, text,
        (x, max(th, y - 4)),
        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2,
    )


# =============================================================================
# DETECTION + OCR
# =============================================================================

def detect_and_read(
    image: np.ndarray,
    yolo,
    ocr: easyocr.Reader,
) -> np.ndarray:
    """
    Run YOLOv5 to find bus panel regions, then EasyOCR to read the number
    from each crop. Draws annotated boxes on the image and returns it.
    """
    H, W = image.shape[:2]

    # YOLOv5 expects RGB; OpenCV gives BGR
    img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    yolo.conf = CONF_THRESHOLD
    results = yolo(img_rgb)

    # results.xyxy[0] — tensor columns: x1 y1 x2 y2 conf cls
    detections = results.xyxy[0].cpu().numpy()

    for det in detections:
        x1, y1, x2, y2, conf, class_id = det
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

        # Clamp to image bounds
        x1 = max(0, x1);  y1 = max(0, y1)
        x2 = min(W, x2);  y2 = min(H, y2)

        if x2 <= x1 or y2 <= y1:
            continue

        # Draw bounding box
        cv2.rectangle(image, (x1, y1), (x2, y2), BBOX_COLOR, 2)

        # Crop the panel and run OCR
        roi = image[y1:y2, x1:x2]
        text = read_panel_text(roi, ocr)

        if text:
            label_text = text
        else:
            # Fallback: show YOLO label + detection confidence
            yolo_label = results.names[int(class_id)]
            label_text = f"{yolo_label} ({int(conf * 100)}%)"

        draw_label(image, label_text, x1, y1)

    return image


# =============================================================================
# INPUT MODES
# =============================================================================

def process_frame(
    frame: np.ndarray,
    yolo,
    ocr: easyocr.Reader,
) -> np.ndarray:
    """Resize a frame to DISPLAY_SIZE and run the full detection pipeline."""
    frame = cv2.resize(frame, DISPLAY_SIZE)
    return detect_and_read(frame, yolo, ocr)


def run_webcam(
    yolo,
    ocr: easyocr.Reader,
    camera_index: int = 0,
    display: bool = True,
) -> None:
    """Capture frames from a webcam and run detection in real time."""
    print(f"Opening camera {camera_index}... Press 'q' to quit.")
    if display and not _GUI_AVAILABLE:
        print("Note: GUI not available on this system — running without preview window.")
        display = False

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print(f"Error: Could not open camera {camera_index}.")
        return

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Warning: Failed to grab frame.")
                break

            output = process_frame(frame, yolo, ocr)

            if display:
                safe_imshow("Bus Detection System", output)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("Webcam released.")


def process_image(
    input_path: Path,
    yolo,
    ocr: easyocr.Reader,
    output_path: Optional[Path] = None,
    display: bool = True,
) -> None:
    """Load an image, detect and read, save the result, and optionally display it."""
    image = cv2.imread(str(input_path))
    if image is None:
        raise FileNotFoundError(f"Could not read image: {input_path}")

    output = process_frame(image, yolo, ocr)

    if output_path is None:
        output_path = input_path.with_name(
            f"{input_path.stem}_detected{input_path.suffix}"
        )

    cv2.imwrite(str(output_path), output)
    print(f"Saved result to: {output_path}")

    if display:
        if _GUI_AVAILABLE:
            safe_imshow("Bus Detection System", output)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        else:
            # No GUI — open the saved file in the default Windows viewer
            print("Opening result in default image viewer...")
            os.startfile(str(output_path))


def process_video(
    input_path: Path,
    yolo,
    ocr: easyocr.Reader,
    output_path: Optional[Path] = None,
    display: bool = True,
) -> None:
    """Process a video file frame-by-frame and write the annotated output."""
    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {input_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0

    if output_path is None:
        output_path = input_path.with_name(f"{input_path.stem}_detected.mp4")

    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        DISPLAY_SIZE,
    )

    frame_count = 0
    print(f"Processing: {input_path}")
    if display and not _GUI_AVAILABLE:
        print("Note: GUI not available — processing without preview window.")
        display = False

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            output = process_frame(frame, yolo, ocr)
            writer.write(output)
            frame_count += 1

            if display:
                safe_imshow("Bus Detection System", output)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    print("Stopped early by user.")
                    break
    finally:
        cap.release()
        writer.release()
        cv2.destroyAllWindows()

    print(f"Processed {frame_count} frames. Saved to: {output_path}")


# =============================================================================
# CLI
# =============================================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Bus panel detection (YOLOv5) + number reading (EasyOCR)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--source",
        choices=["webcam", "image", "video"],
        default="webcam",
        help="Input source: webcam | image | video  (default: webcam)",
    )
    parser.add_argument(
        "--input",
        type=str,
        help="Path to input image or video file (required for image/video modes)",
    )
    parser.add_argument(
        "--output",
        type=str,
        help="Path for annotated output file (auto-named if omitted)",
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Camera device index for webcam mode (default: 0)",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Suppress preview windows (headless / batch mode)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    display = not args.no_display

    yolo, ocr = load_models()

    if args.source == "webcam":
        run_webcam(yolo, ocr, camera_index=args.camera, display=display)
        return

    if not args.input:
        print("Error: --input is required when --source is 'image' or 'video'.")
        sys.exit(1)

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Error: Input file not found: {input_path}")
        sys.exit(1)

    output_path = Path(args.output) if args.output else None

    if args.source == "image":
        process_image(input_path, yolo, ocr, output_path, display)
    else:
        process_video(input_path, yolo, ocr, output_path, display)


# =============================================================================
# ENTRY POINT
# =============================================================================
if __name__ == "__main__":
    main()
