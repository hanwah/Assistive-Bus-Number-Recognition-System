import argparse
import os
import re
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
CONF_THRESHOLD = 0.9        # Preferred YOLO confidence for detections
CONF_FALLBACK = 0.5         # If nothing clears CONF_THRESHOLD, take the single
                            # best detection above this (night shots, glare)
OCR_MIN_CONF = 0.2          # Minimum EasyOCR confidence to consider a token
OCR_EARLY_EXIT_CONF = 0.85  # Stop trying more preprocessing variants once a
                            # pattern-matching read reaches this confidence
OCR_TARGET_WIDTH = 320      # Crops are upscaled to at least this width

# Restrict EasyOCR to characters that can appear on a route panel.
# This alone removes a large class of misreads (punctuation, lowercase).
OCR_ALLOWLIST = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"

# Valid bus route number shapes: 106, 97E, NR7, CT18, 2N ...
BUS_NUMBER_RE = re.compile(r"^(?:[A-Z]{1,2}\d{1,3}|\d{1,3})[A-Z]{0,2}$")

# Common OCR letter→digit confusions on LED/dot-matrix panels.
# Applied only when the corrected token becomes a valid route number.
LETTER_TO_DIGIT = {
    "O": "0", "D": "0", "Q": "0",
    "I": "1", "L": "1",
    "Z": "2", "S": "5", "B": "8", "G": "6",
}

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


def _normalize_token(text: str) -> str:
    """
    Clean an OCR token and repair common letter/digit confusions.

    If the raw token is already a valid route number it is kept as-is
    (so genuine letters like the 'E' in '97E' survive). Otherwise letters
    are mapped through LETTER_TO_DIGIT and the corrected form is used
    only if it becomes a valid route number (e.g. 'IO6' → '106').
    """
    text = re.sub(r"\s+", "", text).upper()
    if not text:
        return ""
    # If the token already contains a digit, letters like O/I/S/B next to it
    # are far more likely misread digits than genuine route letters — try the
    # correction first ('IO6' → '106'). Pure-letter tokens are left alone so
    # destination words ('TOA') aren't turned into fake route numbers.
    if any(ch.isdigit() for ch in text):
        corrected = "".join(LETTER_TO_DIGIT.get(ch, ch) for ch in text)
        if BUS_NUMBER_RE.match(corrected):
            return corrected
    if BUS_NUMBER_RE.match(text):
        return text
    return text


def _preprocess_variants(roi: np.ndarray) -> List[np.ndarray]:
    """
    Build several preprocessed versions of the panel crop. LED/dot-matrix
    panels read very differently depending on polarity and binarization,
    so we try each and let the candidates vote.
    """
    h, w = roi.shape[:2]
    if w < OCR_TARGET_WIDTH:
        scale = int(np.ceil(OCR_TARGET_WIDTH / w))
        roi = cv2.resize(roi, (w * scale, h * scale), interpolation=cv2.INTER_CUBIC)

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 4)).apply(gray)

    # Otsu binarization with a morphological close to bridge the gaps
    # between individual LED dots so digits form solid strokes.
    _, otsu = cv2.threshold(clahe, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    closed = cv2.morphologyEx(otsu, cv2.MORPH_CLOSE, kernel)

    return [
        cv2.cvtColor(clahe, cv2.COLOR_GRAY2BGR),                    # contrast-boosted
        cv2.cvtColor(closed, cv2.COLOR_GRAY2BGR),                   # binary, dots bridged
        cv2.cvtColor(cv2.bitwise_not(closed), cv2.COLOR_GRAY2BGR),  # inverted polarity
    ]


def read_panel_text(
    roi: np.ndarray,
    reader: easyocr.Reader,
) -> Optional[str]:
    """
    Run EasyOCR on the cropped bus panel and return the bus number.

    Strategy:
      1. OCR several preprocessing variants of the crop (contrast-boosted,
         binarized, inverted) with a route-panel character allowlist.
      2. Merge adjacent numeric fragments ('10' + '6' → '106') and repair
         letter/digit confusions ('IO6' → '106').
      3. Score every candidate by confidence × relative size, doubled if it
         matches a valid route-number pattern; identical reads from
         different variants vote by accumulating score.
      4. Stop early once a pattern-matching read is confident enough.
    """
    if roi is None or roi.size == 0 or roi.shape[0] == 0 or roi.shape[1] == 0:
        return None

    try:
        # text -> [total_score, best_confidence, matches_pattern]
        candidates = {}

        for variant in _preprocess_variants(roi):
            results = reader.readtext(variant, detail=1, allowlist=OCR_ALLOWLIST)
            results = [r for r in results if r[2] >= OCR_MIN_CONF and r[1].strip()]
            if not results:
                continue

            results = _merge_adjacent_numeric(results)
            max_area = max(_bbox_area(r[0]) for r in results) or 1.0

            for bbox, text, conf in results:
                text = _normalize_token(text)
                # Route numbers are short; long strings are destination text
                if not text or len(text) > 4:
                    continue
                is_route = bool(BUS_NUMBER_RE.match(text))
                # Bigger text on the panel is more likely the route number
                score = conf * (0.5 + 0.5 * _bbox_area(bbox) / max_area)
                if is_route:
                    score *= 2.0
                entry = candidates.setdefault(text, [0.0, 0.0, is_route])
                entry[0] += score
                entry[1] = max(entry[1], conf)

            # Early exit: a confident, valid route number ends the search
            if any(m and c >= OCR_EARLY_EXIT_CONF for _, c, m in candidates.values()):
                break

        if not candidates:
            return None

        # Prefer valid route numbers; among those, highest accumulated score
        route_hits = {t: v for t, v in candidates.items() if v[2]}
        pool = route_hits if route_hits else candidates
        text = max(pool, key=lambda t: pool[t][0])
        confidence = pool[text][1]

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
    yolo.conf = CONF_FALLBACK
    results = yolo(img_rgb)

    # results.xyxy[0] — tensor columns: x1 y1 x2 y2 conf cls
    detections = results.xyxy[0].cpu().numpy()

    # Prefer high-confidence detections; if there are none (dark scenes,
    # small/glowing panels), fall back to the single best detection so the
    # OCR stage still gets a chance instead of the bus going undetected.
    strong = detections[detections[:, 4] >= CONF_THRESHOLD]
    if len(strong) > 0:
        detections = strong
    elif len(detections) > 0:
        detections = detections[detections[:, 4].argmax()][None, :]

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
