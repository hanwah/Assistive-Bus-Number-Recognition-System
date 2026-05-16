"""
Diagnostic script — run this on any bus image to see:
  1. What YOLO detects (at various confidence levels)
  2. What EasyOCR reads from the full image
  3. Saves a debug image with ALL detections drawn

Usage:
    python src/diagnose.py --input path\to\bus.jpg
"""

import argparse
import os
import sys
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
sys.path.insert(0, str(Path(__file__).parent))

import cv2
import numpy as np
import torch
import easyocr

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Path to bus image")
    args = parser.parse_args()

    img_path = Path(args.input)
    if not img_path.exists():
        print(f"File not found: {img_path}")
        sys.exit(1)

    image = cv2.imread(str(img_path))
    if image is None:
        print(f"Could not read image: {img_path}")
        sys.exit(1)

    image = cv2.resize(image, (800, 600))
    H, W = image.shape[:2]

    # -------------------------------------------------------------------------
    print("\n=== Loading models ===")
    yolo = torch.hub.load(
        "ultralytics/yolov5", "custom",
        path=str(MODELS_DIR / "best.pt"),
        force_reload=False, verbose=False, trust_repo=True,
    )
    yolo.eval()
    print(f"YOLO classes: {yolo.names}")

    print("Loading EasyOCR...")
    ocr = easyocr.Reader(["en"], gpu=False, verbose=False)
    print("Done.\n")

    # -------------------------------------------------------------------------
    print("=== YOLO detections (confidence >= 0.01) ===")
    img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    yolo.conf = 0.01   # very low — show everything
    results = yolo(img_rgb)
    detections = results.xyxy[0].cpu().numpy()

    debug = image.copy()

    if len(detections) == 0:
        print("  No detections at all — YOLO sees nothing in this image.")
        print("  The bus panel style may not match the training data.")
    else:
        for det in detections:
            x1, y1, x2, y2, conf, cls = det
            x1,y1,x2,y2 = int(x1),int(y1),int(x2),int(y2)
            label = f"{results.names[int(cls)]} {conf:.0%}"
            color = (0,255,0) if conf >= 0.3 else (0,165,255)  # green=pass, orange=below threshold
            cv2.rectangle(debug, (x1,y1), (x2,y2), color, 2)
            cv2.putText(debug, label, (x1, max(0,y1-6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            print(f"  [{results.names[int(cls)]}]  conf={conf:.1%}  box=({x1},{y1},{x2},{y2})"
                  f"  {'KEPT' if conf>=0.3 else 'filtered out (below 0.3 threshold)'}")

    # -------------------------------------------------------------------------
    print("\n=== EasyOCR on full image ===")
    ocr_results = ocr.readtext(image, detail=1)
    if not ocr_results:
        print("  EasyOCR found no text in the image.")
    else:
        for bbox, text, conf in ocr_results:
            print(f"  '{text}'  conf={conf:.1%}")

    # -------------------------------------------------------------------------
    out_path = img_path.with_name(img_path.stem + "_debug.jpg")
    cv2.imwrite(str(out_path), debug)
    print(f"\nDebug image saved to: {out_path}")
    os.startfile(str(out_path))
    print("Legend: GREEN box = kept (conf>=30%)   ORANGE box = detected but filtered out")


if __name__ == "__main__":
    main()
