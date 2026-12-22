"""Standalone webcam + face detection test runner (no PyTorch dependency)."""

from __future__ import annotations

import argparse
import sys
import time
import cv2

import config
from cv_module.pipeline import FacePipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m cv_module",
        description="Standalone Computer Vision webcam face detection test (no PyTorch).",
    )
    parser.add_argument("--detector", type=str, default=config.DETECTOR_TYPE)
    parser.add_argument("--camera-id", type=int, default=config.CAMERA_INDEX)
    parser.add_argument("--width", type=int, default=config.CAMERA_WIDTH)
    parser.add_argument("--height", type=int, default=config.CAMERA_HEIGHT)
    parser.add_argument("--confidence", type=float, default=config.DETECTION_CONFIDENCE)
    parser.add_argument("--padding", type=float, default=config.BBOX_PADDING)
    parser.add_argument(
        "--clahe",
        action=argparse.BooleanOptionalAction,
        default=config.USE_CLAHE,
        help="Enable or disable CLAHE preprocessing on detected RGB crops.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    pipeline = FacePipeline(
        detector_type=args.detector,
        min_detection_confidence=args.confidence,
        padding=args.padding,
        use_clahe=args.clahe,
        clahe_clip_limit=config.CLAHE_CLIP_LIMIT,
        clahe_tile_grid_size=config.CLAHE_TILE_GRID_SIZE,
    )

    cap = cv2.VideoCapture(args.camera_id)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    if not cap.isOpened():
        print(f"[cv_module] Could not open camera index {args.camera_id}.")
        pipeline.close()
        sys.exit(1)

    window_name = "cv_module Standalone Face Detection Test"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    print("[cv_module] Running standalone face detection. Press 'q' or 'ESC' to quit.")

    prev_time = time.time()
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("[cv_module] Failed to grab frame.")
                break

            now = time.time()
            fps = 1.0 / (now - prev_time) if (now - prev_time) > 0 else 30.0
            prev_time = now

            detections = pipeline.process(frame)
            for det in detections:
                x, y, w, h = det.bbox
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                label = f"Face ({det.confidence * 100:.1f}%)"
                cv2.putText(
                    frame,
                    label,
                    (x, max(20, y - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2,
                    cv2.LINE_AA,
                )

            cv2.putText(
                frame,
                f"Detector: {args.detector} | Faces: {len(detections)} | FPS: {fps:.1f}",
                (10, 26),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

            cv2.imshow(window_name, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        pipeline.close()


if __name__ == "__main__":
    main()
