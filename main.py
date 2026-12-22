from __future__ import annotations

import argparse
import sys
import time
from typing import Optional

import cv2

import config
from cv_module import FacePipeline
from dl_module import EmotionClassifier
from shared.schemas import EmotionPrediction


class EmotionEMASmoother:
    """Exponential Moving Average smoother over per-class emotion probabilities."""

    def __init__(self, alpha: float = config.EMA_ALPHA) -> None:
        self.alpha = float(alpha)
        if not (0.0 < self.alpha <= 1.0):
            raise ValueError(
                f"ema_alpha must be in the range (0.0, 1.0], got {self.alpha}."
            )
        self._state: Optional[dict[str, float]] = None

    @property
    def state(self) -> Optional[dict[str, float]]:
        return dict(self._state) if self._state is not None else None

    def reset(self) -> None:
        """Clear smoothed state (e.g., when no face is detected)."""
        self._state = None

    def update(self, prediction: EmotionPrediction) -> EmotionPrediction:
        """Blend new probabilities into the EMA state and return smoothed prediction."""
        if not prediction.probabilities:
            return prediction

        if self.alpha >= 1.0:
            smoothed = {k: float(v) for k, v in prediction.probabilities.items()}
            self._state = smoothed
            return EmotionPrediction(
                label=prediction.label,
                confidence=float(prediction.confidence),
                probabilities=dict(smoothed),
            )

        if self._state is None or set(self._state.keys()) != set(prediction.probabilities.keys()):
            smoothed = {k: float(v) for k, v in prediction.probabilities.items()}
        else:
            smoothed = {
                k: self.alpha * float(v) + (1.0 - self.alpha) * self._state[k]
                for k, v in prediction.probabilities.items()
            }

        total = sum(smoothed.values())
        if total > 0.0:
            smoothed = {k: v / total for k, v in smoothed.items()}

        self._state = smoothed
        best_label = max(smoothed, key=lambda k: smoothed[k])
        return EmotionPrediction(
            label=best_label,
            confidence=smoothed[best_label],
            probabilities=dict(smoothed),
        )


def draw_hud(frame, fps: float, prediction: Optional[EmotionPrediction] = None) -> None:
    """Draw a clean header overlay showing live FPS and class probabilities."""
    _, w, _ = frame.shape
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 35), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

    fps_text = f"Smart QA System | FPS: {fps:.1f}"
    cv2.putText(
        frame,
        fps_text,
        (10, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )

    if prediction is not None:
        probs = prediction.probabilities
        metrics_text = "  |  ".join(
            f"{name[:3]}: {probs.get(name, 0.0) * 100:.1f}%"
            for name in config.CLASS_NAMES
        )
        text_size = cv2.getTextSize(metrics_text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)[0]
        cv2.putText(
            frame,
            metrics_text,
            (w - text_size[0] - 15, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (200, 200, 200),
            1,
            cv2.LINE_AA,
        )


def draw_face_annotation(
    frame,
    bbox: tuple[int, int, int, int],
    prediction: EmotionPrediction,
    color: tuple[int, int, int],
) -> None:
    """Draw bounding box and emotion banner around a detected face."""
    x, y, w, h = bbox
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

    label = f"{prediction.label} ({prediction.confidence * 100:.1f}%)"
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.65
    thickness = 2
    (text_w, text_h), _ = cv2.getTextSize(label, font, font_scale, thickness)

    banner_y1 = max(0, y - text_h - 10)
    banner_y2 = y
    cv2.rectangle(frame, (x, banner_y1), (x + text_w + 10, banner_y2), color, -1)

    text_color = (0, 0, 0) if prediction.label in ("Positive", "Neutral") else (255, 255, 255)
    cv2.putText(
        frame,
        label,
        (x + 5, max(text_h + 2, y - 5)),
        font,
        font_scale,
        text_color,
        thickness,
        cv2.LINE_AA,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Smart QA System for Customer Service - Live Emotion Inference"
    )
    parser.add_argument("--camera-id", type=int, default=config.CAMERA_INDEX, help="Webcam device index")
    parser.add_argument("--width", type=int, default=config.CAMERA_WIDTH, help="Webcam capture width")
    parser.add_argument("--height", type=int, default=config.CAMERA_HEIGHT, help="Webcam capture height")
    parser.add_argument("--detector", type=str, default=config.DETECTOR_TYPE, help="Face detector backend ('mediapipe' or 'yolo')")
    parser.add_argument("--confidence", type=float, default=config.DETECTION_CONFIDENCE, help="Face detection confidence threshold")
    parser.add_argument("--padding", type=float, default=config.BBOX_PADDING, help="Fractional bounding-box padding")
    parser.add_argument(
        "--clahe",
        action=argparse.BooleanOptionalAction,
        default=config.USE_CLAHE,
        help="Enable or disable CLAHE enhancement on cropped face ROIs",
    )
    parser.add_argument("--arch", type=str, default=config.MODEL_ARCH, help="Model architecture fallback for legacy checkpoints")
    parser.add_argument("--checkpoint", type=str, default=config.CHECKPOINT_PATH, help="Model weights checkpoint path")
    parser.add_argument("--device", type=str, default=config.DEVICE, help="Compute device ('cuda' or 'cpu')")
    parser.add_argument("--temperature", type=float, default=config.TEMPERATURE, help="Softmax temperature scaling factor")
    parser.add_argument(
        "--tta",
        action=argparse.BooleanOptionalAction,
        default=config.USE_TTA,
        help="Enable or disable horizontal-flip test-time augmentation (TTA)",
    )
    parser.add_argument(
        "--ema-alpha",
        type=float,
        default=config.EMA_ALPHA,
        help="EMA smoothing factor for emotion probabilities in (0, 1] (1.0 disables smoothing)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ema_smoother = EmotionEMASmoother(alpha=args.ema_alpha)

    print("=" * 60)
    print(" Smart QA System for Customer Service - Real-time Emotion Inference")
    print("=" * 60)

    print(f"[Pipeline] Initializing FacePipeline (detector={args.detector})...")
    face_pipeline = FacePipeline(
        detector_type=args.detector,
        min_detection_confidence=args.confidence,
        padding=args.padding,
        use_clahe=args.clahe,
        clahe_clip_limit=config.CLAHE_CLIP_LIMIT,
        clahe_tile_grid_size=config.CLAHE_TILE_GRID_SIZE,
    )

    print(f"[Pipeline] Initializing EmotionClassifier (checkpoint={args.checkpoint})...")
    emotion_classifier = EmotionClassifier(
        checkpoint_path=args.checkpoint,
        arch=args.arch,
        device=args.device,
        temperature=args.temperature,
        use_tta=args.tta,
    )

    print(f"[Pipeline] Opening Video Capture (Device {args.camera_id})...")
    cap = cv2.VideoCapture(args.camera_id)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    if not cap.isOpened():
        print(f"[Error] Could not open video device (ID: {args.camera_id}).")
        face_pipeline.close()
        sys.exit(1)

    window_name = "Smart QA System - Customer Service Emotion Monitor"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    print("\n[Pipeline] Video stream started successfully.")
    print("Press 'q' or 'ESC' to exit the application.\n")

    prev_time = time.time()

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("[Warning] Failed to grab frame from video device.")
                break

            curr_time = time.time()
            fps = 1.0 / (curr_time - prev_time) if (curr_time - prev_time) > 0 else 30.0
            prev_time = curr_time

            detections = face_pipeline.process(frame)

            primary_prediction: Optional[EmotionPrediction] = None
            if not detections:
                ema_smoother.reset()
            else:
                primary_idx = max(
                    range(len(detections)),
                    key=lambda idx: detections[idx].bbox[2] * detections[idx].bbox[3],
                )
                for idx, det in enumerate(detections):
                    prediction = emotion_classifier.predict(det.crop_rgb)
                    if idx == primary_idx:
                        prediction = ema_smoother.update(prediction)
                        primary_prediction = prediction
                    color = config.EMOTION_COLORS_BGR.get(prediction.label, (255, 255, 255))
                    draw_face_annotation(frame, det.bbox, prediction, color)

            draw_hud(frame, fps, primary_prediction)
            cv2.imshow(window_name, frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                print("[Pipeline] Exit requested by user.")
                break

    except KeyboardInterrupt:
        print("\n[Pipeline] Interrupted by user.")
    except Exception as exc:
        print(f"[Pipeline] Unexpected error occurred: {exc}")
    finally:
        print("[Pipeline] Releasing resources...")
        cap.release()
        cv2.destroyAllWindows()
        face_pipeline.close()
        print("[Pipeline] Shutdown complete.")


if __name__ == "__main__":
    main()
