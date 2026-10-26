import argparse
import sys
import time
import cv2

from cv_module.face_tracker import FaceTracker
from dl_module.emotion_classifier import EmotionClassifier


def draw_hud(frame, fps: float, probs=None):
    """Draw a clean, professional header overlay showing system metrics."""
    h, w, _ = frame.shape
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 35), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

    fps_text = f"Smart QA System | FPS: {fps:.1f}"
    cv2.putText(frame, fps_text, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)

    if probs:
        metrics_text = f"Neg: {probs['Negative']:.1f}%  |  Neu: {probs['Neutral']:.1f}%  |  Pos: {probs['Positive']:.1f}%"
        text_size = cv2.getTextSize(metrics_text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)[0]
        cv2.putText(
            frame,
            metrics_text,
            (w - text_size[0] - 15, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (200, 200, 200),
            1,
            cv2.LINE_AA
        )


def draw_face_annotation(frame, x: int, y: int, w: int, h: int, emotion: str, probs: dict, color: tuple):
    """Draw an aesthetic bounding box and high-visibility label banner around the detected face."""
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

    label = f"{emotion} ({probs[emotion]:.1f}%)"
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.65
    thickness = 2
    (text_w, text_h), baseline = cv2.getTextSize(label, font, font_scale, thickness)

    banner_y1 = max(0, y - text_h - 10)
    banner_y2 = y
    cv2.rectangle(frame, (x, banner_y1), (x + text_w + 10, banner_y2), color, -1)

    text_color = (0, 0, 0) if emotion in ('Positive', 'Neutral') else (255, 255, 255)
    cv2.putText(
        frame,
        label,
        (x + 5, y - 5),
        font,
        font_scale,
        text_color,
        thickness,
        cv2.LINE_AA
    )


def main():
    parser = argparse.ArgumentParser(description="Smart QA System for Customer Service - Live Emotion Inference")
    parser.add_argument("--camera-id", type=int, default=0, help="Webcam device index (default: 0)")
    parser.add_argument("--width", type=int, default=640, help="Webcam capture width (default: 640)")
    parser.add_argument("--height", type=int, default=480, help="Webcam capture height (default: 480)")
    parser.add_argument("--confidence", type=float, default=0.7, help="MediaPipe face detection confidence (default: 0.7)")
    parser.add_argument("--checkpoint", type=str, default="dl_module/checkpoints/emotion_model.pth", help="Model weights path")
    parser.add_argument("--device", type=str, default=None, help="Device ('cuda' or 'cpu'). Auto-selects if None.")
    parser.add_argument("--temperature", type=float, default=0.5, help="Temperature scaling factor for Softmax (default: 0.5)")
    args = parser.parse_args()

    print("=" * 60)
    print(" Smart QA System for Customer Service - Real-time Emotion Inference")
    print("=" * 60)

    print("[Pipeline] Initializing FaceTracker...")
    face_tracker = FaceTracker(min_detection_confidence=args.confidence)

    print("[Pipeline] Initializing EmotionClassifier...")
    emotion_classifier = EmotionClassifier(
        checkpoint_path=args.checkpoint,
        device=args.device,
        temperature=args.temperature
    )

    print(f"[Pipeline] Opening Video Capture (Device {args.camera_id})...")
    cap = cv2.VideoCapture(args.camera_id)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    if not cap.isOpened():
        print(f"[Error] Could not open video device (ID: {args.camera_id}).")
        face_tracker.close()
        sys.exit(1)

    window_name = "Smart QA System - Customer Service Emotion Monitor"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    print("\n[Pipeline] Video stream started successfully.")
    print("Press 'q' or 'ESC' to exit the application.\n")

    prev_time = time.time()
    last_probs = None

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("[Warning] Failed to grab frame from video device.")
                break

            curr_time = time.time()
            fps = 1.0 / (curr_time - prev_time) if (curr_time - prev_time) > 0 else 30.0
            prev_time = curr_time

            detections = face_tracker.detect_faces(frame)

            last_probs = None
            if detections:
                for roi_rgb, (x, y, w, h) in detections:
                    emotion, probs = emotion_classifier.predict(roi_rgb)
                    last_probs = probs

                    color = emotion_classifier.get_color(emotion)
                    draw_face_annotation(frame, x, y, w, h, emotion, probs, color)

            draw_hud(frame, fps, last_probs)

            cv2.imshow(window_name, frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), ord('Q'), 27):
                print("[Pipeline] Exit requested by user.")
                break

    except KeyboardInterrupt:
        print("\n[Pipeline] Interrupted by user.")
    except Exception as e:
        print(f"[Pipeline] Unexpected error occurred: {e}")
    finally:
        print("[Pipeline] Releasing resources...")
        cap.release()
        cv2.destroyAllWindows()
        face_tracker.close()
        print("[Pipeline] Shutdown complete.")


if __name__ == "__main__":
    main()
