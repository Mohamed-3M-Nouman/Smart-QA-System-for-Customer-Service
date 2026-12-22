"""Standalone image emotion classification CLI (no OpenCV/MediaPipe dependency)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from PIL import Image

import config
from dl_module.classifier import EmotionClassifier


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m dl_module",
        description="Standalone Deep Learning emotion inference on an image file (no OpenCV).",
    )
    parser.add_argument(
        "--image",
        type=str,
        required=True,
        help="Path to the input face image.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=config.CHECKPOINT_PATH,
        help="Path to model checkpoint (.pth).",
    )
    parser.add_argument(
        "--arch",
        type=str,
        default=config.MODEL_ARCH,
        help="Fallback model architecture for legacy raw state_dict checkpoints.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=config.DEVICE,
        help="Compute device ('cuda' or 'cpu'). Auto-selects if omitted.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=config.TEMPERATURE,
        help="Temperature scaling factor for Softmax.",
    )
    parser.add_argument(
        "--tta",
        action=argparse.BooleanOptionalAction,
        default=config.USE_TTA,
        help="Enable or disable horizontal-flip test-time augmentation (TTA).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    image_path = Path(args.image)
    if not image_path.is_file():
        print(f"[dl_module] Image file not found: {image_path}")
        sys.exit(1)

    with Image.open(image_path) as img:
        rgb_image = img.convert("RGB")

    classifier = EmotionClassifier(
        checkpoint_path=args.checkpoint,
        arch=args.arch,
        device=args.device,
        temperature=args.temperature,
        use_tta=args.tta,
    )
    prediction = classifier.predict(rgb_image)

    print(f"Image:       {image_path}")
    print(f"Arch:        {classifier.arch} (device: {classifier.device})")
    print(f"Prediction:  {prediction.label} ({prediction.confidence * 100:.2f}%)")
    print("Probabilities:")
    for label, prob in prediction.probabilities.items():
        print(f"  - {label}: {prob * 100:.2f}%")


if __name__ == "__main__":
    main()
