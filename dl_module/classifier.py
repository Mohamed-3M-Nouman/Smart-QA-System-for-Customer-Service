from __future__ import annotations

import os
from pathlib import Path
from typing import Optional, Union

import numpy as np
from PIL import Image
import torch
from torchvision import transforms

from dl_module.models.factory import create_model
from shared.schemas import EmotionPrediction


class EmotionClassifier:
    """
    Decoupled PyTorch inference engine for facial emotion recognition.
    Supports both legacy raw state_dict checkpoints and metadata-rich checkpoints.
    """

    DEFAULT_CLASS_NAMES: list[str] = ["Negative", "Neutral", "Positive"]
    DEFAULT_IMG_SIZE: int = 224
    DEFAULT_MEAN: list[float] = [0.485, 0.456, 0.406]
    DEFAULT_STD: list[float] = [0.229, 0.224, 0.225]
    DEFAULT_GRAYSCALE: bool = True

    def __init__(
        self,
        checkpoint_path: Optional[Union[str, Path]] = None,
        arch: str = "custom_cnn",
        device: Optional[str] = None,
        temperature: float = 0.5,
        use_tta: bool = False,
    ) -> None:
        self.temperature = float(temperature)
        if self.temperature <= 0:
            raise ValueError(
                f"Temperature must be strictly positive, got {self.temperature}."
            )
        self.use_tta = bool(use_tta)

        if device is not None:
            self.device = torch.device(device)
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.checkpoint_path = self._resolve_checkpoint_path(checkpoint_path)
        if not os.path.exists(self.checkpoint_path):
            raise FileNotFoundError(
                f"Model checkpoint not found at: {self.checkpoint_path}. "
                "Ensure the checkpoint file exists."
            )

        raw_ckpt = torch.load(
            self.checkpoint_path,
            map_location=self.device,
            weights_only=True,
        )

        if isinstance(raw_ckpt, dict) and "model_state_dict" in raw_ckpt:
            state_dict = raw_ckpt["model_state_dict"]
            self.arch = str(raw_ckpt.get("arch", arch))
            self.class_names = list(raw_ckpt.get("class_names", self.DEFAULT_CLASS_NAMES))
            self.img_size = int(raw_ckpt.get("img_size", self.DEFAULT_IMG_SIZE))
            self.mean = [float(x) for x in raw_ckpt.get("mean", self.DEFAULT_MEAN)]
            self.std = [float(x) for x in raw_ckpt.get("std", self.DEFAULT_STD)]
            self.grayscale = bool(raw_ckpt.get("grayscale", self.DEFAULT_GRAYSCALE))
        else:
            state_dict = raw_ckpt
            self.arch = str(arch)
            self.class_names = list(self.DEFAULT_CLASS_NAMES)
            self.img_size = self.DEFAULT_IMG_SIZE
            self.mean = list(self.DEFAULT_MEAN)
            self.std = list(self.DEFAULT_STD)
            self.grayscale = self.DEFAULT_GRAYSCALE

        self.model = create_model(
            self.arch,
            num_classes=len(self.class_names),
            pretrained=False,
        )
        self.model.load_state_dict(state_dict)
        self.model.to(self.device)
        self.model.eval()

        transform_steps = [transforms.Resize((self.img_size, self.img_size))]
        if self.grayscale:
            transform_steps.append(transforms.Grayscale(num_output_channels=3))
        transform_steps.extend(
            [
                transforms.ToTensor(),
                transforms.Normalize(mean=self.mean, std=self.std),
            ]
        )
        self.transform = transforms.Compose(transform_steps)

    @staticmethod
    def _resolve_checkpoint_path(checkpoint_path: Optional[Union[str, Path]]) -> str:
        """Resolve checkpoint path relative to cwd or module location."""
        if checkpoint_path is not None:
            return str(checkpoint_path)

        candidates = [
            Path("dl_module/checkpoints/emotion_model.pth"),
            Path(__file__).resolve().parent / "checkpoints" / "emotion_model.pth",
            Path(__file__).resolve().parent.parent
            / "dl_module"
            / "checkpoints"
            / "emotion_model.pth",
        ]
        for candidate in candidates:
            if candidate.is_file():
                return str(candidate.resolve())

        return "dl_module/checkpoints/emotion_model.pth"

    def predict(
        self,
        image: Union[np.ndarray, Image.Image],
        temperature: Optional[float] = None,
        use_tta: Optional[bool] = None,
    ) -> EmotionPrediction:
        """
        Classify emotion from an RGB numpy array or PIL Image.

        Returns an EmotionPrediction with probabilities in [0.0, 1.0].
        """
        if image is None:
            raise ValueError("Input image cannot be None.")

        temp = float(temperature) if temperature is not None else self.temperature
        if temp <= 0:
            raise ValueError(f"Temperature must be strictly positive, got {temp}.")
        tta_enabled = self.use_tta if use_tta is None else bool(use_tta)

        if isinstance(image, np.ndarray):
            if image.size == 0:
                raise ValueError("Input image array is empty (size 0).")
            pil_img = Image.fromarray(image).convert("RGB")
        elif isinstance(image, Image.Image):
            pil_img = image.convert("RGB")
        else:
            raise TypeError(
                f"Unsupported input type: {type(image)}. Expected np.ndarray or PIL.Image."
            )

        tensor = self.transform(pil_img).to(self.device)

        with torch.inference_mode():
            if tta_enabled:
                batch = torch.stack([tensor, torch.flip(tensor, dims=[-1])], dim=0)
                logits = self.model(batch).mean(dim=0, keepdim=True)
            else:
                logits = self.model(tensor.unsqueeze(0))
            scaled_logits = logits / temp
            probs_tensor = torch.softmax(scaled_logits, dim=1)[0]

        probabilities = {
            name: float(probs_tensor[idx].item())
            for idx, name in enumerate(self.class_names)
        }
        best_idx = int(torch.argmax(probs_tensor).item())
        label = self.class_names[best_idx]
        confidence = probabilities[label]

        return EmotionPrediction(
            label=label,
            confidence=confidence,
            probabilities=probabilities,
        )
