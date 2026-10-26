import os
from pathlib import Path
from typing import Dict, Tuple, Optional, Union
import numpy as np
from PIL import Image
import torch
from torchvision import transforms

try:
    from dl_module.core.model import CustomEmotionCNN
except ImportError:
    from core.model import CustomEmotionCNN


class EmotionClassifier:
    """
    Modular PyTorch inference engine for facial emotion recognition.
    Loads custom CNN checkpoints and predicts emotions (Negative, Neutral, Positive)
    along with normalized probability distributions.
    """

    CLASS_NAMES = ['Negative', 'Neutral', 'Positive']
    CLASS_COLORS = {
        'Positive': (0, 255, 0),   # Green in BGR
        'Neutral': (255, 255, 0),  # Cyan in BGR
        'Negative': (0, 0, 255)    # Red in BGR
    }

    def __init__(
        self,
        checkpoint_path: Optional[Union[str, Path]] = None,
        device: Optional[str] = None,
        temperature: float = 0.5
    ):
        """
        Initialize the emotion classification model and load weights.

        Args:
            checkpoint_path (Optional[Union[str, Path]]): Path to saved .pth checkpoint.
                Defaults to 'dl_module/checkpoints/emotion_model.pth'.
            device (Optional[str]): Device to run inference on ('cuda' or 'cpu').
                Defaults to auto-detecting GPU availability.
            temperature (float): Temperature scaling factor for Softmax (default: 0.5).
                Values < 1.0 sharpen predictions; values > 1.0 soften them.
        """
        self.temperature = float(temperature)
        # Determine device (MX330 / CUDA if available, fallback to CPU)
        if device is not None:
            self.device = torch.device(device)
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        print(f"[EmotionClassifier] Running inference on: {self.device}")

        # Resolve checkpoint path
        self.checkpoint_path = self._resolve_checkpoint_path(checkpoint_path)

        # Initialize network architecture
        self.model = CustomEmotionCNN(num_classes=len(self.CLASS_NAMES))

        # Safe weight loading with weights_only=True
        if not os.path.exists(self.checkpoint_path):
            raise FileNotFoundError(
                f"Model checkpoint not found at: {self.checkpoint_path}. "
                "Ensure emotion_model.pth is present under dl_module/checkpoints/."
            )

        print(f"[EmotionClassifier] Loading weights from: {self.checkpoint_path}")
        state_dict = torch.load(
            self.checkpoint_path,
            map_location=self.device,
            weights_only=True
        )
        self.model.load_state_dict(state_dict)
        self.model.to(self.device)
        self.model.eval()

        # Standard torchvision transforms for 224x224 RGB face ROI
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])

    @staticmethod
    def _resolve_checkpoint_path(checkpoint_path: Optional[Union[str, Path]]) -> str:
        """Resolve path to weights checkpoint relative to workspace root or default path."""
        if checkpoint_path is not None:
            return str(checkpoint_path)

        # Default paths to check
        candidates = [
            Path("dl_module/checkpoints/emotion_model.pth"),
            Path(__file__).resolve().parent / "checkpoints" / "emotion_model.pth",
            Path(__file__).resolve().parent.parent / "dl_module" / "checkpoints" / "emotion_model.pth"
        ]

        for candidate in candidates:
            if candidate.is_file():
                return str(candidate.resolve())

        # Fallback to standard relative path
        return "dl_module/checkpoints/emotion_model.pth"

    def predict(
        self,
        face_roi_rgb: Union[np.ndarray, Image.Image],
        temperature: Optional[float] = None
    ) -> Tuple[str, Dict[str, float]]:
        """
        Perform emotion inference on a cropped RGB face image.

        Args:
            face_roi_rgb (Union[np.ndarray, Image.Image]): Cropped face ROI in RGB format.
            temperature (Optional[float]): Optional per-call temperature override.
                Defaults to self.temperature (0.5).

        Returns:
            Tuple[str, Dict[str, float]]:
                - predicted_emotion (str): The predicted class name ('Negative', 'Neutral', or 'Positive').
                - probabilities (Dict[str, float]): Probability percentages (0.0 - 100.0) for each class.
        """
        if face_roi_rgb is None:
            raise ValueError("Input face ROI cannot be None.")

        temp = float(temperature) if temperature is not None else self.temperature
        if temp <= 0:
            raise ValueError(f"Temperature must be strictly positive, got {temp}.")

        # Convert numpy array to PIL Image if necessary
        if isinstance(face_roi_rgb, np.ndarray):
            if face_roi_rgb.size == 0:
                raise ValueError("Input face ROI is empty (size 0).")
            pil_img = Image.fromarray(face_roi_rgb)
        elif isinstance(face_roi_rgb, Image.Image):
            pil_img = face_roi_rgb
        else:
            raise TypeError(f"Unsupported input type: {type(face_roi_rgb)}. Expected np.ndarray or PIL.Image.")

        # Apply transformations and prepare batch tensor
        input_tensor = self.transform(pil_img).unsqueeze(0).to(self.device)

        with torch.no_grad():
            output = self.model(input_tensor)

            # Apply Temperature Scaling to logits before Softmax to sharpen probabilities
            scaled_logits = output.data / temp
            probabilities = torch.nn.functional.softmax(scaled_logits, dim=1)[0]
            neg_prob = float(probabilities[0].item() * 100.0)
            neu_prob = float(probabilities[1].item() * 100.0)
            pos_prob = float(probabilities[2].item() * 100.0)

            probs_dict = {
                'Negative': round(neg_prob, 2),
                'Neutral': round(neu_prob, 2),
                'Positive': round(pos_prob, 2)
            }

            _, predicted = torch.max(output.data, 1)
            predicted_emotion = self.CLASS_NAMES[predicted.item()]

            return predicted_emotion, probs_dict

    def get_color(self, emotion: str) -> Tuple[int, int, int]:
        """Get BGR display color associated with an emotion."""
        return self.CLASS_COLORS.get(emotion, (255, 255, 255))
