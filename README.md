# Smart QA System for Customer Service 🎙️😊

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C.svg?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.8%2B-5C3EE8.svg?logo=opencv&logoColor=white)](https://opencv.org/)
[![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10.5-008080.svg)](https://developers.google.com/mediapipe)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An end-to-end, real-time AI solution engineered for **Customer Service Quality Assurance (QA)**. The system monitors customer sentiment and agent emotional dynamics during video calls or in-person interactions by combining high-speed **Computer Vision (MediaPipe)** for face tracking with custom **Deep Learning (PyTorch)** for real-time emotion classification.

---

## 📌 Table of Contents

- [Overview](#-overview)
- [Key Features](#-key-features)
- [System Architecture](#-system-architecture)
- [Project Structure](#-project-structure)
- [Installation](#-installation)
- [Usage & Live Inference](#-usage--live-inference)
- [Model Training (Cloud / Colab)](#-model-training-cloud--colab)
- [CLI Options](#-cli-options)
- [Troubleshooting & Notes](#-troubleshooting--notes)
- [License](#-license)

---

## 📖 Overview

In modern customer service operations, understanding customer sentiment in real time enables proactive issue de-escalation and quality auditing. **Smart QA System** offers a modular, high-FPS pipeline that:

1. **Tracks Faces:** Uses Google MediaPipe Face Detection to locate and isolate face regions with sub-millisecond overhead.
2. **Classifies Emotion:** Feeds preprocessed face crops into a custom 4-block PyTorch Convolutional Neural Network (`CustomEmotionCNN`).
3. **Calibrates Predictions:** Employs **Temperature Scaling** on model logits to sharpen Softmax confidence and reduce ambiguous predictions.
4. **Visualizes Metrics:** Overlays an intuitive Heads-Up Display (HUD) showing live FPS, emotion class, bounding box tracking, and 3-class probability distributions (`Negative`, `Neutral`, `Positive`).

---

## 🚀 Key Features

- **⚡ Real-Time Tracking & Inference:** Runs at high frame rates on standard webcam feeds, leveraging optimized MediaPipe detections and hardware-accelerated PyTorch inference (CUDA GPU or CPU fallback).
- **🧩 Decoupled Modular Architecture:** Clear separation of concerns between input capture, face tracking (`cv_module`), deep learning inference (`dl_module`), and the application orchestrator (`main.py`).
- **🎯 3-Class Sentiment Focus:** Concentrates FER-2013 data into three high-impact customer service emotions:
  - 🟢 **Positive:** Satisfied, happy, delighted (`(0, 255, 0)`)
  - 🟡 **Neutral:** Attentive, calm, matter-of-fact (`(255, 255, 0)`)
  - 🔴 **Negative:** Frustrated, angry, disappointed, or stressed (`(0, 0, 255)`)
- **🔥 Colab-Ready Training Pipeline:** Built-in `dl_module/core/train.py` script specifically optimized for Google Colab and NVIDIA T4 GPUs, featuring **Focal Loss**, mixed-precision training (`torch.cuda.amp`), and data regularizers to counter class imbalance and mode collapse.
- **🖥️ Non-Intrusive HUD:** Aesthetic video overlay showing live system metrics without obstructing face analysis.

---

## 🏗️ System Architecture

```mermaid
flowchart LR
    A[Webcam / Video Feed] --> B[OpenCV Frame Capture]
    B --> C[FaceTracker\nMediaPipe 0.10.5]
    C -->|Cropped Face ROI RGB| D[EmotionClassifier\nPyTorch Custom CNN]
    D --> E[Temperature Scaling\nSoftmax Normalization]
    E --> F[HUD & Overlay Engine]
    F --> G[Rendered Live Monitor]
```

### Module Flow:
1. **Root Orchestrator (`main.py`):** Coordinates camera capture loop, passes frames to modules, computes FPS, and handles user controls.
2. **CV Module (`cv_module/`):** Converts color spaces, performs face detection via MediaPipe, clamps coordinates, and yields normalized RGB crops.
3. **DL Module (`dl_module/`):** Manages CNN architecture definition, weights loading (`torch.load`), tensor transformations (224×224 normalization), temperature calibration, and class probabilities.

---

## 📂 Project Structure

```text
Smart QA System for Customer Service/
├── main.py                      # Root Orchestrator: live video loop, HUD & CLI
├── capture.py                   # Legacy / standalone video capture prototype
├── requirements.txt             # Project dependencies (with pinned MediaPipe)
├── README.md                    # Project documentation
│
├── cv_module/                   # Computer Vision & Face Tracking
│   ├── __init__.py              # Exports FaceTracker
│   ├── face_tracker.py          # Production MediaPipe Face Tracker & ROI extractor
│   └── core/
│       ├── __init__.py
│       ├── detector.py          # Alternative YOLOv8 face detector module
│       └── preprocessor.py      # CLAHE contrast enhancement & image preprocessor
│
└── dl_module/                   # Deep Learning & Emotion Classification
    ├── __init__.py              # Exports EmotionClassifier
    ├── emotion_classifier.py    # Production inference engine with temperature scaling
    ├── checkpoints/
    │   └── emotion_model.pth    # Trained PyTorch model weights (CustomEmotionCNN)
    └── core/
        ├── model.py             # CustomEmotionCNN architecture definition
        ├── train.py             # Cloud/Colab training script with Focal Loss & AMP
        ├── prepare_data.py      # Dataset reorganization (7-class FER2013 -> 3 classes)
        └── data.py              # Data loader helper definitions
```

---

## ⚙️ Installation

### 1. Clone the Repository
```bash
git clone https://github.com/your-username/smart-qa-customer-service.git
cd smart-qa-customer-service
```

### 2. Set Up a Python Virtual Environment
It is recommended to use **Python 3.10** or **3.11**.

**On Linux / macOS:**
```bash
python3 -m venv venv
source venv/bin/activate
```

**On Windows (PowerShell):**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**On Windows (Command Prompt):**
```cmd
python -m venv venv
.\venv\Scripts\activate.bat
```

### 3. Install Dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

> [!IMPORTANT]
> **MediaPipe Version Note:** `requirements.txt` explicitly locks `mediapipe==0.10.5`. Do **not** upgrade to newer untagged versions on Windows, as higher versions introduce a known lazy-loading C++ DLL registration error (`symbol not found` / `GLIBC` / `DLL load failed`).

### 4. (Optional) GPU Acceleration for PyTorch
If you have an NVIDIA GPU, install the appropriate CUDA build for PyTorch:
```bash
# Example for CUDA 12.1:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

---

## 💻 Usage & Live Inference

Run the main pipeline to launch real-time emotion monitoring using your primary webcam:

```bash
python main.py
```

### Keyboard Controls
- Press **`q`** or **`ESC`** in the video window to cleanly release resources and exit.

---

## ☁️ Model Training (Cloud / Google Colab)

The training module (`dl_module/core/train.py`) is designed and tuned specifically for **Google Colab** with an **NVIDIA T4 GPU** to address common real-world facial emotion recognition challenges:

### Techniques Implemented to Fight Mode Collapse & Imbalance:
1. **Focal Loss ($\gamma = 2.0, \alpha = 1.0$):**
   Standard Cross-Entropy often suffers when the `Neutral` class dominates the dataset, causing the network to collapse to predicting only majority classes. Focal Loss dynamically down-weights easy, well-classified examples, forcing the model to learn subtle facial cues distinguishing `Negative` and `Positive`.
2. **Mixed Precision (`torch.cuda.amp`):**
   Utilizes `autocast` and `GradScaler` for 2× faster training and reduced GPU VRAM consumption.
3. **Data Preprocessing & Augmentation:**
   Transforms input to 224×224 with 3-channel grayscale mapping and standard ImageNet normalization to ensure lighting invariance across diverse webcam environments.
4. **Regularization & Stable Optimizer:**
   Configured with Adam (`lr=0.0001`, `weight_decay=1e-4`) to prevent gradient explosion and over-confidence.

### Running on Google Colab:
1. Upload `dl_module/core/model.py` and `dl_module/core/train.py` to your Colab environment.
2. Prepare your 3-class dataset under `/content/dataset/train` and `/content/dataset/test` (or run `dl_module/core/prepare_data.py`).
3. Run:
   ```bash
   python dl_module/core/train.py
   ```
4. The script will output checkpoints directly to `/content/checkpoints/emotion_model.pth`. Download and place this file in `dl_module/checkpoints/` for local deployment.

---

## 🎛️ CLI Options

`main.py` provides customizable command-line flags:

| Argument | Type | Default | Description |
|---|---|---|---|
| `--camera-id` | `int` | `0` | Webcam device index |
| `--width` | `int` | `640` | Video capture width |
| `--height` | `int` | `480` | Video capture height |
| `--confidence` | `float` | `0.7` | MediaPipe face detection minimum confidence threshold |
| `--checkpoint` | `str` | `dl_module/checkpoints/emotion_model.pth` | Path to trained `.pth` PyTorch model weights |
| `--device` | `str` | `None` | Compute device (`'cuda'` or `'cpu'`). Defaults to auto-selection |
| `--temperature` | `float` | `0.5` | Softmax temperature scaling (values < 1.0 sharpen probabilities) |

**Example with custom parameters:**
```bash
python main.py --camera-id 0 --confidence 0.8 --temperature 0.6
```

---

## 🔧 Troubleshooting & Notes

- **No Camera Detected:** Ensure your webcam index is correct. Try `--camera-id 1` if an external webcam is attached.
- **CUDA Out of Memory (Training):** Decrease the batch size in `dl_module/core/train.py` from `32` to `16` or `8`.
- **Softmax Probability Flatness:** If probability outputs appear overly balanced across all 3 classes, decrease `--temperature` (e.g., `--temperature 0.4`) to sharpen confident predictions.

---

## 📄 License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
