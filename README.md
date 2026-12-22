# Smart QA System for Customer Service

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C.svg?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![timm](https://img.shields.io/badge/timm-0.9.16-informational.svg)](https://github.com/huggingface/pytorch-image-models)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.8%2B-5C3EE8.svg?logo=opencv&logoColor=white)](https://opencv.org/)
[![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10.5-008080.svg)](https://developers.google.com/mediapipe)
[![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B.svg?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Plotly](https://img.shields.io/badge/Plotly-Interactive_Charts-3F4F75.svg?logo=plotly&logoColor=white)](https://plotly.com/)

A real-time **Facial Emotion Recognition & Customer Sentiment Monitoring** system built for **Customer Service Quality Assurance (QA)**.

The project separates **Computer Vision (`cv_module`)** from **Deep Learning (`dl_module`)** with **zero cross-imports**, connects them through lightweight dataclass contracts (`shared/schemas.py`), and ships two interfaces:

1. **Interactive Streamlit Dashboard (`app.py`)** — Live camera telemetry, static image upload, sentiment gauge (`-100` to `+100`), rolling timeline, probability bars, and session KPIs.
2. **Low-Latency OpenCV HUD (`main.py`)** — Direct webcam inference with bounding-box overlays, live FPS, and real-time 3-class probabilities.

> 📖 **Arabic Deep-Dive Documentation:** See [PROJECT_DOCUMENTATION.md](PROJECT_DOCUMENTATION.md) for a detailed Arabic walkthrough of every module, file relationship, and training step.

---

## Table of Contents

- [Overview & Target Classes](#overview--target-classes)
- [End-to-End Project Pipeline](#end-to-end-project-pipeline)
  - [1. Data & Training Pipeline](#1-data--training-pipeline)
  - [2. Real-Time Inference Pipeline](#2-real-time-inference-pipeline)
  - [3. Computer Vision Frame Pipeline](#3-computer-vision-frame-pipeline)
- [System Architecture](#system-architecture)
- [Current Production Model & Results](#current-production-model--results)
- [Key Features](#key-features)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Model Weights & Colab Bundle Setup](#model-weights--colab-bundle-setup)
- [Usage](#usage)
  - [Streamlit Dashboard (`app.py`)](#streamlit-dashboard-apppy)
  - [OpenCV Live HUD (`main.py`)](#opencv-live-hud-mainpy)
  - [Standalone Module CLIs](#standalone-module-clis)
- [Model Training (Local / Google Colab)](#model-training-local--google-colab)
- [CLI Options Reference](#cli-options-reference)
- [Configuration Reference (`config.py`)](#configuration-reference-configpy)
- [Dependency Pinning & Troubleshooting](#dependency-pinning--troubleshooting)

---

## Overview & Target Classes

Customer service QA teams need immediate visibility into customer sentiment to spot frustration early and evaluate interaction quality objectively. This system detects faces in each frame, predicts emotion probabilities across **3 QA-focused sentiment classes**, stabilizes predictions across time using **EMA smoothing**, and computes a continuous **Sentiment Score**:

$$\text{Sentiment Score} = (P_{\text{Positive}} - P_{\text{Negative}}) \times 100 \in [-100, +100]$$

| Class | Meaning | Polarity Mapping | UI Color |
|---|---|---|---|
| **Positive** | Happy, satisfied, surprised | Score `> +25` | Green (`#10B981`) |
| **Neutral** | Calm, attentive, matter-of-fact | `-25 ≤ Score ≤ +25` | Amber / Yellow (`#F59E0B`) |
| **Negative** | Angry, sad, fearful, disgusted, frustrated | Score `< -25` | Red (`#EF4444`) |

---

## End-to-End Project Pipeline

The project covers two connected pipelines: an **offline training pipeline** (producing `emotion_model.pth`) and a **real-time inference pipeline** (running live camera or static image analysis).

```mermaid
flowchart TB
    subgraph TRAIN["Offline Data & Training Pipeline (dl_module/training/)"]
        D1["Raw Dataset<br/>(FER-2013 7 classes / RGB face dataset)"] --> D2["Label Remapping (prepare_data.py)<br/>7 classes → 3 classes<br/>(Negative / Neutral / Positive)"]
        D2 --> D3["Data Augmentation & Normalization<br/>RandomResizedCrop, Flip, Rotation,<br/>ColorJitter, RandomErasing"]
        D3 --> D4["Class Weighting (sqrt / inverse)<br/>+ Loss (CE w/ Label Smoothing or Focal)"]
        D4 --> D5["2-Stage Fine-Tuning (train.py + AMP)<br/>Stage 1: Frozen Backbone (Head only)<br/>Stage 2: Unfreeze + CosineAnnealingLR"]
        D5 --> D6["Evaluation per Epoch<br/>Accuracy, Macro-F1, Per-Class F1, Confusion Matrix"]
        D6 --> D7["Best Checkpoint Saved by Val Macro-F1<br/>emotion_model.pth (weights + metadata)"]
    end

    subgraph INFER["Real-Time Inference Pipeline (main.py / app.py)"]
        I1["Video Frame (BGR) / Uploaded Image"] --> I2["cv_module.FacePipeline<br/>MediaPipe 0.10.5 or YOLOv8-Face"]
        I2 --> I3["BBox Padding (5%) + Clamping<br/>+ Optional LAB-Space CLAHE"]
        I3 -->|"list[FaceDetection] (RGB crops)"| I4["dl_module.EmotionClassifier<br/>Auto-loads metadata from .pth"]
        I4 --> I5["Preprocessing + Optional H-Flip TTA<br/>(average logits across 2 views)"]
        I5 --> I6["Temperature Scaling + Softmax<br/>→ EmotionPrediction"]
        I6 --> I7["EmotionEMASmoother (α = 0.3)<br/>Temporal stability on primary face"]
        I7 --> I8["Outputs<br/>OpenCV HUD / Streamlit Dashboard<br/>Sentiment Score, Gauge, Timeline, KPIs"]
    end

    D7 --> I4
```

### 1. Data & Training Pipeline

1. **Dataset Download (`dl_module/training/data.py`):** Downloads `msambare/fer2013` via `kagglehub`. (Any `ImageFolder`-structured RGB dataset such as RAF-DB can also be passed via `--data-dir`.)
2. **Class Consolidation (`dl_module/training/prepare_data.py`):** Reorganizes 7 original FER-2013 classes into 3 QA sentiment folders (sorted alphabetically for `ImageFolder` as `['Negative', 'Neutral', 'Positive']`):
   - `happy`, `surprise` → **`Positive`**
   - `neutral` → **`Neutral`**
   - `angry`, `disgust`, `fear`, `sad` → **`Negative`**
3. **Training Augmentations (`build_transforms`):**
   - **Train:** `RandomResizedCrop(img_size, scale=(0.8, 1.0))` → `RandomHorizontalFlip(0.5)` → `RandomRotation(15°)` → `ColorJitter(brightness=0.25, contrast=0.25, saturation=0.15)` → optional `Grayscale(3)` → `ToTensor()` → `Normalize(ImageNet mean/std)` → `RandomErasing(p=0.25, scale=(0.02, 0.15))`.
   - **Validation:** `Resize((img_size, img_size))` → optional `Grayscale(3)` → `ToTensor()` → `Normalize(ImageNet mean/std)`.
4. **Imbalance Handling:** Computes normalized class weights (`sqrt` by default: $w_c \propto 1 / \sqrt{n_c}$, or `inverse` / `none`). Supports `CrossEntropyLoss` with `label_smoothing=0.1` (default) or `FocalLoss(alpha=1.0, gamma=2.0)` (`dl_module/training/losses.py`).
5. **2-Stage Fine-Tuning (`train.py`):** Automatically activates when `--pretrained` or `--pretrained-weights` is used with a backbone supporting `freeze_backbone()` / `unfreeze_backbone()`:
   - **Stage 1 (`--freeze-epochs`, default `5`):** Backbone frozen, trains classifier head with `AdamW(lr=1e-3, weight_decay=1e-4)`.
   - **Stage 2 (remaining epochs):** Unfreezes full backbone (or last `N` blocks via `--unfreeze-blocks`), fine-tunes with `AdamW(lr=--finetune-lr, weight_decay=1e-4)` and `CosineAnnealingLR`.
   - Uses **Automatic Mixed Precision (AMP)** (`torch.amp.autocast` + `GradScaler`) on CUDA.
6. **Selection & Export:** Tracks Accuracy, **Macro-F1**, Per-Class F1, and Confusion Matrix with NumPy after every epoch. Saves the checkpoint maximizing **Validation Macro-F1** along with metadata (`arch`, `class_names`, `img_size`, `mean`, `std`, `grayscale`, `best_val_f1`, `best_val_acc`).

### 2. Real-Time Inference Pipeline

1. **Frame Capture:** Reads BGR frames from webcam (with `CAP_DSHOW` fallback and `BUFFERSIZE=1` on Windows in `app.py`) or uploaded `.jpg`/`.jpeg`/`.png` images.
2. **Face Detection & Cropping (`cv_module.FacePipeline`):** Detects all faces, expands bounding boxes by `padding` (default `5%`), clamps inside frame bounds, extracts isolated RGB crops, and optionally applies LAB-space CLAHE.
3. **Classification (`dl_module.EmotionClassifier`):**
   - Loads checkpoint with `weights_only=True` and automatically configures architecture, image size, normalization stats, class labels, and grayscale flag from checkpoint metadata (still supports legacy raw `state_dict` files).
   - Optionally runs **Horizontal-Flip Test-Time Augmentation (TTA)** — evaluates both original and horizontally flipped face tensors and averages their logits under `torch.inference_mode()`.
   - Applies **Temperature Scaling** (`logits / temperature`) followed by Softmax to produce `EmotionPrediction`.
4. **Temporal Smoothing (`EmotionEMASmoother`):** Applied to the primary (largest bounding-box area) face to prevent frame-to-frame flicker:
   $$P_{\text{smooth}}(t) = \alpha \cdot P_{\text{new}}(t) + (1 - \alpha) \cdot P_{\text{smooth}}(t - 1)$$
   Probabilities are re-normalized to sum to `1.0`. The smoother automatically calls `reset()` when no face is detected.
5. **Visualization:**
   - **`main.py`:** Draws bounding boxes, confidence banners, and a semi-transparent top HUD bar with FPS and per-class percentages.
   - **`app.py`:** Computes sentiment score, logs up to `300` rolling samples, and renders throttled (~4 Hz) Plotly charts (Sentiment Gauge, Class Probability Bars, Sentiment Timeline) alongside ~25 FPS video playback and KPI cards.

### 3. Computer Vision Frame Pipeline

```mermaid
flowchart LR
    A["BGR Frame<br/>(H × W × 3)"] --> B["BGR → RGB"]
    B --> C["Detector<br/>MediaPipe / YOLOv8-Face"]
    C --> D["BBox Padding (5%)<br/>+ Frame Clamping"]
    D --> E["RGB Face Crop<br/>(.copy())"]
    E --> F{"CLAHE Enabled?"}
    F -- Yes --> G["RGB → LAB → CLAHE on L<br/>→ LAB → RGB"]
    F -- No --> H["Keep RGB Crop"]
    G --> I["FaceDetection<br/>(bbox, crop_rgb, confidence)"]
    H --> I
```

Why **LAB** instead of RGB for CLAHE? In LAB color space, `L` isolates lightness while `a` and `b` carry chrominance. Equalizing only `L` boosts local contrast under harsh/dim lighting without distorting natural skin tones.

---

## System Architecture

The codebase enforces **strict decoupling (zero cross-imports)** between CV and DL:

- **`cv_module/`** never imports `torch`, `torchvision`, or `dl_module`.
- **`dl_module/`** never imports `cv2`, `mediapipe`, or `cv_module`.
- **`shared/schemas.py`** is the sole communication contract (`FaceDetection` and `EmotionPrediction` dataclasses).
- **`main.py` / `app.py`** act as thin orchestrators wiring the two modules together.

```mermaid
flowchart LR
    ORCH["main.py / app.py<br/>(Orchestrators)"] --> CV["cv_module<br/>FacePipeline"]
    ORCH --> DL["dl_module<br/>EmotionClassifier"]
    CV -.->|"FaceDetection"| SHARED["shared/schemas.py"]
    DL -.->|"EmotionPrediction"| SHARED
    CFG["config.py"] -.-> ORCH
```

### Supported Backbones (`dl_module/models/factory.py`)

| Architecture Key | Class | Source / Backbone | Notes |
|---|---|---|---|
| `hsemotion_b0` *(active)* | `HSEmotionModel` | `timm` (`tf_efficientnet_b0.ns_jft_in1k`) | Supports external face-pretrained HSEmotion weights (VGGFace2 + AffectNet) & 2-stage fine-tuning |
| `hsemotion_b2` | `HSEmotionModel` | `timm` (`tf_efficientnet_b2.ns_jft_in1k`) | Higher-capacity HSEmotion variant with 2-stage fine-tuning |
| `efficientnet_b0` | `EfficientNetEmotionModel` | `torchvision.models.efficientnet_b0` | ImageNet transfer learning + 2-stage fine-tuning |
| `convnext_tiny` | `ConvNeXtEmotionModel` | `torchvision.models.convnext_tiny` | Modern ConvNeXt backbone + 2-stage fine-tuning |
| `custom_cnn` | `CustomEmotionCNN` | From scratch (4 Conv-BN-ReLU-Pool blocks) | Fixed `224 × 224` input baseline |

### Supported Face Detectors (`cv_module/factory.py`)

| Detector Key | Backend | Notes |
|---|---|---|
| `mediapipe` *(default)* | `MediaPipeFaceDetector` (`mediapipe==0.10.5`) | Close-range model (`model_selection=0`, ≤ 2m) ideal for webcams and customer service desks |
| `yolo` | `YoloFaceDetector` (`ultralytics` + `huggingface_hub`) | Lazy-imported; downloads `arnabdhar/YOLOv8-Face-Detection` (`model.pt`) on demand |

---

## Current Production Model & Results

Metadata verified directly from the active checkpoint `dl_module/checkpoints/emotion_model.pth`:

| Field | Value |
|---|---|
| **Architecture** | `hsemotion_b0` |
| **Classes** | `['Negative', 'Neutral', 'Positive']` |
| **Input Resolution** | `224 × 224` RGB (`grayscale=False`) |
| **Normalization** | `mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]` |
| **Best Validation Macro-F1** | **90.02%** (`0.9002`) |
| **Best Validation Accuracy** | **90.76%** (`0.9076`) |

---

## Key Features

- **Zero Cross-Imports Architecture:** Fully independent CV and DL modules testable via standalone CLIs.
- **Dual Runtime Interfaces:** Interactive Streamlit + Plotly QA dashboard (`app.py`) and fast OpenCV HUD (`main.py`).
- **Live & Static Modes:** Monitor a live webcam stream or upload `.jpg`/`.jpeg`/`.png` images for multi-face emotion inspection.
- **Test-Time Augmentation (TTA):** Horizontal-flip logit averaging enabled by default (`USE_TTA = True`) for steadier predictions.
- **EMA Temporal Smoothing:** Configurable exponential moving average (`EMA_ALPHA = 0.3`) eliminates noisy frame-to-frame label jitter.
- **Metadata-Rich Checkpoints:** Self-describing `.pth` checkpoints keep preprocessing automatically synchronized between Colab training and local inference (backward-compatible with legacy raw `state_dict` files).
- **2-Stage Fine-Tuning & AMP:** Ready-to-run Colab/GPU training with frozen-backbone warmup, cosine annealing, mixed precision, class weighting, Label Smoothing, and Focal Loss.

---

## Project Structure

```text
Smart QA System for Customer Service/
├── app.py                        # Interactive Streamlit + Plotly QA dashboard
├── main.py                       # Live OpenCV HUD orchestrator & EMA smoother
├── config.py                     # Centralized runtime configuration defaults
├── requirements.txt              # Pinned dependencies (timm, mediapipe, streamlit)
├── train colab.txt               # Google Colab training notebook link
├── README.md                     # Project overview & pipeline documentation
├── PROJECT_DOCUMENTATION.md      # Detailed Arabic technical documentation
│
├── shared/                       # Cross-module data contracts
│   ├── __init__.py
│   └── schemas.py                # FaceDetection & EmotionPrediction dataclasses
│
├── cv_module/                    # Decoupled Computer Vision (zero PyTorch imports)
│   ├── __init__.py
│   ├── __main__.py               # Standalone CLI: python -m cv_module
│   ├── base.py                   # BaseFaceDetector abstract interface
│   ├── factory.py                # Lazy-import create_detector() factory
│   ├── pipeline.py               # FacePipeline (detector + optional CLAHE)
│   ├── detectors/
│   │   ├── __init__.py
│   │   ├── mediapipe_detector.py # MediaPipe 0.10.5 face detector
│   │   └── yolo_detector.py      # Optional YOLOv8-Face detector wrapper
│   └── preprocessors/
│       ├── __init__.py
│       └── enhancer.py           # LAB-space CLAHE RGB face enhancer
│
└── dl_module/                    # Decoupled Deep Learning (zero OpenCV/MediaPipe imports)
    ├── __init__.py
    ├── __main__.py               # Standalone CLI: python -m dl_module --image <path>
    ├── classifier.py             # EmotionClassifier (metadata, TTA, temp scaling)
    ├── checkpoints/              # Place emotion_model.pth here (gitignored)
    ├── models/
    │   ├── __init__.py
    │   ├── factory.py            # create_model() unified factory
    │   ├── face_backbone.py      # HSEmotionModel (b0 / b2 via timm)
    │   ├── efficientnet.py       # EfficientNetEmotionModel (B0)
    │   ├── convnext.py           # ConvNeXtEmotionModel (Tiny)
    │   └── custom_cnn.py         # CustomEmotionCNN baseline
    └── training/
        ├── __init__.py
        ├── data.py               # FER-2013 Kaggle download helper
        ├── prepare_data.py       # 7-class → 3-class dataset reorganization
        ├── losses.py             # FocalLoss implementation
        └── train.py              # Complete 2-stage AMP training & evaluation script
```

---

## Installation

### 1. Clone the Repository
```bash
git clone https://github.com/Mohamed-3M-Nouman/Smart-QA-System-for-Customer-Service.git
cd Smart-QA-System-for-Customer-Service
```

### 2. Create & Activate a Virtual Environment (Python 3.10 or 3.11 recommended)

**Windows (PowerShell):**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**Windows (CMD):**
```cmd
python -m venv venv
.\venv\Scripts\activate.bat
```

**Linux / macOS:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. (Optional) CUDA Build for PyTorch
If running on an NVIDIA GPU, install the matching CUDA wheel for PyTorch:
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

### 5. (Optional) YOLOv8 Face Detector Dependencies
If you want to switch from `mediapipe` to `--detector yolo`:
```bash
pip install ultralytics huggingface_hub
```

---

## Model Weights & Colab Bundle Setup

Large model weights (`.pth`) and dataset/bundle archives (`.rar`, `.zip`) are excluded from Git via `.gitignore` and hosted on Google Drive:

| Asset | Size | Description | Download |
|---|---|---|---|
| **`emotion_model.pth`** | ~15.6 MB | Trained `hsemotion_b0` checkpoint (`Val Macro-F1: 90.02%`, `Val Acc: 90.76%`) | [Google Drive](https://drive.google.com/file/d/1X1xVCzimwXlS45mclK_w4n1CNstzrqog/view?usp=sharing) |
| **`colab_code.zip`** | ~53 KB | Packaged `shared/` + `dl_module/` bundle for uploading to Google Colab | [Google Drive](https://drive.google.com/file/d/1B-jQKIlmTuWbCCYW5rGrLrYcd4zIerpi/view?usp=sharing) |
| **All Release Assets** | — | Google Drive folder containing both files above | [Open Folder](https://drive.google.com/drive/folders/1uKhE6qhBoHavCyOaXyCPyRsQd9gLQbHm) |

After downloading `emotion_model.pth`, place it at:
```text
dl_module/checkpoints/emotion_model.pth
```
You can also train a fresh checkpoint using `dl_module/training/train.py` or the Colab notebook linked in [`train colab.txt`](train%20colab.txt).

---

## Usage

### Streamlit Dashboard (`app.py`)
```bash
streamlit run app.py
```
- **Live Camera mode:** Real-time annotated webcam feed, live Sentiment Gauge (`-100` to `+100`), Class Probability bars, rolling Sentiment Timeline (last 300 samples), and session KPIs.
- **Upload Image mode:** Analyze any `.jpg`, `.jpeg`, or `.png` image with multi-face support and per-face breakdown.
- **Sidebar controls:** Switch operating mode, swap face detector (`mediapipe` / `yolo`), start/stop camera, reset session, and inspect active model metadata.

### OpenCV Live HUD (`main.py`)
```bash
python main.py
```
Example with custom overrides:
```bash
python main.py --camera-id 0 --confidence 0.8 --clahe --temperature 0.8 --ema-alpha 0.25 --no-tta
```
Press **`q`** or **`ESC`** to release the camera and exit cleanly.

### Standalone Module CLIs
Verify each module independently without loading the other stack:
```bash
# Test Computer Vision only (no PyTorch loaded)
python -m cv_module --detector mediapipe --clahe

# Test Deep Learning only on a single image (no OpenCV/MediaPipe loaded)
python -m dl_module --image path/to/face.jpg
```

---

## Model Training (Local / Google Colab)

The Colab notebook URL is stored in [`train colab.txt`](train%20colab.txt).

### 1. Prepare 3-Class Dataset
Place an `ImageFolder`-formatted dataset with `train/` and `val/` (or `test/`) subfolders containing `Negative/`, `Neutral/`, and `Positive/`. For FER-2013, you can download and reorganize using:
```bash
python -m dl_module.training.data
python -m dl_module.training.prepare_data
```
*(Update the paths inside `prepare_data.py` if your local directory differs.)*

### 2. Run 2-Stage Fine-Tuning (HSEmotion-B0 Example)
```bash
python -m dl_module.training.train \
  --arch hsemotion_b0 \
  --data-dir path/to/dataset \
  --pretrained-weights path/to/enet_b0_8_best_vgaf.pt \
  --epochs 20 \
  --freeze-epochs 5 \
  --finetune-lr 1e-4 \
  --loss ce \
  --weight-mode sqrt \
  --label-smoothing 0.1
```

### Training CLI Options (`dl_module/training/train.py`)

| Argument | Default | Description |
|---|---|---|
| `--arch` | `custom_cnn` | `custom_cnn`, `efficientnet_b0`, `convnext_tiny`, `hsemotion_b0`, `hsemotion_b2` |
| `--epochs` | `15` | Total training epochs |
| `--lr` | `0.0001` | Learning rate for single-stage training |
| `--batch-size` | Auto (`32` CUDA / `8` CPU) | Training batch size |
| `--pretrained` | `False` | Use built-in pretrained weights (when supported) |
| `--pretrained-weights` | `None` | Path to external HSEmotion `.pt` weights file |
| `--data-dir` | Auto | Dataset root with `train/` and `val/` (or `test/`) |
| `--output-dir` | Auto (`/content/checkpoints` or `dl_module/checkpoints`) | Checkpoint output directory |
| `--img-size` | `224` | Input square resolution |
| `--grayscale` | `False` | Convert images to 3-channel grayscale (use for FER-2013; omit for RGB datasets like RAF-DB) |
| `--freeze-epochs` | `5` | Stage-1 epochs with frozen backbone |
| `--unfreeze-blocks` | `-1` | Last N blocks to unfreeze in Stage 2 (`<= 0` unfreezes all) |
| `--finetune-lr` | `1e-4` | Stage-2 fine-tuning learning rate |
| `--weight-mode` | `sqrt` | Class weighting mode: `sqrt`, `inverse`, or `none` |
| `--loss` | `ce` | Loss function: `ce` (CrossEntropy w/ Label Smoothing) or `focal` |
| `--label-smoothing` | `0.1` | Label smoothing factor for `CrossEntropyLoss` |

---

## CLI Options Reference

`main.py` defaults to `config.py` and supports the following flags:

| Argument | Type | Default (`config.py`) | Description |
|---|---|---|---|
| `--camera-id` | `int` | `0` | Webcam device index |
| `--width` | `int` | `640` | Capture frame width |
| `--height` | `int` | `480` | Capture frame height |
| `--detector` | `str` | `mediapipe` | Face detector backend (`mediapipe` or `yolo`) |
| `--confidence` | `float` | `0.7` | Minimum face detection confidence |
| `--padding` | `float` | `0.05` | Fractional bounding-box padding |
| `--clahe` / `--no-clahe` | `flag` | `False` | Toggle LAB-space CLAHE enhancement on face crops |
| `--arch` | `str` | `hsemotion_b0` | Fallback architecture for legacy raw `state_dict` checkpoints |
| `--checkpoint` | `str` | `dl_module/checkpoints/emotion_model.pth` | Path to `.pth` checkpoint |
| `--device` | `str` | `None` | Compute device (`cuda` or `cpu`; auto-selects when `None`) |
| `--temperature` | `float` | `1.0` | Softmax temperature scaling (`< 1.0` sharpens, `> 1.0` softens) |
| `--tta` / `--no-tta` | `flag` | `True` | Toggle horizontal-flip Test-Time Augmentation |
| `--ema-alpha` | `float` | `0.3` | EMA smoothing factor in `(0, 1]` (`1.0` disables smoothing) |

---

## Configuration Reference (`config.py`)

All runtime defaults live in [`config.py`](config.py):

- **CV:** `DETECTOR_TYPE="mediapipe"`, `DETECTION_CONFIDENCE=0.7`, `BBOX_PADDING=0.05`, `USE_CLAHE=False`, `CLAHE_CLIP_LIMIT=2.0`, `CLAHE_TILE_GRID_SIZE=(8, 8)`.
- **DL:** `MODEL_ARCH="hsemotion_b0"`, `CHECKPOINT_PATH="dl_module/checkpoints/emotion_model.pth"`, `TEMPERATURE=1.0`, `USE_TTA=True`, `EMA_ALPHA=0.3`, `DEVICE=None`.
- **Capture & Labels:** `CAMERA_INDEX=0`, `CAMERA_WIDTH=640`, `CAMERA_HEIGHT=480`, `CLASS_NAMES=["Negative", "Neutral", "Positive"]`.

---

## Dependency Pinning & Troubleshooting

Three version constraints in `requirements.txt` are **intentional** — avoid upgrading them blindly:

| Package Constraint | Reason |
|---|---|
| `mediapipe==0.10.5` | Prevents Windows lazy-loading C++ DLL crashes seen in newer releases |
| `timm==0.9.16` | Guarantees exact `state_dict` key compatibility for HSEmotion checkpoints between Colab and local inference |
| `streamlit>=1.35.0,<1.61.0` | Newer Streamlit versions require `protobuf>=5.26.1`, which conflicts with `mediapipe==0.10.5` (`protobuf<4`) |

Common issues:
- **Camera fails to open:** Try `--camera-id 1` or close other apps holding the webcam.
- **No face detected:** Lower `--confidence` (e.g., `0.5`), improve lighting, or try `--clahe`.
- **CUDA Out of Memory during training:** Pass `--batch-size 16` or `--batch-size 8` to `train.py`.
- **Over/under-confident probabilities:** Adjust `--temperature` (below `1.0` to sharpen, above `1.0` to soften).
