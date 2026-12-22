<p align="center">
  <img src="assets/hero-banner.svg" alt="Smart QA System for Customer Service" width="100%"/>
</p>

<p align="center">
  <a href="#quick-start"><img src="https://img.shields.io/badge/Quick_Start-10B981?style=for-the-badge&logo=rocket&logoColor=white" alt="Quick Start"/></a>
  <a href="#how-the-pipeline-works"><img src="https://img.shields.io/badge/Pipeline-38BDF8?style=for-the-badge&logo=diagramsdotnet&logoColor=white" alt="Pipeline"/></a>
  <a href="#downloads"><img src="https://img.shields.io/badge/Download_Model-F59E0B?style=for-the-badge&logo=googledrive&logoColor=white" alt="Download Model"/></a>
  <a href="PROJECT_DOCUMENTATION.md"><img src="https://img.shields.io/badge/Arabic_Docs-8B5CF6?style=for-the-badge&logo=readme&logoColor=white" alt="Arabic Docs"/></a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch"/>
  <img src="https://img.shields.io/badge/OpenCV-4.8%2B-5C3EE8?style=flat-square&logo=opencv&logoColor=white" alt="OpenCV"/>
  <img src="https://img.shields.io/badge/MediaPipe-0.10.5-008080?style=flat-square" alt="MediaPipe"/>
  <img src="https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?style=flat-square&logo=streamlit&logoColor=white" alt="Streamlit"/>
  <img src="https://img.shields.io/badge/Val_Macro--F1-90.02%25-10B981?style=flat-square" alt="F1"/>
</p>

A real-time **facial emotion recognition & sentiment dashboard** for **Customer Service QA**.  
It splits **Computer Vision (`cv_module`)** and **Deep Learning (`dl_module`)** with **zero cross-imports**, so each module runs and tests independently.

---

## How the Pipeline Works

<p align="center">
  <img src="assets/pipeline.svg" alt="Animated End-to-End Pipeline" width="100%"/>
</p>

In short, every frame flows through 5 steps:
1. **Capture** a webcam frame or uploaded image.
2. **Detect & Crop** faces with **MediaPipe** (or optional **YOLOv8-Face**), add 5% padding, and optionally apply **LAB-space CLAHE**.
3. **Classify** into **Negative / Neutral / Positive** using **`hsemotion_b0`** + horizontal-flip **TTA** + Temperature Scaling.
4. **Smooth** probabilities over time with **EMA** (`α = 0.3`) so labels don't flicker.
5. **Display** a live Sentiment Score `[-100, +100]` on **Streamlit + Plotly** (`app.py`) or **OpenCV HUD** (`main.py`).

$$\text{Sentiment Score} = (P_{\text{Positive}} - P_{\text{Negative}}) \times 100$$

| Class | Emotions Merged | Score Range | Color |
|---|---|---|---|
| **Positive** | Happy, Surprise | `> +25` | Green |
| **Neutral** | Neutral | `-25` to `+25` | Amber |
| **Negative** | Angry, Sad, Fear, Disgust | `< -25` | Red |

---

## Quick Start

```bash
# 1. Clone & install
git clone https://github.com/Mohamed-3M-Nouman/Smart-QA-System-for-Customer-Service.git
cd Smart-QA-System-for-Customer-Service
python -m venv venv && source venv/bin/activate   # Windows: .\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

2. **Download `emotion_model.pth`** from [Downloads](#downloads) below and place it at:
   ```text
   dl_module/checkpoints/emotion_model.pth
   ```

3. **Run your interface:**
   ```bash
   streamlit run app.py     # Interactive web dashboard (live cam + image upload)
   python main.py           # Fast OpenCV live HUD
   ```

---

## Downloads

Large files are excluded from Git via `.gitignore` and hosted on Google Drive:

| Asset | Size | Description | Link |
|---|---|---|---|
| **`emotion_model.pth`** | ~15.6 MB | Trained `hsemotion_b0` model (**90.02%** Macro-F1 / **90.76%** Acc) | [Download](https://drive.google.com/file/d/1X1xVCzimwXlS45mclK_w4n1CNstzrqog/view?usp=sharing) |
| **`colab_code.zip`** | ~53 KB | `shared/` + `dl_module/` bundle for Google Colab | [Download](https://drive.google.com/file/d/1B-jQKIlmTuWbCCYW5rGrLrYcd4zIerpi/view?usp=sharing) |
| **Release Folder** | — | Folder with both assets | [Open Drive](https://drive.google.com/drive/folders/1uKhE6qhBoHavCyOaXyCPyRsQd9gLQbHm) |

---

## Interactive Details

Click any section below to expand:

<details>
<summary><b>Standalone Module Tests (Run CV or DL alone)</b></summary>
<br>

```bash
# Computer Vision only (zero PyTorch loaded)
python -m cv_module --detector mediapipe --clahe

# Deep Learning only on one image (zero OpenCV/MediaPipe loaded)
python -m dl_module --image path/to/face.jpg
```

</details>

<details>
<summary><b>Training Pipeline (Local / Google Colab)</b></summary>
<br>

Colab notebook link: [`train colab.txt`](train%20colab.txt)

1. Prepare a 3-class `ImageFolder` dataset (`Negative/`, `Neutral/`, `Positive/` under `train/` and `val/` or `test/`):
   ```bash
   python -m dl_module.training.data
   python -m dl_module.training.prepare_data
   ```
2. Train with **2-stage fine-tuning + AMP** (saves best checkpoint by **Val Macro-F1**):
   ```bash
   python -m dl_module.training.train \
     --arch hsemotion_b0 \
     --data-dir path/to/dataset \
     --pretrained-weights path/to/enet_b0_8_best_vgaf.pt \
     --epochs 20 --freeze-epochs 5 --finetune-lr 1e-4 \
     --loss ce --weight-mode sqrt --label-smoothing 0.1
   ```
- **Stage 1:** Backbone frozen, trains classifier head (`AdamW`, `lr=1e-3`).
- **Stage 2:** Unfreezes backbone (or last N blocks via `--unfreeze-blocks`) with `CosineAnnealingLR`.
- **Imbalance tools:** `sqrt` / `inverse` class weights, `label_smoothing`, and `FocalLoss` (`--loss focal`).
- **Supported backbones:** `hsemotion_b0` *(active)*, `hsemotion_b2`, `efficientnet_b0`, `convnext_tiny`, `custom_cnn`.

</details>

<details>
<summary><b>Active Model & Configuration Defaults (<code>config.py</code>)</b></summary>
<br>

| Setting | Default | Notes |
|---|---|---|
| `DETECTOR_TYPE` | `mediapipe` | Switch to `yolo` (requires `ultralytics` + `huggingface_hub`) |
| `DETECTION_CONFIDENCE` | `0.7` | Min face confidence |
| `BBOX_PADDING` | `0.05` | 5% crop margin |
| `USE_CLAHE` | `False` | Optional LAB lightness contrast boost |
| `MODEL_ARCH` | `hsemotion_b0` | Checkpoint metadata: `224×224` RGB, `grayscale=False` |
| `TEMPERATURE` | `1.0` | `< 1.0` sharpens, `> 1.0` softens Softmax |
| `USE_TTA` | `True` | Averages original + flipped logits |
| `EMA_ALPHA` | `0.3` | Temporal smoothing (`1.0` disables) |

Override any setting at runtime:
```bash
python main.py --camera-id 0 --confidence 0.8 --clahe --temperature 0.8 --ema-alpha 0.25 --no-tta
```

</details>

<details>
<summary><b>Project Structure</b></summary>
<br>

```text
├── app.py                   # Streamlit + Plotly dashboard (Live Camera & Image Upload)
├── main.py                  # OpenCV live HUD + EmotionEMASmoother
├── config.py                # Centralized defaults
├── requirements.txt         # Pinned dependencies
├── train colab.txt          # Google Colab notebook URL
├── PROJECT_DOCUMENTATION.md # Detailed Arabic guide
├── assets/                  # Animated README SVGs
├── shared/schemas.py        # FaceDetection & EmotionPrediction contracts
├── cv_module/               # MediaPipe / YOLOv8-Face + LAB CLAHE (no PyTorch)
└── dl_module/               # EmotionClassifier, backbones & training (no OpenCV)
```

</details>

<details>
<summary><b>Pinned Versions & Troubleshooting</b></summary>
<br>

Keep these constraints intact when installing:

| Package | Why it's pinned |
|---|---|
| `mediapipe==0.10.5` | Avoids Windows C++ DLL crashes in newer releases |
| `timm==0.9.16` | Matches HSEmotion `state_dict` keys between Colab and local inference |
| `streamlit>=1.35.0,<1.61.0` | Avoids `protobuf>=5` conflict with `mediapipe==0.10.5` (`protobuf<4`) |

- **Camera won't open?** Try `--camera-id 1` or close apps using the webcam.
- **No face detected?** Lower `--confidence` to `0.5` or enable `--clahe`.
- **CUDA OOM in training?** Use `--batch-size 16` or `--batch-size 8`.

</details>

---

<p align="center">
  📖 Want the full deep-dive in Arabic? Read <a href="PROJECT_DOCUMENTATION.md"><b>PROJECT_DOCUMENTATION.md</b></a>
</p>
