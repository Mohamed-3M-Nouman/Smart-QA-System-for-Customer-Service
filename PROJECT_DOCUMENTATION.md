# الدليل الشامل لمشروع Smart QA System for Customer Service

هذا الملف يقدم شرحًا تفصيليًا لكل فولدر وملف في المشروع، وعلاقات الاستدعاء بين الملفات (مين بينده مين)، مع تركيز عميق على جزء **الكمبيوتر فيجن (Computer Vision)**، وكيف تم **تجهيز البيانات (Data Processing)** و**تدريب الموديل (Model Training)**.

> **ملاحظة:** تم استخراج جميع المعلومات والأرقام في هذا الملف مباشرةً من الكود الحالي وملف الـ checkpoint الفعلي `dl_module/checkpoints/emotion_model.pth`، لأن ملف `README.md` أقدم نسبيًا من التحديثات الأخيرة.

---

## 1. النظرة العامة والمعمارية (System Architecture)

النظام عبارة عن تطبيق **Real-Time Facial Emotion Recognition** مخصص لمراقبة جودة خدمة العملاء (QA) عبر تصنيف مشاعر الوجه إلى 3 فئات:
- **Positive** (سعيد / راضٍ / متفاجئ)
- **Neutral** (محايد / هادئ)
- **Negative** (غاضب / حزين / خائف / مستاء)

### مبدأ الفصل التام (Zero Cross-Imports / Decoupled Architecture)
تم تصميم المشروع بحيث يكون كل موديول مستقل تمامًا وقابل للتشغيل والاختبار بمفرده:
1. **`cv_module`**: مسؤول عن الكاميرا واكتشاف الوجوه وتحسينها. **لا يستورد** `torch` ولا `torchvision` ولا `dl_module`.
2. **`dl_module`**: مسؤول عن التصنيف والتدريب. **لا يستورد** `cv2` ولا `mediapipe` ولا `cv_module`.
3. **`shared`**: يحتوي فقط على عقود البيانات (`FaceDetection` و `EmotionPrediction`) التي يمر بها الناتج بين الموديولين.
4. **`main.py` و `app.py`**: طبقة التنسيق (Orchestrators) التي تجمع الموديولين معًا وتعرض النتائج للمستخدم.

```mermaid
flowchart LR
    CAM["الكاميرا / الفيديو (BGR Frame)"] --> ORCH["main.py أو app.py"]
    ORCH --> CV["cv_module.FacePipeline"]
    CV --> DET["Detector: MediaPipe / YOLO"]
    DET --> ENH["FaceEnhancer (CLAHE اختياري)"]
    ENH -->|"list[FaceDetection] (RGB Crop)"| ORCH
    ORCH --> DL["dl_module.EmotionClassifier"]
    DL --> MODEL["PyTorch Model (hsemotion_b0)"]
    MODEL -->|"EmotionPrediction (Label + Probs)"| ORCH
    ORCH --> EMA["EmotionEMASmoother"]
    EMA --> UI["OpenCV HUD / Streamlit Dashboard"]
```

---

## 2. شجرة المشروع الكاملة

```text
Smart QA System for Customer Service/
├── config.py                                  # الإعدادات المركزية للنظام
├── main.py                                    # Orchestrator للعرض المباشر بـ OpenCV
├── app.py                                     # Dashboard تفاعلي بـ Streamlit & Plotly
├── requirements.txt                           # المكتبات وإصداراتها المثبتة
├── train colab.txt                            # رابط Notebook التدريب على Google Colab
├── README.md                                  # التوثيق الأصلي للمشروع (أقدم من الكود الحالي)
├── fer2013.rar / fer2013_3classes.rar         # أرشيفات الداتاسيت
├── colab_code.zip                             # نسخة مضغوطة من الكود للرفع على Colab
│
├── shared/                                    # عقود البيانات المشتركة
│   ├── __init__.py
│   └── schemas.py                             # FaceDetection & EmotionPrediction
│
├── cv_module/                                 # موديول الكمبيوتر فيجن (بدون PyTorch)
│   ├── __init__.py
│   ├── __main__.py                            # CLI مستقل لاختبار الـ Face Detection
│   ├── base.py                                # الواجهة المجردة BaseFaceDetector
│   ├── factory.py                             # مصنع الـ Detectors (create_detector)
│   ├── pipeline.py                            # FacePipeline (يربط الـ Detector بالـ Enhancer)
│   ├── detectors/
│   │   ├── __init__.py
│   │   ├── mediapipe_detector.py              # كاشف الوجوه الأساسي (MediaPipe 0.10.5)
│   │   └── yolo_detector.py                   # كاشف الوجوه الاختياري (YOLOv8)
│   └── preprocessors/
│       ├── __init__.py
│       └── enhancer.py                        # تحسين التباين باستخدام CLAHE في LAB space
│
└── dl_module/                                 # موديول الديب ليرنينج (بدون OpenCV/MediaPipe)
    ├── __init__.py
    ├── __main__.py                            # CLI مستقل لتصنيف صورة واحدة
    ├── classifier.py                          # محرك الاستنتاج EmotionClassifier
    ├── checkpoints/
    │   └── emotion_model.pth                  # الموديل المدرب الفعلي (hsemotion_b0)
    ├── models/
    │   ├── __init__.py
    │   ├── factory.py                         # مصنع الموديلات (create_model)
    │   ├── face_backbone.py                   # HSEmotionModel (b0 / b2 عبر timm)
    │   ├── efficientnet.py                    # EfficientNetEmotionModel (B0)
    │   ├── convnext.py                        # ConvNeXtEmotionModel (Tiny)
    │   └── custom_cnn.py                      # CustomEmotionCNN (من الصفر)
    └── training/
        ├── __init__.py
        ├── data.py                            # تحميل داتاسيت FER-2013 من Kaggle
        ├── prepare_data.py                    # تحويل 7 فئات إلى 3 فئات
        ├── losses.py                          # FocalLoss
        └── train.py                           # سكربت التدريب والتقييم الكامل
```

---

## 3. شرح ملفات الـ Root

### 3.1 `config.py`
ملف الإعدادات المركزية الوحيد للنظام، لا يستورد أي ملف آخر من المشروع.
- **إعدادات Computer Vision:**
  - `DETECTOR_TYPE = "mediapipe"`
  - `DETECTION_CONFIDENCE = 0.7`
  - `BBOX_PADDING = 0.05` (إضافة 5% هامش حول الوجه)
  - `USE_CLAHE = False`
  - `CLAHE_CLIP_LIMIT = 2.0`
  - `CLAHE_TILE_GRID_SIZE = (8, 8)`
- **إعدادات Deep Learning:**
  - `MODEL_ARCH = "hsemotion_b0"`
  - `CHECKPOINT_PATH = "dl_module/checkpoints/emotion_model.pth"`
  - `TEMPERATURE = 1.0` (معامل Temperature Scaling على الـ logits)
  - `USE_TTA = True` (تفعيل Test-Time Augmentation بالقلب الأفقي)
  - `EMA_ALPHA = 0.3` (معامل تنعيم التوقعات الزمني)
  - `DEVICE = None` (اختيار تلقائي: `cuda` إن وجد وإلا `cpu`)
- **إعدادات الكاميرا والعرض:**
  - `CAMERA_INDEX = 0`، أبعاد `640 × 480`.
  - `CLASS_NAMES = ["Negative", "Neutral", "Positive"]`.
  - `EMOTION_COLORS_BGR`: أخضر للموجب، أصفر/سماوي للـ Neutral (BGR)، أحمر للسالب.

### 3.2 `main.py`
نقطة التشغيل الرئيسية لواجهة **OpenCV** المباشرة.
- **بينده:** `config`، `cv_module.FacePipeline`، `dl_module.EmotionClassifier`، `shared.schemas.EmotionPrediction`.
- **أهم مكوناته:**
  - `EmotionEMASmoother`: يطبق **Exponential Moving Average** على احتمالات الفئات عبر الفريمات لمنع "رعشة" التوقع من فريم لآخر:
    $$P_{\text{smooth}}(t) = \alpha \cdot P_{\text{new}}(t) + (1 - \alpha) \cdot P_{\text{smooth}}(t-1)$$
    ثم يعيد تطبيع (normalize) المجموع ليصبح `1.0`، ويعمل `reset()` فور اختفاء الوجه.
  - `draw_face_annotation`: يرسم مربع الوجه وشريطًا علويًا باسم المشاعر ونسبة الثقة.
  - `draw_hud`: يرسم شريطًا شفافًا أعلى الشاشة فيه الـ FPS ونسب الثلاث فئات للوجه الأساسي (الأكبر مساحةً).
  - `parse_args()`: يسمح بتمرير overrides لأي إعداد في `config.py` من الـ CLI.

### 3.3 `app.py`
واجهة Dashboard تفاعلية مبنية بـ **Streamlit** و **Plotly**.
- **بينده:** `config`، `cv_module.FacePipeline`، `dl_module.EmotionClassifier`، `main.EmotionEMASmoother`، `shared.schemas`.
- **أهم وظائفه:**
  - `compute_sentiment_score(probs)`: يحول الاحتمالات إلى مقياس مستمر من `-100` إلى `+100`:
    $$\text{Score} = (P_{\text{Positive}} - P_{\text{Negative}}) \times 100$$
  - `sentiment_polarity_label(score)`: يقسم الدرجة إلى `Positive` (> 25)، `Negative` (< -25)، أو `Neutral`.
  - `append_history_sample()`: يحتفظ بآخر `300` قراءة في تاريخ الجلسة (`MAX_HISTORY_SAMPLES = 300`).
  - `compute_session_stats()`: يحسب عدد القراءات، متوسط الـ sentiment، ونسب كل فئة.

### 3.4 `requirements.txt`
ملاحظات مهمة حول الإصدارات المثبتة:
- `timm==0.9.16`: مثبت عمدًا لضمان تطابق أسماء مفاتيح `state_dict` الخاصة بأوزان HSEmotion بين Colab والجهاز المحلي.
- `mediapipe==0.10.5`: مثبت عمدًا لتجنب أعطال تحميل مكتبات C++ DLL على Windows في الإصدارات الأحدث.
- `streamlit>=1.35.0,<1.61.0`: مقيد بأقل من `1.61.0` لأن الإصدارات الأعلى تتطلب `protobuf>=5.26.1` وهو يتعارض مع `mediapipe==0.10.5` الذي يحتاج `protobuf<4`.

---

## 4. فولدر `shared/` (عقود البيانات)

### `shared/schemas.py` و `shared/__init__.py`
لا يستورد أي ملف من المشروع (يعتمد فقط على `dataclasses` و `numpy`).

- **`FaceDetection`**:
  - `bbox: tuple[int, int, int, int]` ← إحداثيات المربع بصيغة `(x, y, width, height)` بالبكسل بعد الـ padding والـ clamping.
  - `crop_rgb: np.ndarray` ← صورة الوجه المقصوصة بصيغة **RGB** (نسخة مستقلة `.copy()`).
  - `confidence: float` ← درجة ثقة الـ detector في وجود وجه.
- **`EmotionPrediction`**:
  - `label: str` ← اسم المشاعر الأعلى احتمالًا.
  - `confidence: float` ← قيمة أعلى احتمال (بين `0.0` و `1.0`).
  - `probabilities: dict[str, float]` ← قاموس احتمالات كل الفئات.

---

## 5. فولدر `cv_module/` (الكمبيوتر فيجن — شرح تفصيلي)

هذا الموديول هو خط المعالجة الأول لكل فريم قادم من الكاميرا، ويضمن عدم تحميل PyTorch نهائيًا.

### 5.1 الملفات الأساسية في `cv_module/`

| الملف | الدور | بينده إيه؟ |
|---|---|---|
| `cv_module/base.py` | كلاس مجرد `BaseFaceDetector` يفرض دالة `detect(frame_bgr) -> list[FaceDetection]` ودالة `close()` ودعم `with` statement. | `shared.schemas.FaceDetection` |
| `cv_module/factory.py` | دالة `create_detector(name, **kwargs)`: تختار بين `"mediapipe"`/`"mp"` أو `"yolo"`/`"yolov8"` باستخدام **Lazy Import** حتى لا تُستدعى مكتبات `ultralytics` أو `huggingface_hub` إلا عند استخدام YOLO. | `cv_module.base` + lazy import لـ `detectors/*` |
| `cv_module/pipeline.py` | كلاس `FacePipeline`: يجمع بين `BaseFaceDetector` و `FaceEnhancer` (اختياري عند `use_clahe=True`). يوفر `process(frame_bgr)` لإرجاع كل الوجوه و `process_primary(frame_bgr)` لإرجاع **أكبر وجه مساحةً** (`w * h`). | `base.py`, `factory.py`, `preprocessors/enhancer.py`, `shared.schemas` |
| `cv_module/__main__.py` | أداة CLI مستقلة لاختبار الكاميرا واكتشاف الوجوه بدون PyTorch (`python -m cv_module`). | `config`, `cv_module.pipeline.FacePipeline` |

### 5.2 الـ Detectors (`cv_module/detectors/`)

#### أ) `mediapipe_detector.py` — `MediaPipeFaceDetector` (الافتراضي)
يعتمد على `mp.solutions.face_detection.FaceDetection`:
- المعاملات:
  - `min_detection_confidence = 0.7`: الحد الأدنى لقبول الوجه.
  - `model_selection = 0`: نموذج المدى القريب (≤ 2 متر)، مثالي لكاميرات اللابتوب وخدمة العملاء. (`1` للمدى الكامل ≤ 5 أمتار).
  - `padding = 0.12` افتراضيًا في الكلاس (ويمرر له `0.05` من `config.py`).

#### ب) `yolo_detector.py` — `YoloFaceDetector` (بديل اختياري)
- يقوم بعمل lazy import لـ `huggingface_hub.hf_hub_download` و `ultralytics.YOLO`.
- يحمل أوزان `arnabdhar/YOLOv8-Face-Detection` (`model.pt`).
- يستخرج المربعات بصيغة `xyxy` ويحولها إلى `(x1, y1, w, h)` بنفس منطق الـ padding والـ clamping.

### 5.3 المحسّن البصري (`cv_module/preprocessors/enhancer.py`)

كلاس `FaceEnhancer` يطبق **CLAHE** (*Contrast Limited Adaptive Histogram Equalization*):
- **لماذا نستخدم مساحة الألوان `LAB` وليس `RGB`؟**
  - في `RGB` القنوات الثلاث تحمل معلومات اللون والإضاءة معًا، فلو طبقنا تساوي الهيستوجرام مباشرة ستتشوه ألوان البشرة.
  - في `LAB`:
    - قناة **`L`** = الإضاءة (Lightness) فقط.
    - قناتا **`a` و `b`** = معلومات الألوان فقط.
- **الخطوات داخل `enhance(crop_rgb)`:**
  1. تحويل الـ crop من `RGB → LAB`.
  2. فصل القنوات: `l_chan, a_chan, b_chan = cv2.split(lab)`.
  3. تطبيق `cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))` على `l_chan` فقط.
  4. إعادة دمج القنوات: `(l_eq, a_chan, b_chan)`.
  5. تحويل الناتج من `LAB → RGB`.

### 5.4 مسار معالجة الفريم الواحد خطوة بخطوة

```mermaid
flowchart TD
    A["فريم الكاميرا BGR (H x W x 3)"] --> B["تحويل اللون: BGR → RGB"]
    B --> C["تشغيل MediaPipe FaceDetection"]
    C --> D{"هل تم اكتشاف وجوه؟"}
    D -- لا --> E["إرجاع قائمة فارغة []"]
    D -- نعم --> F["تحويل الإحداثيات النسبية إلى بكسلات (x, y, w, h)"]
    F --> G["إضافة Bounding Box Padding:\npad_x = round(w * padding), pad_y = round(h * padding)"]
    G --> H["Clamping داخل حدود الصورة:\nx1=max(0, x-pad_x), y1=max(0, y-pad_y)\nx2=min(iw, x+w+pad_x), y2=min(ih, y+h+pad_y)"]
    H --> I["قص الوجه من صورة RGB مع .copy()"]
    I --> J{"هل use_clahe مفعل؟"}
    J -- نعم --> K["FaceEnhancer: RGB → LAB → CLAHE على L → RGB"]
    J -- لا --> L["استخدام الـ RGB crop كما هو"]
    K --> M["بناء FaceDetection(bbox, crop_rgb, confidence)"]
    L --> M
```

---

## 6. فولدر `dl_module/` (الديب ليرنينج والاستنتاج)

### 6.1 محرك الاستنتاج: `dl_module/classifier.py`
كلاس `EmotionClassifier` يدير دورة حياة الموديل أثناء الـ Inference:
1. **تحديد الجهاز (Device):** يستخدم `device` الممرر أو يختار `cuda` تلقائيًا إن توفر وإلا `cpu`.
2. **تحميل الـ Checkpoint بـ `weights_only=True`:**
   - إذا كان الملف **metadata-rich dictionary** (يحتوي على `"model_state_dict"`): يقرأ تلقائيًا `arch`، `class_names`، `img_size`، `mean`، `std`، و `grayscale`.
   - إذا كان **legacy raw `state_dict`**: يستخدم القيم الافتراضية (`img_size=224`, `grayscale=True`, ImageNet stats).
3. **بناء الـ Transform Pipeline:**
   - `Resize((img_size, img_size))`
   - `Grayscale(num_output_channels=3)` (فقط لو `grayscale=True`)
   - `ToTensor()`
   - `Normalize(mean, std)`
4. **تنفيذ التوقع (`predict`):**
   - تحويل الصورة إلى `PIL.Image` بصيغة `RGB`.
   - تحت `torch.inference_mode()`:
     - لو **`use_tta=True`**: يجهز دفعة من صورتين (الأصلية + مقلوبة أفقيًا بـ `torch.flip(..., dims=[-1])`) ويأخذ **متوسط الـ logits**.
     - لو **`use_tta=False`**: يمرر الصورة الأصلية فقط.
   - **Temperature Scaling:** يقسم الـ logits على `temperature` ثم يطبق `torch.softmax`:
     - `temperature < 1.0` ← يجعل التوزيع أحدّ (أكثر ثقة).
     - `temperature > 1.0` ← يجعل التوزيع أنعم.
     - `temperature = 1.0` (الافتراضي الحالي) ← Softmax قياسي.
   - يرجع كائن `EmotionPrediction`.

### 6.2 `dl_module/__main__.py`
CLI مستقل لاختبار تصنيف صورة ثابتة دون الحاجة لـ OpenCV أو MediaPipe (`python -m dl_module --image face.jpg`).

### 6.3 المعماريات المتوفرة في `dl_module/models/`

| الملف | الكلاس | الاسم في `factory.py` | التفاصيل |
|---|---|---|---|
| `face_backbone.py` | `HSEmotionModel` | `hsemotion_b0`, `hsemotion_b2` | مبني بـ `timm` (`tf_efficientnet_b0.ns_jft_in1k` / `b2`). مصمم لتحميل أوزان **HSEmotion** المدربة على وجوه (VGGFace2 + AffectNet) عبر `load_face_pretrained_weights()` التي تستبعد الـ head وتشترط تطابق **≥ 90%** من مفاتيح الـ backbone. يدعم `freeze_backbone()` و `unfreeze_backbone(last_n_blocks)`. |
| `efficientnet.py` | `EfficientNetEmotionModel` | `efficientnet_b0` | `torchvision.models.efficientnet_b0` مع استبدال الـ classifier بـ `Dropout + Linear`. يدعم الـ 2-stage fine-tuning. |
| `convnext.py` | `ConvNeXtEmotionModel` | `convnext_tiny` | `torchvision.models.convnext_tiny` مع استبدال `classifier[2]` بـ `Dropout + Linear`. يدعم الـ 2-stage fine-tuning. |
| `custom_cnn.py` | `CustomEmotionCNN` | `custom_cnn` | شبكة CNN من الصفر: 4 بلوكات (`Conv2d → BatchNorm2d → ReLU → MaxPool2d`) بقنوات `3 → 32 → 64 → 128 → 256`، ثم `Flatten` → `Linear(256×14×14, 512) → ReLU → Dropout(0.5) → Linear(512, num_classes)`. تتطلب مقاس دخل ثابت `224 × 224`. |
| `factory.py` | `create_model()` | — | الدالة الموحدة لبناء أي معمارية من الأسماء السابقة. |

---

## 7. تجهيز البيانات والتدريب بالتفصيل (`dl_module/training/`)

### 7.1 تحميل البيانات: `data.py`
سكربت بسيط يحمل أحدث نسخة من داتاسيت `msambare/fer2013` باستخدام `kagglehub.dataset_download("msambare/fer2013")`.

### 7.2 إعادة تنظيم الكلاسات (7 → 3): `prepare_data.py`
يقوم بقراءة مجلدي `train` و `test` من FER-2013 ونسخ الصور إلى `fer2013_3classes/` وفق خريطة الدمج التالية:

| الكلاس الأصلي في FER-2013 | الكلاس الجديد في النظام |
|---|---|
| `happy`, `surprise` | **`Positive`** |
| `neutral` | **`Neutral`** |
| `angry`, `disgust`, `fear`, `sad` | **`Negative`** |

> **ملاحظة:** الفولدر الناتج يتطابق مع تنسيق `torchvision.datasets.ImageFolder` بحيث يرتب الكلاسات أبجديًا: `['Negative', 'Neutral', 'Positive']`.

### 7.3 دوال الخسارة: `losses.py`
يوفر `FocalLoss` لمعالجة عدم توازن الفئات والعينات الصعبة/الضوضائية:
$$\text{FL}(p_t) = \alpha \cdot w_t \cdot (1 - p_t)^{\gamma} \cdot \text{CE}(x, y)$$
حيث:
- $p_t = e^{-\text{CE}_{\text{unweighted}}}$ هي احتمالية الكلاس الصحيح.
- عند ارتفاع ثقة الموديل في عينة سهلة ($p_t \to 1$) يصبح العامل $(1 - p_t)^\gamma$ صغيرًا جدًا، فيركز الموديل طاقته على العينات الصعبة.
- يدعم تمرير `weight` لكل كلاس، والقيم الافتراضية في `train.py` هي `alpha=1.0, gamma=2.0`.

### 7.4 خط التدريب الكامل: `train.py`

#### أ) تحويلات الصور والـ Augmentation (`build_transforms`)
| المرحلة | الخطوات بالترتيب | السبب |
|---|---|---|
| **Train** | `RandomResizedCrop(img_size, scale=(0.8, 1.0))` | تنويع حجم وموقع الوجه داخل الإطار |
| **Train** | `RandomHorizontalFlip(p=0.5)` | مضاعفة التنوع باتجاه الوجه |
| **Train** | `RandomRotation(15)` | مقاومة ميلان الرأس حتى ±15° |
| **Train** | `ColorJitter(brightness=0.25, contrast=0.25, saturation=0.15)` | محاكاة تغيرات الإضاءة والكاميرات |
| **Train & Val** | `Grayscale(num_output_channels=3)` *(اختياري بـ `--grayscale`)* | للبيانات أحادية اللون مثل FER-2013 (يُغلق للبيانات الملونة مثل RAF-DB) |
| **Val** | `Resize((img_size, img_size))` | تقييم نظيف بدون عشوائية |
| **Train & Val** | `ToTensor()` → `Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])` | توحيد التوزيع ليطابق ImageNet / HSEmotion |
| **Train** | `RandomErasing(p=0.25, scale=(0.02, 0.15))` | تدريب الموديل على تحمل الحجب الجزئي للوجه |

#### ب) موازنة الكلاسات (`compute_class_weights`)
تحسب الأوزان من عدد عينات كل كلاس في `train_dataset.targets` وتقوم بتطبيعها بحيث يصبح متوسطها `1.0`:
- `sqrt` *(الافتراضي)*: $w_c \propto 1 / \sqrt{n_c}$ — متوازن وأكثر استقرارًا.
- `inverse`: $w_c \propto 1 / n_c$ — أقوى مع الفروقات الكبيرة.
- `none`: بدون أوزان.

#### ج) استراتيجية الـ Loss
- `--loss ce` *(الافتراضي)*: `nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.1)`.
- `--loss focal`: `FocalLoss(alpha=1.0, gamma=2.0, weight=class_weights)`.

#### د) التدريب على مرحلتين (2-Stage Fine-Tuning)
يتفعل تلقائيًا عند تمرير `--pretrained` أو `--pretrained-weights` مع أي معمارية تدعم `freeze_backbone` و `unfreeze_backbone`:
1. **Stage 1 (`freeze_epochs`, افتراضي 5 epochs):**
   - تجميد كل الـ backbone وتدريب طبقة التصنيف (classifier head) فقط.
   - Optimizer: `AdamW(lr=1e-3, weight_decay=1e-4)` بدون scheduler.
2. **Stage 2 (بقية الـ epochs):**
   - فك تجميد كامل الـ backbone (أو آخر `unfreeze_blocks` بلوكات لو القيمة > 0).
   - Optimizer: `AdamW(lr=finetune_lr, weight_decay=1e-4)` (افتراضي `finetune_lr=1e-4`).
   - Scheduler: `CosineAnnealingLR(T_max=remaining_epochs)`.
- **تسريع الحساب:** يستخدم تلقائيًا **Automatic Mixed Precision (AMP)** (`torch.amp.autocast` + `GradScaler`) عند توفر CUDA GPU.
- **حجم الـ Batch الافتراضي:** `32` على CUDA و `8` على CPU.

#### هـ) التقييم واختيار أفضل Checkpoint
- في نهاية كل epoch، يتم حساب **Accuracy**، **Macro-F1**، **Per-Class F1**، و **Confusion Matrix** باستخدام NumPy فقط.
- يُحفظ الموديل في `emotion_model.pth` كلما تحسّن **`val_macro_f1`** (وليس الـ accuracy فقط، لتفادي تحيز الموديل تجاه الكلاس الأكبر).
- يحتوي الملف المحفوظ على:
  `model_state_dict`, `arch`, `class_names`, `img_size`, `mean`, `std`, `grayscale`, `best_val_f1`, `best_val_acc`.

#### و) أهم خيارات الـ CLI في `train.py`
| الخيار | القيمة الافتراضية | الوصف |
|---|---|---|
| `--arch` | `custom_cnn` | المعمارية (`custom_cnn`, `efficientnet_b0`, `convnext_tiny`, `hsemotion_b0`, `hsemotion_b2`) |
| `--epochs` | `15` | عدد الـ epochs الكلي |
| `--batch-size` | تلقائي (32 CUDA / 8 CPU) | حجم الـ batch |
| `--pretrained` | `False` | استخدام أوزان pretrained مدمجة |
| `--pretrained-weights` | `None` | مسار ملف أوزان HSEmotion خارجي `.pt` |
| `--data-dir` | تلقائي | مسار مجلد الداتا الذي يحتوي على `train/` و `val/` (أو `test/`) |
| `--img-size` | `224` | دقة الصورة المدخلة |
| `--grayscale` | `False` | تحويل الصور إلى رمادي 3 قنوات |
| `--freeze-epochs` | `5` | عدد epochs المرحلة الأولى |
| `--unfreeze-blocks` | `-1` | عدد البلوكات الأخيرة المفكوكة في المرحلة الثانية (`<= 0` يعني الكل) |
| `--finetune-lr` | `1e-4` | معدل التعلم في المرحلة الثانية |
| `--weight-mode` | `sqrt` | طريقة أوزان الكلاسات (`sqrt`, `inverse`, `none`) |
| `--loss` | `ce` | دالة الخسارة (`ce` أو `focal`) |
| `--label-smoothing` | `0.1` | معامل تنعيم الـ labels لـ CrossEntropyLoss |

### 7.5 بيانات الموديل الفعلي المحفوظ (`emotion_model.pth`)
تم فحص محتوى الـ metadata داخل الملف الحالي `dl_module/checkpoints/emotion_model.pth` مباشرةً:
- **`arch`:** `hsemotion_b0`
- **`class_names`:** `['Negative', 'Neutral', 'Positive']`
- **`img_size`:** `224`
- **`mean`:** `[0.485, 0.456, 0.406]`
- **`std`:** `[0.229, 0.224, 0.225]`
- **`grayscale`:** `False` (أي أنه مُدرّب على صور **RGB ملونة**)
- **`best_val_f1`:** `0.9001785731329734` (**90.02%**)
- **`best_val_acc`:** `0.9076305220883534` (**90.76%**)

---

## 8. ملخص العلاقات (مين بينده مين؟)

| الملف | يستدعي (Imports) | يُستدعى بواسطة |
|---|---|---|
| `shared/schemas.py` | `numpy` | `cv_module/base.py`, `pipeline.py`, `detectors/*`, `dl_module/classifier.py`, `main.py`, `app.py` |
| `config.py` | — | `main.py`, `app.py`, `cv_module/__main__.py`, `dl_module/__main__.py` |
| `cv_module/base.py` | `shared.schemas` | `factory.py`, `pipeline.py`, `detectors/*` |
| `cv_module/detectors/*` | `cv2`, `mediapipe`/`ultralytics`, `base.py`, `shared.schemas` | `cv_module/factory.py` (lazy) |
| `cv_module/preprocessors/enhancer.py` | `cv2`, `numpy` | `cv_module/pipeline.py` |
| `cv_module/pipeline.py` | `base.py`, `factory.py`, `enhancer.py`, `shared.schemas` | `main.py`, `app.py`, `cv_module/__main__.py` |
| `dl_module/models/*` | `torch`, `torchvision`/`timm` | `dl_module/models/factory.py` |
| `dl_module/classifier.py` | `torch`, `torchvision`, `PIL`, `models/factory.py`, `shared.schemas` | `main.py`, `app.py`, `dl_module/__main__.py` |
| `dl_module/training/losses.py` | `torch` | `dl_module/training/train.py` |
| `dl_module/training/train.py` | `models/factory.py`, `training/losses.py`, `torch`, `torchvision`, `numpy`, `tqdm` | سطر الأوامر / Colab |
| `main.py` | `config`, `cv_module.FacePipeline`, `dl_module.EmotionClassifier`, `shared.schemas` | المستخدم (أو استيراد `EmotionEMASmoother` في `app.py`) |
| `app.py` | `config`, `cv_module.FacePipeline`, `dl_module.EmotionClassifier`, `main.EmotionEMASmoother`, `plotly`, `streamlit` | Streamlit |

---

## 9. أوامر التشغيل السريعة

```powershell
# 1. تشغيل النظام المباشر (OpenCV HUD)
python main.py

# 2. تشغيل لوحة التحكم التفاعلية (Streamlit)
streamlit run app.py

# 3. اختبار الكمبيوتر فيجن فقط (بدون PyTorch)
python -m cv_module --clahe

# 4. اختبار الديب ليرنينج على صورة واحدة (بدون OpenCV/MediaPipe)
python -m dl_module --image path/to/face.jpg

# 5. مثال تدريب HSEmotion-B0 على مرحلتين
python -m dl_module.training.train `
  --arch hsemotion_b0 `
  --data-dir path/to/dataset `
  --pretrained-weights path/to/enet_b0_8_best_vgaf.pt `
  --epochs 20 --freeze-epochs 5 --finetune-lr 1e-4 `
  --loss ce --weight-mode sqrt --label-smoothing 0.1
```

---

## 10. اختلافات يجب الانتباه لها مقارنةً بـ `README.md`
ملف `README.md` الحالي لم يتم تحديثه ليشمل التطورات الأخيرة في الكود:
1. الموديل الفعلي المستخدم في `config.py` والـ checkpoint هو **`hsemotion_b0`** (وليس `custom_cnn`).
2. `TEMPERATURE` في `config.py` قيمته **`1.0`** (وليس `0.5`)، و `BBOX_PADDING` قيمته **`0.05`** (وليس `0.12`).
3. أُضيفت ميزات غير مذكورة في README: `app.py` (Streamlit)، `EmotionEMASmoother`، `USE_TTA=True`، `convnext.py`، و `face_backbone.py`.
