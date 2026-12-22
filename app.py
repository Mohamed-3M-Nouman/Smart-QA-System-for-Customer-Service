"""Smart QA System for Customer Service - Local Streamlit Dashboard."""

from __future__ import annotations

import base64
import html
import inspect
from pathlib import Path
import sys
import time
from typing import Any, Optional, Sequence

import cv2
import numpy as np
from PIL import Image
import plotly.graph_objects as go
import streamlit as st

import config
from cv_module import FacePipeline
from dl_module import EmotionClassifier
from main import EmotionEMASmoother
from shared.schemas import EmotionPrediction, FaceDetection

MAX_HISTORY_SAMPLES: int = 300
UI_UPDATE_INTERVAL_SEC: float = 0.25
LIVE_FRAME_INTERVAL_SEC: float = 1.0 / 25.0

CLASS_COLORS_HEX: dict[str, str] = {
    "Negative": "#EF4444",
    "Neutral": "#F59E0B",
    "Positive": "#10B981",
}

HistoryRow = tuple[float, float, str, float, float, float]


# ---------------------------------------------------------------------------
# Pure helper functions (importable without Streamlit runtime side effects)
# ---------------------------------------------------------------------------


def compute_sentiment_score(probs: dict[str, float]) -> float:
    """Compute a continuous sentiment score in [-100.0, +100.0].

    Maps:
        -100.0 -> fully Negative
           0.0 -> Neutral / balanced
        +100.0 -> fully Positive
    """
    positive = float(probs.get("Positive", 0.0))
    negative = float(probs.get("Negative", 0.0))
    score = (positive - negative) * 100.0
    return max(-100.0, min(100.0, score))


def sentiment_polarity_label(sentiment_score: float) -> str:
    """Return a concise polarity label for a sentiment score in [-100, +100]."""
    if sentiment_score > 25.0:
        return "Positive"
    if sentiment_score < -25.0:
        return "Negative"
    return "Neutral"


def append_history_sample(
    history: list[HistoryRow],
    elapsed_sec: float,
    prediction: EmotionPrediction,
    max_samples: int = MAX_HISTORY_SAMPLES,
) -> float:
    """Append a prediction sample to rolling session history and return sentiment score.

    Each history entry is stored as:
        (elapsed_sec, sentiment_score, label, p_neg, p_neu, p_pos)
    """
    probs = prediction.probabilities
    score = compute_sentiment_score(probs)
    row: HistoryRow = (
        round(float(elapsed_sec), 2),
        round(score, 2),
        str(prediction.label),
        float(probs.get("Negative", 0.0)),
        float(probs.get("Neutral", 0.0)),
        float(probs.get("Positive", 0.0)),
    )
    history.append(row)
    if max_samples > 0 and len(history) > max_samples:
        del history[:-max_samples]
    return score


def compute_session_stats(history: Sequence[HistoryRow]) -> dict[str, float]:
    """Compute aggregate session KPIs from the rolling sentiment history."""
    count = len(history)
    if count == 0:
        return {
            "count": 0.0,
            "avg_sentiment": 0.0,
            "pct_pos": 0.0,
            "pct_neu": 0.0,
            "pct_neg": 0.0,
        }

    avg_sentiment = sum(row[1] for row in history) / count
    pos_count = sum(1 for row in history if row[2] == "Positive")
    neu_count = sum(1 for row in history if row[2] == "Neutral")
    neg_count = sum(1 for row in history if row[2] == "Negative")

    return {
        "count": float(count),
        "avg_sentiment": avg_sentiment,
        "pct_pos": (pos_count / count) * 100.0,
        "pct_neu": (neu_count / count) * 100.0,
        "pct_neg": (neg_count / count) * 100.0,
    }


def draw_face_annotations(
    frame_bgr: np.ndarray,
    detections: Sequence[FaceDetection],
    predictions: Sequence[EmotionPrediction],
    copy: bool = False,
) -> np.ndarray:
    """Draw face bounding boxes and emotion labels using config.EMOTION_COLORS_BGR."""
    canvas = frame_bgr.copy() if copy else frame_bgr
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.65
    thickness = 2

    for det, pred in zip(detections, predictions):
        x, y, w, h = det.bbox
        color = config.EMOTION_COLORS_BGR.get(pred.label, (255, 255, 255))
        cv2.rectangle(canvas, (x, y), (x + w, y + h), color, 2)

        label_text = f"{pred.label} ({pred.confidence * 100:.1f}%)"
        (text_w, text_h), _ = cv2.getTextSize(label_text, font, font_scale, thickness)

        banner_y1 = max(0, y - text_h - 10)
        banner_y2 = y if y > text_h + 10 else text_h + 10
        cv2.rectangle(canvas, (x, banner_y1), (x + text_w + 10, banner_y2), color, -1)

        text_color = (0, 0, 0) if pred.label in ("Positive", "Neutral") else (255, 255, 255)
        text_y = max(text_h + 4, y - 5)
        cv2.putText(
            canvas,
            label_text,
            (x + 5, text_y),
            font,
            font_scale,
            text_color,
            thickness,
            cv2.LINE_AA,
        )

    return canvas


def build_sentiment_gauge(sentiment_score: float) -> go.Figure:
    """Build a Plotly sentiment gauge indicator ranging from -100 to +100."""
    clamped = max(-100.0, min(100.0, float(sentiment_score)))
    if clamped > 25.0:
        bar_color = CLASS_COLORS_HEX["Positive"]
    elif clamped < -25.0:
        bar_color = CLASS_COLORS_HEX["Negative"]
    else:
        bar_color = CLASS_COLORS_HEX["Neutral"]

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=clamped,
            number={
                "valueformat": "+.1f",
                "font": {"size": 36, "color": bar_color},
            },
            title={
                "text": "Live Sentiment Gauge<br><span style='font-size:12px;color:#94A3B8'>-100 Negative  |  0 Neutral  |  +100 Positive</span>",
                "font": {"size": 16, "color": "#E2E8F0"},
            },
            gauge={
                "axis": {
                    "range": [-100, 100],
                    "tickmode": "array",
                    "tickvals": [-100, -50, 0, 50, 100],
                    "ticktext": ["-100", "-50", "0", "+50", "+100"],
                    "tickfont": {"color": "#CBD5E1", "size": 11},
                    "tickcolor": "#64748B",
                },
                "bgcolor": "rgba(15, 23, 42, 0.35)",
                "borderwidth": 1,
                "bordercolor": "rgba(148, 163, 184, 0.25)",
                "bar": {"color": bar_color, "thickness": 0.28},
                "steps": [
                    {"range": [-100, -25], "color": "rgba(239, 68, 68, 0.28)"},
                    {"range": [-25, 25], "color": "rgba(245, 158, 11, 0.22)"},
                    {"range": [25, 100], "color": "rgba(16, 185, 129, 0.28)"},
                ],
                "threshold": {
                    "line": {"color": "#F8FAFC", "width": 3},
                    "thickness": 0.8,
                    "value": clamped,
                },
            },
        )
    )
    fig.update_layout(
        height=265,
        margin={"l": 24, "r": 24, "t": 58, "b": 12},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#E2E8F0"},
    )
    return fig


def build_probability_bar_chart(probs: dict[str, float]) -> go.Figure:
    """Build a compact horizontal bar chart for Negative, Neutral, and Positive probabilities."""
    labels = list(config.CLASS_NAMES)
    values = [max(0.0, min(100.0, float(probs.get(name, 0.0)) * 100.0)) for name in labels]
    colors = [CLASS_COLORS_HEX.get(name, "#38BDF8") for name in labels]

    fig = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker={
                "color": colors,
                "line": {"color": "rgba(255,255,255,0.12)", "width": 1},
            },
            text=[f"{val:.1f}%" for val in values],
            textposition="auto",
            insidetextanchor="end",
            textfont={"size": 12, "color": "#F8FAFC"},
            cliponaxis=False,
            hovertemplate="%{y}: %{x:.1f}%<extra></extra>",
        )
    )
    fig.update_layout(
        title={
            "text": "Class Probabilities",
            "font": {"size": 15, "color": "#E2E8F0"},
            "x": 0.0,
        },
        height=205,
        margin={"l": 12, "r": 46, "t": 38, "b": 24},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#E2E8F0"},
        xaxis={
            "range": [0, 100],
            "tickvals": [0, 25, 50, 75, 100],
            "ticksuffix": "%",
            "gridcolor": "rgba(148, 163, 184, 0.16)",
            "zeroline": False,
            "tickfont": {"color": "#94A3B8", "size": 11},
        },
        yaxis={
            "tickfont": {"color": "#E2E8F0", "size": 12},
            "fixedrange": True,
        },
        showlegend=False,
    )
    return fig


def build_sentiment_timeline(history: Sequence[HistoryRow]) -> go.Figure:
    """Build a Plotly sentiment timeline over session elapsed time with -100..+100 scale."""
    fig = go.Figure()

    # Subtle polarity zone shading and dashed neutral baseline
    fig.add_hrect(
        y0=0,
        y1=100,
        fillcolor="rgba(16, 185, 129, 0.09)",
        line_width=0,
        layer="below",
    )
    fig.add_hrect(
        y0=-100,
        y1=0,
        fillcolor="rgba(239, 68, 68, 0.09)",
        line_width=0,
        layer="below",
    )
    fig.add_hline(
        y=0,
        line_dash="dash",
        line_color="rgba(148, 163, 184, 0.75)",
        line_width=1.5,
    )

    if history:
        x_vals = [row[0] for row in history]
        y_vals = [row[1] for row in history]
        customdata = [
            [row[2], row[5] * 100.0, row[4] * 100.0, row[3] * 100.0]
            for row in history
        ]
        marker_colors = [
            CLASS_COLORS_HEX["Positive"]
            if score > 25.0
            else CLASS_COLORS_HEX["Negative"]
            if score < -25.0
            else CLASS_COLORS_HEX["Neutral"]
            for score in y_vals
        ]
        fig.add_trace(
            go.Scatter(
                x=x_vals,
                y=y_vals,
                mode="lines+markers" if len(history) <= 40 else "lines",
                name="Sentiment Score",
                line={"color": "#38BDF8", "width": 2.5, "shape": "spline", "smoothing": 0.4},
                marker={"size": 5, "color": marker_colors},
                customdata=customdata,
                hovertemplate=(
                    "Time: %{x:.1f}s<br>"
                    "Sentiment: %{y:+.1f}<br>"
                    "Emotion: %{customdata[0]}<br>"
                    "Pos: %{customdata[1]:.1f}% | Neu: %{customdata[2]:.1f}% | Neg: %{customdata[3]:.1f}%"
                    "<extra></extra>"
                ),
            )
        )
    else:
        fig.add_trace(
            go.Scatter(
                x=[],
                y=[],
                mode="lines",
                name="Sentiment Score",
                line={"color": "#38BDF8", "width": 2.5},
            )
        )
        fig.add_annotation(
            text="No sentiment samples yet — start the camera to record live telemetry.",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font={"size": 13, "color": "#94A3B8"},
        )

    fig.update_layout(
        height=290,
        margin={"l": 18, "r": 22, "t": 18, "b": 40},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15, 23, 42, 0.25)",
        font={"color": "#E2E8F0"},
        xaxis={
            "title": {"text": "Session Time (seconds)", "font": {"size": 12, "color": "#94A3B8"}},
            "gridcolor": "rgba(148, 163, 184, 0.14)",
            "zeroline": False,
            "tickfont": {"color": "#CBD5E1", "size": 11},
        },
        yaxis={
            "range": [-100, 100],
            "tickmode": "array",
            "tickvals": [-100, -50, 0, 50, 100],
            "ticktext": ["-100 Negative", "-50", "0 Neutral", "+50", "+100 Positive"],
            "gridcolor": "rgba(148, 163, 184, 0.16)",
            "zeroline": False,
            "fixedrange": True,
            "tickfont": {"color": "#CBD5E1", "size": 11},
        },
        showlegend=False,
        hovermode="x unified",
    )
    return fig


# ---------------------------------------------------------------------------
# Cached model loader (strictly keyed by checkpoint_path, arch, device)
# ---------------------------------------------------------------------------


@st.cache_resource(show_spinner="Loading emotion recognition model...")
def load_emotion_classifier(
    checkpoint_path: str,
    arch: str,
    device: Optional[str],
) -> EmotionClassifier:
    """Load and cache EmotionClassifier on GPU/CPU without reloading on UI changes."""
    return EmotionClassifier(
        checkpoint_path=checkpoint_path,
        arch=arch,
        device=device,
        temperature=config.TEMPERATURE,
        use_tta=config.USE_TTA,
    )


# ---------------------------------------------------------------------------
# Streamlit UI helpers (compatibility + session state + rendering)
# ---------------------------------------------------------------------------


def _supports_width_stretch(func: Any) -> bool:
    """Return True if Streamlit >= 1.50 and target function accepts width='stretch'."""
    try:
        parts = tuple(int(p) for p in st.__version__.split(".")[:2])
        return parts >= (1, 50) and "width" in inspect.signature(func).parameters
    except (AttributeError, ValueError, TypeError):
        return False


def _render_image(container: Any, image_rgb: np.ndarray, caption: Optional[str] = None, quality: int = 90) -> None:
    """Render a static RGB image inline as a base64 JPEG to avoid Streamlit media-cache 404s."""
    b64 = encode_frame_to_jpeg_base64(image_rgb, quality=quality)
    alt_text = html.escape(caption) if caption else "Image"
    caption_html = (
        f'<figcaption style="color:#94A3B8; font-size:0.85rem; margin-top:0.4rem; text-align:center;">'
        f"{html.escape(caption)}</figcaption>"
        if caption
        else ""
    )
    img_html = (
        f'<figure style="margin:0;">'
        f'<img src="data:image/jpeg;base64,{b64}" '
        f'style="width:100%; height:auto; border-radius:10px; display:block; background:#0f172a;" '
        f'alt="{alt_text}" />'
        f"{caption_html}"
        f"</figure>"
    )
    if callable(getattr(container, "html", None)):
        container.html(img_html)
    else:
        container.markdown(img_html, unsafe_allow_html=True)


def encode_frame_to_jpeg_base64(frame_rgb: np.ndarray, quality: int = 70) -> str:
    """Encode an RGB uint8 frame to a base64 JPEG string for inline HTML rendering."""
    frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
    ok, buffer = cv2.imencode(
        ".jpg",
        frame_bgr,
        [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)],
    )
    if not ok:
        raise ValueError("Failed to encode frame to JPEG.")
    return base64.b64encode(buffer.tobytes()).decode("ascii")


def _render_live_frame(container: Any, frame_rgb: np.ndarray, quality: int = 70) -> None:
    """Render a live video frame inline as a base64 JPEG to avoid media-cache 404s."""
    b64 = encode_frame_to_jpeg_base64(frame_rgb, quality=quality)
    img_html = (
        f'<img src="data:image/jpeg;base64,{b64}" '
        f'style="width:100%; aspect-ratio:4/3; object-fit:cover; '
        f'border-radius:10px; display:block; background:#0f172a;" '
        f'alt="Live Video Feed" />'
    )
    if callable(getattr(container, "html", None)):
        container.html(img_html)
    else:
        container.markdown(img_html, unsafe_allow_html=True)


def _render_plotly(container: Any, fig: go.Figure, key: Optional[str] = None) -> None:
    kwargs: dict[str, Any] = {"theme": None}
    if key is not None:
        kwargs["key"] = key
    if _supports_width_stretch(st.plotly_chart):
        kwargs["width"] = "stretch"
    else:
        kwargs["use_container_width"] = True
    if "config" in inspect.signature(st.plotly_chart).parameters:
        kwargs["config"] = {"displayModeBar": False}
    container.plotly_chart(fig, **kwargs)


def _render_button(
    container: Any,
    label: str,
    *,
    key: str,
    button_type: str = "secondary",
    on_click: Any = None,
) -> bool:
    kwargs: dict[str, Any] = {"key": key, "type": button_type, "on_click": on_click}
    if _supports_width_stretch(st.button):
        kwargs["width"] = "stretch"
    else:
        kwargs["use_container_width"] = True
    return bool(container.button(label, **kwargs))


def _init_session_state() -> None:
    """Ensure all dashboard session state keys are initialized."""
    defaults: dict[str, Any] = {
        "camera_running": False,
        "history": [],
        "session_start_time": None,
        "ema_smoother": EmotionEMASmoother(alpha=config.EMA_ALPHA),
        "last_prediction": None,
        "last_sentiment": 0.0,
        "last_fps": 0.0,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _toggle_camera() -> None:
    st.session_state["camera_running"] = not bool(st.session_state.get("camera_running", False))


def _reset_session() -> None:
    st.session_state["history"] = []
    st.session_state["session_start_time"] = None
    st.session_state["last_prediction"] = None
    st.session_state["last_sentiment"] = 0.0
    st.session_state["last_fps"] = 0.0
    smoother = st.session_state.get("ema_smoother")
    if isinstance(smoother, EmotionEMASmoother):
        smoother.reset()


def _inject_custom_css() -> None:
    st.markdown(
        """
        <style>
            .block-container {
                padding-top: 1.4rem;
                padding-bottom: 1.5rem;
            }
            div[data-testid="stMetric"] {
                background: rgba(30, 41, 59, 0.35);
                border: 1px solid rgba(148, 163, 184, 0.22);
                border-radius: 12px;
                padding: 0.85rem 1.05rem;
            }
            div[data-testid="stMetricLabel"] {
                font-size: 0.84rem;
                letter-spacing: 0.02em;
            }
            div[data-testid="stMetricValue"] {
                font-size: 1.65rem;
                font-weight: 700;
            }
            .qa-subtitle {
                color: #94A3B8;
                font-size: 0.95rem;
                margin-top: -0.6rem;
                margin-bottom: 1.0rem;
            }
            .qa-model-card {
                background: rgba(30, 41, 59, 0.40);
                border: 1px solid rgba(148, 163, 184, 0.22);
                border-radius: 10px;
                padding: 0.75rem 0.9rem;
                font-size: 0.84rem;
                line-height: 1.55;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _update_kpi_row(
    kpi_placeholders: Sequence[Any],
    prediction: Optional[EmotionPrediction],
    sentiment_score: float,
    history: Sequence[HistoryRow],
    fps: float,
    is_streaming: bool,
) -> None:
    stats = compute_session_stats(history)
    count = int(stats["count"])

    if prediction is not None:
        emotion_val = prediction.label
        emotion_delta = f"{prediction.confidence * 100:.1f}% confidence"
    else:
        emotion_val = "No Face"
        emotion_delta = "Awaiting detection"

    dist_delta = (
        f"{count} pts | {stats['pct_pos']:.0f}%+ / {stats['pct_neu']:.0f}%~ / {stats['pct_neg']:.0f}%-"
        if count > 0
        else "No samples recorded"
    )

    kpi_placeholders[0].metric(
        label="Current Emotion",
        value=emotion_val,
        delta=emotion_delta,
        delta_color="off",
    )
    kpi_placeholders[1].metric(
        label="Live FPS",
        value=f"{fps:.1f} FPS" if is_streaming else "0.0 FPS",
        delta=dist_delta,
        delta_color="off",
    )


def _render_live_camera_mode(
    classifier: EmotionClassifier,
    *,
    detector_type: str = config.DETECTOR_TYPE,
    camera_index: int,
    bbox_padding: float,
    ema_alpha: float,
    use_tta: bool,
    use_clahe: bool,
    detection_confidence: float,
) -> None:
    # Top KPI row (2 metric cards)
    kpi_cols = st.columns(2)
    kpi_placeholders = [col.empty() for col in kpi_cols]

    # Middle 2-column section: Left video feed (1.2), Right gauge + probability bars (1.0)
    left_col, right_col = st.columns([1.2, 1.0])
    with left_col:
        st.subheader("Live Video Feed")
        video_placeholder = st.empty()
        status_placeholder = st.empty()

    with right_col:
        gauge_placeholder = st.empty()
        probs_placeholder = st.empty()

    history: list[HistoryRow] = st.session_state["history"]
    last_prediction: Optional[EmotionPrediction] = st.session_state["last_prediction"]
    last_sentiment: float = float(st.session_state["last_sentiment"])
    last_fps: float = float(st.session_state["last_fps"])
    is_running: bool = bool(st.session_state["camera_running"])

    # Initial paint so KPIs and charts are always populated immediately
    initial_probs = (
        last_prediction.probabilities
        if last_prediction is not None
        else {name: 0.0 for name in config.CLASS_NAMES}
    )
    _update_kpi_row(
        kpi_placeholders,
        last_prediction,
        last_sentiment,
        history,
        last_fps,
        is_streaming=is_running,
    )
    init_gauge_fig = build_sentiment_gauge(last_sentiment)
    init_gauge_fig.update_layout(uirevision="live_gauge")
    _render_plotly(gauge_placeholder, init_gauge_fig)

    init_probs_fig = build_probability_bar_chart(initial_probs)
    init_probs_fig.update_layout(uirevision="live_probs")
    _render_plotly(probs_placeholder, init_probs_fig)

    if not is_running:
        video_placeholder.info(
            "Camera is stopped. Click **Start Camera** in the sidebar to begin real-time QA monitoring."
        )
        status_placeholder.caption("Standby — webcam device is released and unlocked.")
        return

    ema_smoother: EmotionEMASmoother = st.session_state["ema_smoother"]
    ema_smoother.alpha = float(ema_alpha)

    face_pipeline: Optional[FacePipeline] = None
    cap: Optional[cv2.VideoCapture] = None

    try:
        face_pipeline = FacePipeline(
            detector_type=detector_type,
            min_detection_confidence=float(detection_confidence),
            padding=float(bbox_padding),
            use_clahe=bool(use_clahe),
            clahe_clip_limit=config.CLAHE_CLIP_LIMIT,
            clahe_tile_grid_size=config.CLAHE_TILE_GRID_SIZE,
        )

        if sys.platform.startswith("win"):
            cap = cv2.VideoCapture(int(camera_index), cv2.CAP_DSHOW)
            if not cap.isOpened():
                cap.release()
                cap = cv2.VideoCapture(int(camera_index))
        else:
            cap = cv2.VideoCapture(int(camera_index))
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.CAMERA_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.CAMERA_HEIGHT)

        if not cap.isOpened():
            st.session_state["camera_running"] = False
            video_placeholder.error(
                f"Unable to open camera device (index {camera_index}). "
                "Verify the webcam is connected and not used by another application."
            )
            status_placeholder.caption("Camera failed to open.")
            return

        prev_time = time.perf_counter()
        last_ui_update = prev_time - UI_UPDATE_INTERVAL_SEC
        last_frame_push = prev_time - LIVE_FRAME_INTERVAL_SEC
        smoothed_fps = 0.0
        chart_rev = 0
        last_gauge_state: Optional[float] = round(last_sentiment, 1)
        last_probs_state: Optional[tuple[float, ...]] = tuple(
            round(float(initial_probs.get(name, 0.0)), 3) for name in config.CLASS_NAMES
        )

        while st.session_state.get("camera_running", False):
            ret, frame = cap.read()
            if not ret or frame is None:
                status_placeholder.warning(
                    "Failed to read frame from camera. Stopping stream cleanly."
                )
                st.session_state["camera_running"] = False
                break

            now = time.perf_counter()
            dt = max(now - prev_time, 1e-6)
            prev_time = now
            instant_fps = 1.0 / dt
            smoothed_fps = instant_fps if smoothed_fps <= 0.0 else (0.2 * instant_fps + 0.8 * smoothed_fps)
            st.session_state["last_fps"] = smoothed_fps

            detections = face_pipeline.process(frame)

            primary_prediction: Optional[EmotionPrediction] = None
            current_sentiment = 0.0

            if not detections:
                ema_smoother.reset()
                st.session_state["last_prediction"] = None
                st.session_state["last_sentiment"] = 0.0
            else:
                primary_idx = max(
                    range(len(detections)),
                    key=lambda idx: detections[idx].bbox[2] * detections[idx].bbox[3],
                )
                predictions: list[EmotionPrediction] = []
                for idx, det in enumerate(detections):
                    pred = classifier.predict(
                        det.crop_rgb,
                        temperature=config.TEMPERATURE,
                        use_tta=bool(use_tta),
                    )
                    if idx == primary_idx:
                        pred = ema_smoother.update(pred)
                        primary_prediction = pred
                    predictions.append(pred)

                draw_face_annotations(frame, detections, predictions, copy=False)

                if primary_prediction is not None:
                    if st.session_state["session_start_time"] is None:
                        st.session_state["session_start_time"] = now
                    elapsed_sec = max(0.0, now - float(st.session_state["session_start_time"]))
                    current_sentiment = append_history_sample(
                        history,
                        elapsed_sec,
                        primary_prediction,
                        max_samples=MAX_HISTORY_SAMPLES,
                    )
                    st.session_state["last_prediction"] = primary_prediction
                    st.session_state["last_sentiment"] = current_sentiment

            if (now - last_frame_push) >= LIVE_FRAME_INTERVAL_SEC:
                last_frame_push = now
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                _render_live_frame(video_placeholder, frame_rgb)

            # Throttle Plotly charts and KPI redraws to ~4 Hz (every 0.25s)
            if (now - last_ui_update) >= UI_UPDATE_INTERVAL_SEC:
                last_ui_update = now

                active_probs = (
                    primary_prediction.probabilities
                    if primary_prediction is not None
                    else {name: 0.0 for name in config.CLASS_NAMES}
                )
                _update_kpi_row(
                    kpi_placeholders,
                    primary_prediction,
                    current_sentiment,
                    history,
                    smoothed_fps,
                    is_streaming=True,
                )

                gauge_state = round(current_sentiment, 1)
                if gauge_state != last_gauge_state:
                    last_gauge_state = gauge_state
                    chart_rev += 1
                    gauge_fig = build_sentiment_gauge(current_sentiment)
                    gauge_fig.update_layout(uirevision="live_gauge", meta=chart_rev)
                    _render_plotly(gauge_placeholder, gauge_fig)

                probs_state = tuple(
                    round(float(active_probs.get(name, 0.0)), 3) for name in config.CLASS_NAMES
                )
                if probs_state != last_probs_state:
                    last_probs_state = probs_state
                    chart_rev += 1
                    probs_fig = build_probability_bar_chart(active_probs)
                    probs_fig.update_layout(uirevision="live_probs", meta=chart_rev)
                    _render_plotly(probs_placeholder, probs_fig)

                if detections:
                    status_placeholder.caption(
                        f"Streaming Camera {camera_index} | Faces detected: {len(detections)} | "
                        f"TTA: {'ON' if use_tta else 'OFF'} | CLAHE: {'ON' if use_clahe else 'OFF'}"
                    )
                else:
                    status_placeholder.caption(
                        f"Streaming Camera {camera_index} | No face detected — EMA state reset."
                    )

            time.sleep(0.01)
    except Exception as exc:
        st.session_state["camera_running"] = False
        st.error(f"Live camera error: {exc}")
    finally:
        if cap is not None:
            cap.release()
        if face_pipeline is not None:
            face_pipeline.close()


def _render_upload_image_mode(
    classifier: EmotionClassifier,
    *,
    detector_type: str = config.DETECTOR_TYPE,
    bbox_padding: float,
    use_tta: bool,
    use_clahe: bool,
    detection_confidence: float,
) -> None:
    st.subheader("Static Image Emotion Analysis")
    uploaded_file = st.file_uploader(
        "Upload a customer face image (.jpg, .jpeg, .png)",
        type=["jpg", "jpeg", "png"],
        key="upload_image_file",
    )

    if uploaded_file is None:
        st.info("Upload a `.jpg`, `.jpeg`, or `.png` image to run single-frame emotion and sentiment analysis.")
        return

    try:
        pil_image = Image.open(uploaded_file).convert("RGB")
    except Exception as exc:
        st.error(f"Could not decode uploaded image: {exc}")
        return

    image_rgb = np.array(pil_image)
    image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)

    try:
        with FacePipeline(
            detector_type=detector_type,
            min_detection_confidence=float(detection_confidence),
            padding=float(bbox_padding),
            use_clahe=bool(use_clahe),
            clahe_clip_limit=config.CLAHE_CLIP_LIMIT,
            clahe_tile_grid_size=config.CLAHE_TILE_GRID_SIZE,
        ) as face_pipeline:
            detections = face_pipeline.process(image_bgr)
    except Exception as exc:
        st.error(f"Failed to initialize detector `{detector_type}`: {exc}")
        return

    if not detections:
        st.warning(
            "No face detected in the uploaded image. "
            "Try lowering `DETECTION_CONFIDENCE` in `config.py` or uploading a clearer frontal image."
        )
        _render_image(st, image_rgb, caption="Uploaded Image (No face detected)")
        return

    predictions: list[EmotionPrediction] = [
        classifier.predict(
            det.crop_rgb,
            temperature=config.TEMPERATURE,
            use_tta=bool(use_tta),
        )
        for det in detections
    ]
    primary_idx = max(
        range(len(detections)),
        key=lambda idx: detections[idx].bbox[2] * detections[idx].bbox[3],
    )
    primary_prediction = predictions[primary_idx]
    sentiment_score = compute_sentiment_score(primary_prediction.probabilities)

    annotated_bgr = draw_face_annotations(image_bgr, detections, predictions, copy=True)
    annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

    kpi_cols = st.columns(4)
    kpi_cols[0].metric(
        "Primary Emotion",
        primary_prediction.label,
        f"{primary_prediction.confidence * 100:.1f}% confidence",
        delta_color="off",
    )
    kpi_cols[1].metric(
        "Sentiment Score",
        f"{sentiment_score:+.1f}",
        sentiment_polarity_label(sentiment_score),
        delta_color="off",
    )
    kpi_cols[2].metric(
        "Faces Detected",
        str(len(detections)),
        "Largest face highlighted" if len(detections) > 1 else "Single face",
        delta_color="off",
    )
    kpi_cols[3].metric(
        "Inference Options",
        "TTA ON" if use_tta else "TTA OFF",
        "CLAHE ON" if use_clahe else "CLAHE OFF",
        delta_color="off",
    )

    left_col, right_col = st.columns([1.2, 1.0])
    with left_col:
        _render_image(left_col, annotated_rgb, caption="Annotated Detection Result")

    with right_col:
        _render_plotly(st, build_sentiment_gauge(sentiment_score), key="upload_gauge")
        _render_plotly(
            st,
            build_probability_bar_chart(primary_prediction.probabilities),
            key="upload_probs",
        )

    if len(detections) > 1:
        with st.expander(f"All Detected Faces ({len(detections)})", expanded=False):
            for idx, (det, pred) in enumerate(zip(detections, predictions), start=1):
                face_score = compute_sentiment_score(pred.probabilities)
                role = " (Primary)" if (idx - 1) == primary_idx else ""
                st.markdown(
                    f"**Face {idx}{role}:** {pred.label} ({pred.confidence * 100:.1f}%) | "
                    f"Sentiment: `{face_score:+.1f}` | "
                    f"Det Conf: `{det.confidence * 100:.1f}%` | "
                    f"Pos: {pred.probabilities.get('Positive', 0.0) * 100:.1f}% · "
                    f"Neu: {pred.probabilities.get('Neutral', 0.0) * 100:.1f}% · "
                    f"Neg: {pred.probabilities.get('Negative', 0.0) * 100:.1f}%"
                )


def main() -> None:
    st.set_page_config(
        page_title="Smart QA System | Customer Service Emotion Monitor",
        page_icon="🎯",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _init_session_state()
    _inject_custom_css()

    st.title("Smart QA System for Customer Service")
    st.markdown(
        "<div class='qa-subtitle'>Real-time facial emotion recognition & continuous customer sentiment dashboard</div>",
        unsafe_allow_html=True,
    )

    # Load model once via @st.cache_resource keyed ONLY by (checkpoint_path, arch, device)
    try:
        classifier = load_emotion_classifier(
            checkpoint_path=config.CHECKPOINT_PATH,
            arch=config.MODEL_ARCH,
            device=config.DEVICE,
        )
    except Exception as exc:
        st.error(f"Failed to load EmotionClassifier checkpoint `{config.CHECKPOINT_PATH}`: {exc}")
        return

    # Sidebar controls (all defaulted from config.py)
    with st.sidebar:
        st.header("Controls")

        mode = st.radio(
            "Operating Mode",
            options=["Live Camera", "Upload Image"],
            index=0,
            key="dashboard_mode",
        )
        if mode != "Live Camera" and st.session_state.get("camera_running", False):
            st.session_state["camera_running"] = False

        detector_options = ["mediapipe", "yolo"]
        default_detector_idx = (
            detector_options.index(config.DETECTOR_TYPE)
            if config.DETECTOR_TYPE in detector_options
            else 0
        )
        detector_type = st.radio(
            "Face Detector",
            options=detector_options,
            index=default_detector_idx,
            horizontal=True,
            key="detector_type",
        )

        st.divider()
        st.subheader("Session Actions")
        if mode == "Live Camera":
            is_running = bool(st.session_state.get("camera_running", False))
            _render_button(
                st,
                "⏹ Stop Camera" if is_running else "▶ Start Camera",
                key="toggle_camera_btn",
                button_type="secondary" if is_running else "primary",
                on_click=_toggle_camera,
            )
        _render_button(
            st,
            "Reset Session",
            key="reset_session_btn",
            button_type="secondary",
            on_click=_reset_session,
        )

        st.divider()
        st.subheader("Active Model Info")
        checkpoint_name = Path(classifier.checkpoint_path).name
        st.markdown(
            f"""
            <div class="qa-model-card">
                <strong>Architecture:</strong> <code>{classifier.arch}</code><br>
                <strong>Device:</strong> <code>{classifier.device}</code><br>
                <strong>Checkpoint:</strong> <code>{checkpoint_name}</code><br>
                <strong>Detector:</strong> <code>{detector_type}</code>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if mode == "Live Camera":
        _render_live_camera_mode(
            classifier,
            detector_type=detector_type,
            camera_index=int(config.CAMERA_INDEX),
            bbox_padding=float(config.BBOX_PADDING),
            ema_alpha=float(config.EMA_ALPHA),
            use_tta=bool(config.USE_TTA),
            use_clahe=bool(config.USE_CLAHE),
            detection_confidence=float(config.DETECTION_CONFIDENCE),
        )
    else:
        _render_upload_image_mode(
            classifier,
            detector_type=detector_type,
            bbox_padding=float(config.BBOX_PADDING),
            use_tta=bool(config.USE_TTA),
            use_clahe=bool(config.USE_CLAHE),
            detection_confidence=float(config.DETECTION_CONFIDENCE),
        )


if __name__ == "__main__":
    main()
