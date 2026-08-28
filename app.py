import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
from PIL import Image
import matplotlib.pyplot as plt
import seaborn as sns
import os
from pathlib import Path
import warnings
import time
warnings.filterwarnings('ignore')

# ============================================================
# PAGE CONFIG
# ============================================================
st.set_page_config(
    page_title="🧠 NeuroVision AI - Brain Tumor Detection",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ============================================================
# MODEL CONFIGURATION
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "best_brain_tumor_model.keras"
)

IMG_SIZE = (224, 224)

CLASS_NAMES = {
    0: ("🔴 Glioma", "#FF4444", "#FF6666"),
    1: ("🟠 Meningioma", "#FF8800", "#FFAA22"),
    2: ("🟢 No Tumor", "#00CC44", "#22DD66"),
    3: ("🟣 Pituitary", "#8844FF", "#AA66FF")
}

# ============================================================
# ADVANCED CUSTOM CSS WITH ANIMATIONS
# ============================================================
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;600;700;800;900&family=Space+Mono:wght@400;700&display=swap');

    * {
        margin: 0;
        padding: 0;
        box-sizing: border-box;
    }

    html, body, [data-testid="stAppViewContainer"] {
        background: linear-gradient(135deg, #0f0f1e 0%, #1a1a2e 50%, #16213e 100%);
        font-family: 'Poppins', sans-serif;
    }

    [data-testid="stMainBlockContainer"] {
        background: transparent;
    }

    /* ============================================================
       HERO ANIMATIONS
       ============================================================ */
    @keyframes fadeInDown {
        from {
            opacity: 0;
            transform: translateY(-30px);
        }
        to {
            opacity: 1;
            transform: translateY(0);
        }
    }

    @keyframes fadeInUp {
        from {
            opacity: 0;
            transform: translateY(30px);
        }
        to {
            opacity: 1;
            transform: translateY(0);
        }
    }

    @keyframes slideInLeft {
        from {
            opacity: 0;
            transform: translateX(-50px);
        }
        to {
            opacity: 1;
            transform: translateX(0);
        }
    }

    @keyframes slideInRight {
        from {
            opacity: 0;
            transform: translateX(50px);
        }
        to {
            opacity: 1;
            transform: translateX(0);
        }
    }

    @keyframes glow {
        0%, 100% {
            box-shadow: 0 0 20px rgba(102, 126, 234, 0.5);
        }
        50% {
            box-shadow: 0 0 40px rgba(102, 126, 234, 0.8);
        }
    }

    @keyframes pulse {
        0%, 100% {
            transform: scale(1);
        }
        50% {
            transform: scale(1.05);
        }
    }

    @keyframes shimmer {
        0% {
            background-position: -1000px 0;
        }
        100% {
            background-position: 1000px 0;
        }
    }

    @keyframes bounce {
        0%, 100% {
            transform: translateY(0);
        }
        50% {
            transform: translateY(-10px);
        }
    }

    @keyframes spin {
        0% {
            transform: rotate(0deg);
        }
        100% {
            transform: rotate(360deg);
        }
    }

    @keyframes gradient-shift {
        0% {
            background-position: 0% 50%;
        }
        50% {
            background-position: 100% 50%;
        }
        100% {
            background-position: 0% 50%;
        }
    }

    /* ============================================================
       HERO TITLE & SUBTITLE
       ============================================================ */
    .hero-container {
        text-align: center;
        padding: 40px 20px;
        animation: fadeInDown 1s ease-out;
    }

    .hero-title {
        font-size: 58px;
        font-weight: 900;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 50%, #f093fb 100%);
        background-size: 200% 200%;
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        margin: 20px 0;
        letter-spacing: 2px;
        animation: gradient-shift 3s ease infinite, pulse 2s ease-in-out infinite;
    }

    .hero-subtitle {
        font-size: 20px;
        color: #b0b8db;
        margin-bottom: 30px;
        animation: fadeInUp 1s ease-out 0.2s both;
        font-weight: 300;
        letter-spacing: 0.5px;
    }

    /* ============================================================
       STATUS CARDS
       ============================================================ */
    .status-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
        gap: 20px;
        margin-bottom: 30px;
    }

    .status-card {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
        border: 2px solid rgba(102, 126, 234, 0.3);
        border-radius: 12px;
        padding: 20px;
        animation: slideInUp 0.6s ease-out;
        transition: all 0.3s ease;
        cursor: pointer;
        position: relative;
        overflow: hidden;
    }

    .status-card::before {
        content: '';
        position: absolute;
        top: 0;
        left: -100%;
        width: 100%;
        height: 100%;
        background: linear-gradient(90deg, transparent, rgba(255,255,255,0.1), transparent);
        animation: shimmer 2s infinite;
    }

    .status-card:hover {
        border-color: #667eea;
        box-shadow: 0 0 30px rgba(102, 126, 234, 0.4);
        transform: translateY(-5px);
    }

    .metric-value {
        font-size: 36px;
        font-weight: 800;
        color: #667eea;
        margin: 15px 0;
        font-family: 'Space Mono', monospace;
    }

    .metric-label {
        font-size: 12px;
        color: #888888;
        text-transform: uppercase;
        letter-spacing: 1.5px;
        font-weight: 600;
    }

    .status-online {
        color: #00ff00;
        font-weight: 700;
        animation: pulse 2s ease-in-out infinite;
    }

    /* ============================================================
       TABS STYLING
       ============================================================ */
    .stTabs [data-baseweb="tab-list"] {
        gap: 10px;
        background: transparent;
        border-radius: 15px;
        padding: 10px;
        border: 2px solid rgba(102, 126, 234, 0.2);
    }

    .stTabs [data-baseweb="tab"] {
        background: rgba(26, 26, 46, 0.6);
        border-radius: 10px;
        padding: 12px 24px;
        color: #888888;
        font-weight: 600;
        transition: all 0.3s ease;
        border: 2px solid transparent;
    }

    .stTabs [data-baseweb="tab"]:hover {
        background: rgba(102, 126, 234, 0.1);
        border-color: rgba(102, 126, 234, 0.3);
    }

    .stTabs [aria-selected="true"] [data-baseweb="tab"] {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border-color: transparent;
        box-shadow: 0 0 30px rgba(102, 126, 234, 0.4);
    }

    /* ============================================================
       UPLOAD SECTION
       ============================================================ */
    .upload-section {
        background: linear-gradient(135deg, rgba(26, 26, 46, 0.8) 0%, rgba(22, 33, 62, 0.8) 100%);
        border: 2px dashed rgba(102, 126, 234, 0.4);
        border-radius: 15px;
        padding: 30px;
        text-align: center;
        animation: fadeInUp 0.8s ease-out;
        transition: all 0.3s ease;
    }

    .upload-section:hover {
        border-color: #667eea;
        box-shadow: 0 0 40px rgba(102, 126, 234, 0.2);
        background: linear-gradient(135deg, rgba(102, 126, 234, 0.05) 0%, rgba(118, 75, 162, 0.05) 100%);
    }

    /* ============================================================
       PREDICTION CARD
       ============================================================ */
    .prediction-card {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
        border-radius: 15px;
        padding: 30px;
        text-align: center;
        animation: slideInRight 0.8s ease-out;
        border: 2px solid rgba(102, 126, 234, 0.3);
    }

    .prediction-card:hover {
        border-color: #667eea;
        box-shadow: 0 0 30px rgba(102, 126, 234, 0.3);
    }

    .prediction-emoji {
        font-size: 80px;
        animation: bounce 2s ease-in-out infinite;
        margin-bottom: 15px;
    }

    .prediction-class {
        font-size: 42px;
        font-weight: 900;
        color: #ffffff;
        margin: 15px 0;
        letter-spacing: 1px;
    }

    .confidence {
        font-size: 20px;
        color: #667eea;
        font-weight: 700;
        font-family: 'Space Mono', monospace;
    }

    /* ============================================================
       PROBABILITY CARDS
       ============================================================ */
    .prob-card {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
        border-radius: 12px;
        padding: 20px;
        text-align: center;
        animation: fadeInUp 0.6s ease-out;
        transition: all 0.3s ease;
        border-left: 4px solid transparent;
        cursor: pointer;
        position: relative;
        overflow: hidden;
    }

    .prob-card::before {
        content: '';
        position: absolute;
        top: 0;
        left: -100%;
        width: 100%;
        height: 100%;
        background: linear-gradient(90deg, transparent, rgba(255,255,255,0.1), transparent);
    }

    .prob-card:hover {
        transform: translateY(-8px);
        box-shadow: 0 10px 30px rgba(0,0,0,0.3);
    }

    .prob-emoji {
        font-size: 50px;
        margin-bottom: 10px;
        transition: transform 0.3s ease;
    }

    .prob-card:hover .prob-emoji {
        transform: scale(1.2) rotate(5deg);
    }

    .prob-value {
        font-size: 28px;
        font-weight: 800;
        margin: 10px 0;
        font-family: 'Space Mono', monospace;
    }

    .prob-label {
        font-size: 12px;
        color: #888888;
        text-transform: uppercase;
        letter-spacing: 1px;
        font-weight: 600;
    }

    /* ============================================================
       PROGRESS BARS
       ============================================================ */
    .progress-bar-container {
        background: rgba(0,0,0,0.3);
        border-radius: 10px;
        height: 30px;
        overflow: hidden;
        margin: 15px 0;
        border: 2px solid rgba(102, 126, 234, 0.2);
    }

    .progress-bar-fill {
        height: 100%;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        width: 0%;
        animation: fillProgress 1.5s ease-out forwards;
        display: flex;
        align-items: center;
        justify-content: center;
        font-weight: bold;
        color: white;
        font-size: 12px;
    }

    @keyframes fillProgress {
        from {
            width: 0%;
        }
    }

    /* ============================================================
       DISCLAIMER
       ============================================================ */
    .disclaimer {
        background: linear-gradient(135deg, rgba(255, 107, 107, 0.1) 0%, rgba(255, 137, 137, 0.1) 100%);
        border-left: 5px solid #ff6b6b;
        padding: 25px;
        border-radius: 12px;
        margin-top: 30px;
        color: #ffcccc;
        font-size: 14px;
        line-height: 1.8;
        animation: slideInUp 0.8s ease-out;
        border: 2px solid rgba(255, 107, 107, 0.3);
    }

    .disclaimer strong {
        color: #ff8888;
        font-weight: 700;
    }

    /* ============================================================
       SECTION HEADERS
       ============================================================ */
    .section-header {
        font-size: 28px;
        font-weight: 800;
        color: #ffffff;
        margin: 30px 0 20px 0;
        padding-bottom: 15px;
        border-bottom: 3px solid #667eea;
        animation: slideInLeft 0.6s ease-out;
        letter-spacing: 0.5px;
    }

    /* ============================================================
       HEATMAP SECTION
       ============================================================ */
    .heatmap-container {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
        border-radius: 15px;
        padding: 20px;
        border: 2px solid rgba(102, 126, 234, 0.3);
        animation: fadeInUp 0.8s ease-out;
        transition: all 0.3s ease;
    }

    .heatmap-container:hover {
        border-color: #667eea;
        box-shadow: 0 0 30px rgba(102, 126, 234, 0.2);
    }

    .heatmap-title {
        font-size: 16px;
        font-weight: 700;
        color: #ffffff;
        margin-bottom: 15px;
        text-transform: uppercase;
        letter-spacing: 1px;
    }

    /* ============================================================
       METRICS TABLE
       ============================================================ */
    [data-testid="stDataFrame"] {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
        border-radius: 12px;
        overflow: hidden;
        animation: fadeInUp 0.8s ease-out;
    }

    /* ============================================================
       DIVIDER
       ============================================================ */
    hr {
        border: none;
        height: 2px;
        background: linear-gradient(90deg, transparent, #667eea, transparent);
        margin: 40px 0;
        animation: fadeInUp 0.8s ease-out;
    }

    /* ============================================================
       LOADING ANIMATION
       ============================================================ */
    @keyframes loading-spinner {
        0% {
            transform: rotate(0deg);
        }
        100% {
            transform: rotate(360deg);
        }
    }

    .loading-spinner {
        display: inline-block;
        width: 20px;
        height: 20px;
        border: 3px solid rgba(102, 126, 234, 0.3);
        border-radius: 50%;
        border-top-color: #667eea;
        animation: loading-spinner 1s linear infinite;
    }

    /* ============================================================
       RESPONSIVE
       ============================================================ */
    @media (max-width: 768px) {
        .hero-title {
            font-size: 36px;
        }

        .hero-subtitle {
            font-size: 16px;
        }

        .prediction-emoji {
            font-size: 60px;
        }

        .prediction-class {
            font-size: 32px;
        }

        .prob-emoji {
            font-size: 40px;
        }

        .status-grid {
            grid-template-columns: 1fr;
        }
    }

    /* ============================================================
       SCROLL ANIMATION
       ============================================================ */
    .fade-in-scroll {
        opacity: 0;
        transform: translateY(20px);
        animation: fadeInUp 0.8s ease-out forwards;
    }

</style>
""", unsafe_allow_html=True)

# ============================================================
# LOAD MODEL
# ============================================================
@st.cache_resource
def load_model():
    try:
        model = tf.keras.models.load_model(MODEL_PATH, compile=False)
        return model
    except Exception as e:
        st.error(f"❌ Model Loading Error: {str(e)}")
        return None

# ============================================================
# GRAD-CAM FOR MOBILENETV2 — ROBUST + FOCUSED ATTENTION
# ============================================================
def _find_nested_backbone(model):
    preferred_names = ("mobilenet", "efficientnet", "resnet", "densenet", "xception")

    for index, layer in enumerate(model.layers):
        if isinstance(layer, tf.keras.Model):
            name = layer.name.lower()
            if any(key in name for key in preferred_names):
                return layer, index

    for index, layer in enumerate(model.layers):
        if isinstance(layer, tf.keras.Model):
            if any(isinstance(inner, tf.keras.layers.Conv2D) for inner in layer.layers):
                return layer, index

    return None, None


def _find_last_spatial_layer(backbone):
    preferred = ["out_relu", "Conv_1", "conv_1"]

    for name in preferred:
        try:
            layer = backbone.get_layer(name)
            if len(tuple(layer.output.shape)) == 4:
                return layer
        except Exception:
            pass

    for layer in reversed(backbone.layers):
        try:
            shape = tuple(layer.output.shape)
            if len(shape) == 4 and (
                isinstance(layer, tf.keras.layers.Conv2D)
                or "conv" in layer.name.lower()
                or "relu" in layer.name.lower()
                or "project" in layer.name.lower()
                or "expand" in layer.name.lower()
            ):
                return layer
        except Exception:
            continue

    for layer in reversed(backbone.layers):
        try:
            if len(tuple(layer.output.shape)) == 4:
                return layer
        except Exception:
            continue

    return None


def _run_classifier_head(model, backbone_index, backbone_features):
    x = backbone_features

    for layer in model.layers[backbone_index + 1:]:
        if isinstance(layer, tf.keras.layers.InputLayer):
            continue
        try:
            x = layer(x, training=False)
        except TypeError:
            x = layer(x)

    return x


def get_grad_cam(model, img_array, pred_index, focus_percentile=70):
    """
    Proper Grad-CAM for nested MobileNetV2 plus focused attention filtering.

    Returns a normalized 2D heatmap in range [0, 1].
    """
    try:
        pred_index = int(pred_index)

        # 1) Detect nested backbone
        backbone, backbone_index = _find_nested_backbone(model)
        if backbone is None:
            raise RuntimeError("Nested CNN backbone not found.")

        # 2) Find last useful feature map
        last_conv_layer = _find_last_spatial_layer(backbone)
        if last_conv_layer is None:
            raise RuntimeError("No suitable convolutional/spatial layer found.")

        # 3) Build feature extractor
        feature_model = tf.keras.Model(
            inputs=backbone.input,
            outputs=[last_conv_layer.output, backbone.output],
            name="gradcam_feature_model"
        )

        # 4) Compute gradients for selected class
        with tf.GradientTape() as tape:
            conv_outputs, backbone_features = feature_model(
                img_array,
                training=False
            )

            tape.watch(conv_outputs)

            predictions = _run_classifier_head(
                model,
                backbone_index,
                backbone_features
            )

            if len(predictions.shape) != 2:
                raise RuntimeError(
                    f"Unexpected classifier output shape: {predictions.shape}"
                )

            class_score = tf.gather(predictions[0], pred_index)

        grads = tape.gradient(class_score, conv_outputs)

        if grads is None:
            raise RuntimeError("No gradients returned for Grad-CAM.")

        # 5) Channel weights
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        conv_outputs = conv_outputs[0]

        # 6) Weighted feature map
        heatmap = tf.reduce_sum(
            conv_outputs * pooled_grads,
            axis=-1
        )

        # Positive evidence only
        heatmap = tf.nn.relu(heatmap)

        max_val = tf.reduce_max(heatmap)
        if float(max_val.numpy()) <= 1e-12:
            raise RuntimeError("Grad-CAM heatmap is empty.")

        heatmap = heatmap / (max_val + 1e-8)
        heatmap_np = heatmap.numpy().astype(np.float32)

        if not np.all(np.isfinite(heatmap_np)):
            raise RuntimeError("Invalid values produced in heatmap.")

        # 7) Focus attention by suppressing weak activations
        percentile_value = np.percentile(
            heatmap_np,
            focus_percentile
        )

        focused = np.where(
            heatmap_np >= percentile_value,
            heatmap_np,
            0.0
        )

        if focused.max() > 0:
            focused = focused / focused.max()

        return focused.astype(np.float32)

    except Exception as e:
        st.error(f"❌ Grad-CAM Error: {e}")

        with st.expander("🔧 Grad-CAM diagnostic details"):
            try:
                backbone, _ = _find_nested_backbone(model)

                if backbone is not None:
                    layer = _find_last_spatial_layer(backbone)
                    st.write("Detected backbone:", backbone.name)
                    st.write(
                        "Selected Grad-CAM layer:",
                        layer.name if layer is not None else "Not found"
                    )
                    st.write("Backbone output shape:", backbone.output.shape)
                else:
                    st.write("Detected backbone: Not found")

                st.write("Final model output shape:", model.output.shape)

            except Exception as diagnostic_error:
                st.write("Diagnostic error:", diagnostic_error)

        return None


def prepare_gradcam_visuals(image, heatmap):
    """
    Create clean RGB heatmap and overlay for Streamlit display.
    """
    original_rgb = np.array(
        image.convert("RGB")
    )

    original_rgb = cv2.resize(
        original_rgb,
        IMG_SIZE,
        interpolation=cv2.INTER_AREA
    )

    heatmap_resized = cv2.resize(
        heatmap,
        IMG_SIZE,
        interpolation=cv2.INTER_CUBIC
    )

    heatmap_resized = np.clip(
        heatmap_resized,
        0.0,
        1.0
    )

    heatmap_uint8 = np.uint8(
        255 * heatmap_resized
    )

    # JET gives a clearer cold->hot attention scale.
    heatmap_bgr = cv2.applyColorMap(
        heatmap_uint8,
        cv2.COLORMAP_JET
    )

    heatmap_rgb = cv2.cvtColor(
        heatmap_bgr,
        cv2.COLOR_BGR2RGB
    )

    # Keep original MRI dominant so anatomy remains visible.
    overlay_rgb = cv2.addWeighted(
        original_rgb,
        0.72,
        heatmap_rgb,
        0.28,
        0
    )

    return original_rgb, heatmap_rgb, overlay_rgb


# ============================================================
# BRAIN MRI VALIDATION (QUICK SAFETY FILTER)
# ============================================================
def validate_brain_mri(image):
    """
    Rejects obvious random/non-MRI photos before the tumor model runs.
    This is a heuristic safety filter, not a medical image-authentication model.
    """
    try:
        rgb = np.array(image.convert("RGB"))
        if rgb.size == 0:
            return False, 0

        rgb = cv2.resize(rgb, (224, 224))
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)

        # MRI scans in this project's dataset are mostly grayscale.
        channel_spread = np.mean(
            np.abs(rgb[:, :, 0].astype(np.float32) - rgb[:, :, 1].astype(np.float32))
            + np.abs(rgb[:, :, 1].astype(np.float32) - rgb[:, :, 2].astype(np.float32))
        ) / 2.0
        mean_saturation = float(np.mean(hsv[:, :, 1]))

        h, w = gray.shape
        bh, bw = int(h * 0.12), int(w * 0.12)

        border = np.concatenate([
            gray[:bh, :].ravel(),
            gray[-bh:, :].ravel(),
            gray[:, :bw].ravel(),
            gray[:, -bw:].ravel()
        ])

        border_dark_ratio = float(np.mean(border < 55))
        border_mean = float(np.mean(border))

        center = gray[
            int(h * 0.22):int(h * 0.78),
            int(w * 0.22):int(w * 0.78)
        ]
        center_mean = float(np.mean(center))

        _, foreground = cv2.threshold(gray, 35, 255, cv2.THRESH_BINARY)
        foreground_ratio = float(np.mean(foreground > 0))
        contrast = float(np.std(gray))

        checks = [
            channel_spread < 28 and mean_saturation < 65,
            border_dark_ratio > 0.38,
            center_mean > border_mean + 8,
            0.08 < foreground_ratio < 0.82,
            contrast > 24,
        ]

        score = sum(checks)
        return score >= 4, score

    except Exception:
        return False, 0


# ============================================================
# AI GUIDANCE SYSTEM
# ============================================================
def get_ai_guidance(class_label, confidence):
    """
    Educational class-specific guidance.
    Does not diagnose and does not prescribe treatment.
    """
    pct = confidence * 100

    guidance = {
        "Glioma": {
            "summary": f"The model found an MRI pattern most similar to Glioma ({pct:.1f}% model confidence).",
            "steps": [
                "Arrange review by a qualified radiologist, neurologist, or neurosurgeon.",
                "Keep the MRI images and official radiology report available for specialist review.",
                "Seek urgent medical care for a new seizure, sudden weakness, loss of consciousness, or a severe rapidly worsening headache."
            ]
        },
        "Meningioma": {
            "summary": f"The model found an MRI pattern most similar to Meningioma ({pct:.1f}% model confidence).",
            "steps": [
                "Discuss the MRI with a qualified radiologist/neurologist or neurosurgeon.",
                "Follow any clinician-recommended follow-up imaging plan.",
                "Seek prompt assessment for new seizures, major vision changes, weakness, or worsening neurological symptoms."
            ]
        },
        "Pituitary": {
            "summary": f"The model found an MRI pattern most similar to Pituitary ({pct:.1f}% model confidence).",
            "steps": [
                "Discuss the scan with a clinician; pituitary findings may require specialist assessment.",
                "A clinician may decide whether hormonal or vision evaluation is appropriate.",
                "Seek urgent care for sudden severe headache, marked visual loss, collapse, or rapidly worsening symptoms."
            ]
        },
        "No Tumor": {
            "summary": f"The model classified this MRI as No Tumor ({pct:.1f}% model confidence).",
            "steps": [
                "A No Tumor AI result does not rule out every neurological condition or imaging abnormality.",
                "If symptoms are persistent, severe, or worsening, obtain professional medical assessment.",
                "Use the official radiology report as the clinical reference rather than this AI output."
            ]
        }
    }

    result = guidance.get(class_label, guidance["No Tumor"])
    result["safety"] = [
        "This is an AI pattern-classification result, not a confirmed diagnosis.",
        "A qualified medical professional should review the original MRI and clinical history.",
        "Do not start, stop, or change medicines based only on this app."
    ]
    return result


# ============================================================
# PREPROCESS IMAGE
# ============================================================
def preprocess_image(image):
    """Preprocess image for MobileNetV2"""
    img = np.array(image)
    
    if len(img.shape) == 3 and img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_RGBA2RGB)
    elif len(img.shape) == 3 and img.shape[2] == 3:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    elif len(img.shape) == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    
    img = cv2.resize(img, IMG_SIZE)
    img = img / 255.0
    img = np.expand_dims(img, axis=0)
    
    return img

# ============================================================
# HERO SECTION
# ============================================================
st.markdown("""
<div class="hero-container">
    <div class="hero-title">
    🧠 NeuroVision AI
    </div>
    <div class="hero-subtitle">
    Advanced Brain Tumor Detection using MobileNetV2<br>
    with Explainable AI & Grad-CAM Visualization
    </div>
</div>
""", unsafe_allow_html=True)

# ============================================================
# STATUS CARDS
# ============================================================
col1, col2, col3, col4 = st.columns(4)

cards_data = [
    ("System Status", "🟢 Online", "Online"),
    ("Architecture", "MobileNetV2", "Architecture"),
    ("Input Resolution", "224×224", "Resolution"),
    ("Classes", "4 Types", "Classes")
]

with col1:
    st.markdown(f"""
    <div class="status-card">
        <div class="metric-label">{cards_data[0][2]}</div>
        <div class="metric-value" style="color: #00ff00;">{cards_data[0][1]}</div>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown(f"""
    <div class="status-card">
        <div class="metric-label">{cards_data[1][2]}</div>
        <div class="metric-value" style="color: #667eea;">{cards_data[1][1]}</div>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown(f"""
    <div class="status-card">
        <div class="metric-label">{cards_data[2][2]}</div>
        <div class="metric-value" style="color: #764ba2;">{cards_data[2][1]}</div>
    </div>
    """, unsafe_allow_html=True)

with col4:
    st.markdown(f"""
    <div class="status-card">
        <div class="metric-label">{cards_data[3][2]}</div>
        <div class="metric-value" style="color: #f093fb;">{cards_data[3][1]}</div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("---")

# ============================================================
# LOAD MODEL
# ============================================================
model = load_model()

if model is None:
    st.error(f"❌ Cannot load model from: {MODEL_PATH}")
    st.stop()

# ============================================================
# TABS
# ============================================================
tab1, tab2, tab3, tab4 = st.tabs(["📤 Upload & Predict", "📊 Performance", "🔬 Model Info", "ℹ️ About"])

# ============================================================
# TAB 1: UPLOAD & PREDICT
# ============================================================
with tab1:
    col1, col2 = st.columns([1, 1], gap="large")
    
    with col1:
        st.markdown("""
        <div class="section-header">
        📤 Upload MRI Scan
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("""
        <div class="upload-section">
        <p style="color: #b0b8db; margin-bottom: 15px;">
        Select a brain MRI image in JPG, PNG, or BMP format<br><small>Random/non-MRI photos are checked before tumor classification.</small>
        </p>
        </div>
        """, unsafe_allow_html=True)
        
        uploaded_file = st.file_uploader(
            "Choose MRI image",
            type=["jpg", "jpeg", "png", "bmp"],
            label_visibility="collapsed"
        )
    
    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        
        with col1:
            st.image(image, caption="🖼️ Uploaded MRI Scan", use_container_width=True)
            is_valid_mri, mri_score = validate_brain_mri(image)

            if is_valid_mri:
                st.success(f"✅ Valid Brain MRI detected ({mri_score}/5 checks)")
                st.caption("Tumor classification is now enabled.")
            else:
                st.error("❌ Please upload a valid Brain MRI scan.")
                st.warning(
                    "This image does not look like a brain MRI, so the tumor classifier was NOT run."
                )
                st.info(
                    "Random/color photos are rejected before tumor prediction. "
                    "This quick validator is a safety filter, not a medical diagnostic tool."
                )
                st.stop()
        
        # Processing animation
        with col2:
            st.markdown("""
            <div class="section-header">
            🤖 AI Analysis in Progress
            </div>
            """, unsafe_allow_html=True)
            
            progress_placeholder = st.empty()
            status_placeholder = st.empty()
            
            # Preprocessing
            with progress_placeholder.container():
                st.markdown("""
                <div class="progress-bar-container">
                <div class="progress-bar-fill" style="width: 25%; animation-delay: 0s;">25%</div>
                </div>
                <p style="color: #888888; font-size: 12px;">🔄 Preprocessing image...</p>
                """, unsafe_allow_html=True)
            time.sleep(0.5)
            
            # Model inference
            with progress_placeholder.container():
                st.markdown("""
                <div class="progress-bar-container">
                <div class="progress-bar-fill" style="width: 60%; animation-delay: 0s;">60%</div>
                </div>
                <p style="color: #888888; font-size: 12px;">⚙️ Running model inference...</p>
                """, unsafe_allow_html=True)
            time.sleep(0.5)
            
            # Analysis
            with progress_placeholder.container():
                st.markdown("""
                <div class="progress-bar-container">
                <div class="progress-bar-fill" style="width: 100%; animation-delay: 0s;">100%</div>
                </div>
                <p style="color: #00ff00; font-size: 12px;">✅ Analysis complete!</p>
                """, unsafe_allow_html=True)
            
            img_array = preprocess_image(image)
            predictions = model.predict(img_array, verbose=0)
            pred_probs = predictions[0]
            pred_class = np.argmax(pred_probs)
            confidence = pred_probs[pred_class]
            
            # Grad-CAM
            heatmap = get_grad_cam(model, img_array, pred_class)
            
            st.markdown("---")
            
            # PREDICTION RESULT
            st.markdown("""
            <div class="section-header">
            🎯 AI Prediction
            </div>
            """, unsafe_allow_html=True)
            
            class_name, class_color, _ = CLASS_NAMES[pred_class]
            emoji = class_name.split()[0]
            class_label = class_name.split(maxsplit=1)[1]
            
            st.markdown(f"""
            <div class="prediction-card">
                <div class="prediction-emoji">{emoji}</div>
                <div class="prediction-class">{class_label}</div>
                <div class="confidence">Model Confidence: {confidence*100:.2f}%</div>
            </div>
            """, unsafe_allow_html=True)
        
        st.markdown("---")
        
        # ============================================================
        # AI GUIDANCE SYSTEM
        # ============================================================
        ai_guidance = get_ai_guidance(class_label, float(confidence))

        st.markdown("""
        <div class="section-header">
        🤖 AI Guidance System
        </div>
        """, unsafe_allow_html=True)

        st.info(ai_guidance["summary"])

        st.markdown("#### 🛡️ Precautionary Guidance")
        for item in ai_guidance["steps"]:
            st.markdown(f"• {item}")

        with st.expander("⚠️ Important AI Safety Notes"):
            for item in ai_guidance["safety"]:
                st.markdown(f"• {item}")

        if confidence < 0.70:
            st.warning(
                "⚠️ Low model confidence. Treat this result as especially uncertain "
                "and rely on professional radiology review."
            )

        st.markdown("---")

        # ============================================================
        # CLASS PROBABILITIES
        # ============================================================
        st.markdown("""
        <div class="section-header">
        📊 Class Probabilities
        </div>
        """, unsafe_allow_html=True)
        
        col1, col2, col3, col4 = st.columns(4, gap="medium")
        
        for col, class_idx in zip([col1, col2, col3, col4], [0, 1, 2, 3]):
            with col:
                class_name, class_color, class_color_light = CLASS_NAMES[class_idx]
                emoji = class_name.split()[0]
                label = class_name.split(maxsplit=1)[1]
                prob = pred_probs[class_idx] * 100
                
                st.markdown(f"""
                <div class="prob-card" style="border-left-color: {class_color};">
                    <div class="prob-emoji">{emoji}</div>
                    <div class="prob-value" style="color: {class_color};">{prob:.1f}%</div>
                    <div class="prob-label">{label}</div>
                    <div class="progress-bar-container" style="margin-top: 10px;">
                    <div class="progress-bar-fill" style="width: {prob}%; background: linear-gradient(90deg, {class_color} 0%, {class_color_light} 100%); animation: none;"></div>
                    </div>
                </div>
                """, unsafe_allow_html=True)
        
        st.markdown("---")
        
        # ============================================================
        # PROBABILITY DISTRIBUTION CHART
        # ============================================================
        st.markdown("""
        <div class="section-header">
        📈 Probability Distribution Chart
        </div>
        """, unsafe_allow_html=True)
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        class_labels = [CLASS_NAMES[i][0].split(maxsplit=1)[1] for i in range(4)]
        colors = [CLASS_NAMES[i][1] for i in range(4)]
        
        bars = ax.bar(class_labels, pred_probs * 100, color=colors, alpha=0.85, edgecolor='white', linewidth=2.5)
        
        ax.set_ylabel('Probability (%)', color='#b0b8db', fontsize=13, fontweight='bold')
        ax.set_ylim(0, 100)
        ax.set_facecolor('#1a1a2e')
        ax.grid(axis='y', alpha=0.15, linestyle='--', color='#666666')
        
        for spine in ax.spines.values():
            spine.set_color('#444444')
            spine.set_linewidth(2)
        
        ax.tick_params(colors='#b0b8db', labelsize=11)
        
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.1f}%',
                   ha='center', va='bottom', color='white', fontweight='bold', fontsize=12)
        
        fig.patch.set_facecolor('#0f0f1e')
        st.pyplot(fig, use_container_width=True)
        plt.close()
        
        st.markdown("---")
        
        # ============================================================
        # GRAD-CAM VISUALIZATION
        # ============================================================
        st.markdown("""
        <div class="section-header">
        🔥 Explainable AI — Grad-CAM Attention
        </div>
        """, unsafe_allow_html=True)

        if heatmap is not None:
            original_rgb, heatmap_rgb, overlay_rgb = prepare_gradcam_visuals(
                image,
                heatmap
            )

            col1, col2, col3 = st.columns(3, gap="large")

            # Original MRI
            with col1:
                st.markdown("""
                <div class="heatmap-container">
                <div class="heatmap-title">Original MRI</div>
                """, unsafe_allow_html=True)

                st.image(
                    original_rgb,
                    use_container_width=True
                )

                st.markdown(
                    "</div>",
                    unsafe_allow_html=True
                )

            # Focused Attention Heatmap
            with col2:
                st.markdown("""
                <div class="heatmap-container">
                <div class="heatmap-title">Focused Attention Heatmap</div>
                """, unsafe_allow_html=True)

                st.image(
                    heatmap_rgb,
                    caption="Red/Yellow = stronger model attention",
                    use_container_width=True
                )

                st.markdown(
                    "</div>",
                    unsafe_allow_html=True
                )

            # AI Focus Overlay
            with col3:
                st.markdown("""
                <div class="heatmap-container">
                <div class="heatmap-title">AI Focus Areas</div>
                """, unsafe_allow_html=True)

                st.image(
                    overlay_rgb,
                    caption="MRI + Grad-CAM overlay",
                    use_container_width=True
                )

                st.markdown(
                    "</div>",
                    unsafe_allow_html=True
                )

            st.info(
                "ℹ️ Grad-CAM highlights image regions that influenced the model's prediction. "
                "It does not mark an exact tumor boundary or replace radiology interpretation."
            )

        else:
            st.warning(
                "⚠️ Grad-CAM visualization could not be generated. Please try another valid MRI image."
            )

# ============================================================
# TAB 2: PERFORMANCE METRICS
# ============================================================
with tab2:
    st.markdown("""
    <div class="section-header">
    📊 Model Performance Metrics
    </div>
    """, unsafe_allow_html=True)
    
    col1, col2, col3, col4 = st.columns(4, gap="medium")
    
    metrics_data = [
        ("Test Accuracy", "90.19%", "#667eea"),
        ("Macro Precision", "0.905", "#764ba2"),
        ("Macro Recall", "0.902", "#f093fb"),
        ("Macro F1-Score", "0.900", "#00cc44")
    ]
    
    for col, (label, value, color) in zip([col1, col2, col3, col4], metrics_data):
        with col:
            st.markdown(f"""
            <div class="status-card">
                <div class="metric-label">{label}</div>
                <div class="metric-value" style="color: {color};">{value}</div>
            </div>
            """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    st.markdown("""
    <div class="section-header">
    📋 Per-Class Performance Metrics
    </div>
    """, unsafe_allow_html=True)
    
    # Create performance table
    class_names_list = ["Glioma", "Meningioma", "No Tumor", "Pituitary"]
    precision_vals = [0.9592, 0.8431, 0.9153, 0.9014]
    recall_vals = [0.7650, 0.8600, 1.0000, 0.9825]
    f1_vals = [0.8512, 0.8515, 0.9558, 0.9402]
    
    table_data = {
        "Class": class_names_list,
        "Precision": precision_vals,
        "Recall": recall_vals,
        "F1 Score": f1_vals
    }
    
    st.dataframe(
        table_data,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Class": st.column_config.TextColumn("Class", width="medium"),
            "Precision": st.column_config.NumberColumn("Precision", format="%.2f"),
            "Recall": st.column_config.NumberColumn("Recall", format="%.2f"),
            "F1 Score": st.column_config.NumberColumn("F1 Score", format="%.2f"),
        }
    )
    
    st.markdown("---")
    
    st.markdown("""
    <div class="section-header">
    📈 Performance Visualization
    </div>
    """, unsafe_allow_html=True)
    
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    
    colors = ['#FF4444', '#FF8800', '#00CC44', '#8844FF']
    
    # Precision
    bars1 = axes[0].bar(class_names_list, precision_vals, color=colors, alpha=0.85, edgecolor='white', linewidth=2)
    axes[0].set_ylabel('Score', color='#b0b8db', fontsize=12, fontweight='bold')
    axes[0].set_title('Precision by Class', color='#ffffff', fontweight='bold', fontsize=14)
    axes[0].set_ylim(0, 1)
    axes[0].set_facecolor('#1a1a2e')
    axes[0].grid(axis='y', alpha=0.2)
    
    for bar in bars1:
        height = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.2f}',
                   ha='center', va='bottom', color='white', fontweight='bold')
    
    # Recall
    bars2 = axes[1].bar(class_names_list, recall_vals, color=colors, alpha=0.85, edgecolor='white', linewidth=2)
    axes[1].set_ylabel('Score', color='#b0b8db', fontsize=12, fontweight='bold')
    axes[1].set_title('Recall by Class', color='#ffffff', fontweight='bold', fontsize=14)
    axes[1].set_ylim(0, 1)
    axes[1].set_facecolor('#1a1a2e')
    axes[1].grid(axis='y', alpha=0.2)
    
    for bar in bars2:
        height = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.2f}',
                   ha='center', va='bottom', color='white', fontweight='bold')
    
    # F1
    bars3 = axes[2].bar(class_names_list, f1_vals, color=colors, alpha=0.85, edgecolor='white', linewidth=2)
    axes[2].set_ylabel('Score', color='#b0b8db', fontsize=12, fontweight='bold')
    axes[2].set_title('F1 Score by Class', color='#ffffff', fontweight='bold', fontsize=14)
    axes[2].set_ylim(0, 1)
    axes[2].set_facecolor('#1a1a2e')
    axes[2].grid(axis='y', alpha=0.2)
    
    for bar in bars3:
        height = bar.get_height()
        axes[2].text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.2f}',
                   ha='center', va='bottom', color='white', fontweight='bold')
    
    for ax in axes:
        ax.tick_params(colors='#b0b8db', labelsize=10)
        for spine in ax.spines.values():
            spine.set_color('#444444')
            spine.set_linewidth(1.5)
    
    fig.patch.set_facecolor('#0f0f1e')
    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close()

# ============================================================
# TAB 3: MODEL INFO
# ============================================================
with tab3:
    st.markdown("""
    <div class="section-header">
    🧠 Model Architecture Details
    </div>
    """, unsafe_allow_html=True)
    
    col1, col2 = st.columns(2, gap="large")
    
    with col1:
        st.markdown("""
        <div class="status-card">
            <div class="metric-label">Base Architecture</div>
            <div style="font-size: 24px; font-weight: 700; color: #667eea; margin: 15px 0;">MobileNetV2</div>
            <div style="color: #888888; font-size: 13px; line-height: 1.8;">
            Lightweight CNN optimized for mobile devices with efficient feature extraction
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("""
        <div class="status-card">
            <div class="metric-label">Input Resolution</div>
            <div style="font-size: 24px; font-weight: 700; color: #764ba2; margin: 15px 0;">224 × 224 px</div>
            <div style="color: #888888; font-size: 13px; line-height: 1.8;">
            RGB images resized to standard MobileNetV2 input dimensions
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("""
        <div class="status-card">
            <div class="metric-label">Output Classes</div>
            <div style="font-size: 24px; font-weight: 700; color: #f093fb; margin: 15px 0;">4 Classes</div>
            <div style="color: #888888; font-size: 13px; line-height: 1.8;">
            Glioma, Meningioma, No Tumor, Pituitary
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="status-card">
            <div class="metric-label">Explainability Method</div>
            <div style="font-size: 24px; font-weight: 700; color: #00cc44; margin: 15px 0;">Grad-CAM</div>
            <div style="color: #888888; font-size: 13px; line-height: 1.8;">
            Gradient-weighted Class Activation Mapping for visual explanations
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("""
        <div class="status-card">
            <div class="metric-label">Framework</div>
            <div style="font-size: 24px; font-weight: 700; color: #ff8800; margin: 15px 0;">TensorFlow</div>
            <div style="color: #888888; font-size: 13px; line-height: 1.8;">
            Built with Keras Sequential API for production deployment
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("""
        <div class="status-card">
            <div class="metric-label">Training Dataset</div>
            <div style="font-size: 24px; font-weight: 700; color: #8844ff; margin: 15px 0;">Public Dataset</div>
            <div style="color: #888888; font-size: 13px; line-height: 1.8;">
            Trained on publicly available brain tumor MRI images
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    st.markdown("""
    <div class="section-header">
    🔬 How Grad-CAM Works
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("""
    <div class="status-card">
    <p style="color: #b0b8db; line-height: 2; font-size: 14px;">
    <strong style="color: #667eea;">Grad-CAM (Gradient-weighted Class Activation Mapping)</strong> is a technique that helps interpret 
    deep learning models by visualizing which regions of the input image influenced the model's prediction.
    
    <br><br>
    <strong style="color: #764ba2;">How it works:</strong>
    <br>1️⃣ Computes gradients of the output class with respect to the final convolutional layer
    <br>2️⃣ Weights each activation map by the computed gradients
    <br>3️⃣ Generates a heatmap showing important regions
    <br>4️⃣ Overlays the heatmap on the original image for interpretation
    
    <br><br>
    <strong style="color: #f093fb;">Benefits:</strong>
    <br>✅ Increases model transparency
    <br>✅ Helps verify model decisions
    <br>✅ Identifies potential biases
    <br>✅ Builds trust in AI predictions
    </p>
    </div>
    """, unsafe_allow_html=True)

# ============================================================
# TAB 4: ABOUT
# ============================================================
with tab4:
    col1, col2 = st.columns(2, gap="large")
    
    with col1:
        st.markdown("""
        <div class="section-header">
        🎯 About NeuroVision AI
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("""
        <div class="status-card">
        <p style="color: #b0b8db; line-height: 1.8; font-size: 14px;">
        <strong style="color: #667eea;">NeuroVision AI</strong> is an advanced deep learning system designed for 
        accurate and interpretable brain tumor detection from MRI scans.
        
        <br><br>
        <strong style="color: #764ba2;">Key Features:</strong>
        <br>✅ Real-time brain tumor detection
        <br>✅ 4-class classification system
        <br>✅ Explainable AI with Grad-CAM visualization
        <br>✅ Test accuracy: 90.19% on the project test set
        <br>✅ Fast inference with MobileNetV2
        <br>✅ Professional UI with interactive elements
        <br>✅ Detailed research performance metrics
        </p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("""
        <div class="section-header">
        🔴 Supported Tumor Types
        </div>
        """, unsafe_allow_html=True)
        
        tumor_types = [
            ("🔴 Glioma", "Most common malignant brain tumor. Originates from glial cells.", "#FF4444"),
            ("🟠 Meningioma", "Tumor arising from the meninges (brain membrane). Usually benign.", "#FF8800"),
            ("🟢 No Tumor", "Healthy brain tissue with no abnormalities detected.", "#00CC44"),
            ("🟣 Pituitary", "Tumor of the pituitary gland. Often benign.", "#8844FF")
        ]
        
        for emoji_name, desc, color in tumor_types:
            st.markdown(f"""
            <div class="status-card" style="border-left-color: {color};">
            <strong style="color: {color}; font-size: 16px;">{emoji_name}</strong>
            <p style="color: #888888; font-size: 13px; margin-top: 10px;">{desc}</p>
            </div>
            """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="section-header">
        🔬 Technical Details
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("""
        <div class="status-card">
        <p style="color: #b0b8db; line-height: 1.8; font-size: 14px;">
        <strong style="color: #667eea;">Model Architecture:</strong>
        <br>🔹 Base Model: MobileNetV2
        <br>🔹 Input Shape: 224 × 224 × 3
        <br>🔹 Output Classes: 4
        <br>🔹 Framework: TensorFlow/Keras
        
        <br><br>
        <strong style="color: #764ba2;">Explainability:</strong>
        <br>🔹 Grad-CAM (Gradient-weighted Class Activation Mapping)
        <br>🔹 Visualizes decision regions
        <br>🔹 Shows contributing factors
        <br>🔹 Improves model transparency
        
        <br><br>
        <strong style="color: #f093fb;">Performance:</strong>
        <br>🔹 Test Accuracy: 90.19%
        <br>🔹 Macro Precision: 0.905
        <br>🔹 Macro Recall: 0.902
        <br>🔹 Macro F1: 0.900
        </p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("""
        <div class="section-header">
        ⚠️ Important
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("""
        <div class="disclaimer">
        <strong>⚠️ MEDICAL DISCLAIMER</strong>
        <br><br>
        This application is an <strong>EDUCATIONAL AND RESEARCH</strong> artificial intelligence system.
        <br><br>
        It is <strong>NOT a medical diagnostic device</strong> and should <strong>NOT</strong> be used as a 
        substitute for a qualified radiologist, neurologist, neurosurgeon, or other healthcare professional.
        <br><br>
        AI predictions may be <strong>incorrect</strong>. Always consult a <strong>qualified medical professional</strong> 
        for diagnosis and treatment decisions.
        <br><br>
        <strong>Use at your own risk. The creators are not liable for misuse or incorrect diagnoses.</strong>
        </div>
        """, unsafe_allow_html=True)

# ============================================================
# FOOTER
# ============================================================
st.markdown("---")

st.markdown("""
<div style="text-align: center; padding: 30px; color: #888888; font-size: 13px;">
    <p style="margin: 10px 0;">
    <strong style="color: #667eea;">🧠 NeuroVision AI</strong> | 
    MobileNetV2 | Explainable AI | Grad-CAM
    </p>
    <p style="margin: 10px 0;">
    Built for AI / Deep Learning Research & Education
    </p>
    <p style="margin: 10px 0;">
    Model trained on publicly available brain tumor MRI dataset
    </p>
    <p style="margin-top: 20px; color: #666666; font-size: 12px;">
    © 2026 NeuroVision AI • Designed for Research & Development
    </p>
</div>
""", unsafe_allow_html=True)