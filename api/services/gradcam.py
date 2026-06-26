"""Localization heatmaps: Grad-CAM on EfficientNetB7 features, with input-gradient fallback."""

from __future__ import annotations

import base64
import logging
from typing import Optional, Tuple

import cv2
import numpy as np
import tensorflow as tf
from tensorflow import keras

logger = logging.getLogger(__name__)


def _last_spatial_layer(eff_model: keras.Model):
    target = None
    for layer in eff_model.layers:
        try:
            shp = layer.output_shape
            if shp is not None and len(shp) == 4:
                target = layer
        except Exception:
            continue
    return target


def _nested_backbones(model: keras.Model):
    """Find nested backbone `Model`s — skip `InputLayer` (not all TF builds expose
    `isinstance(..., InputLayer)` correctly for every tensor-inbound layer)."""
    from tensorflow.keras.layers import InputLayer  # type: ignore

    nested: list[tuple[int, keras.Model]] = []
    for layer in model.layers:
        cls_name = getattr(layer, "__class__", type).__name__
        if cls_name == "InputLayer" or isinstance(layer, InputLayer):
            continue
        if not isinstance(layer, keras.Model):
            continue
        nl = len(getattr(layer, "layers", []))
        if nl < 4:
            continue
        nested.append((nl, layer))
    nested.sort(key=lambda x: x[0], reverse=True)
    return [layer for _, layer in nested]


def _resolve_conv_layer(model: keras.Model):
    candidates = _nested_backbones(model)
    tried: list[keras.Model] = []
    if candidates:
        tried.extend(candidates)
    tried.append(model)

    # Prefer late EfficientNet blocks (spatial maps before global pooling in the backbone).
    for eff in tried:
        for name in (
            "top_conv",
            "block7d_project_conv",
            "block7d_expand_activation",
            "block7c_project_conv",
        ):
            try:
                return eff.get_layer(name)
            except (ValueError, AttributeError, TypeError):
                continue
        layer = _last_spatial_layer(eff)
        if layer is not None:
            return layer

    raise RuntimeError("Could not find a convolutional feature map for Grad-CAM.")


def _gradcam_heatmap(model: keras.Model, img_batch: np.ndarray, pred_index: int) -> Optional[np.ndarray]:
    conv_layer = _resolve_conv_layer(model)
    grad_model = keras.models.Model(
        inputs=model.input,
        outputs=[conv_layer.output, model.output],
    )

    img_batch = np.asarray(img_batch, dtype=np.float32)

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_batch, training=False)
        class_score = predictions[0, pred_index]

    grads = tape.gradient(class_score, conv_outputs)
    if grads is None:
        return None

    pooled_grads = tf.reduce_mean(grads, axis=(1, 2))
    conv_map = conv_outputs[0]
    heatmap = tf.reduce_sum(tf.multiply(pooled_grads[0], conv_map), axis=-1)
    heatmap = tf.maximum(heatmap, 0)
    max_val = tf.reduce_max(heatmap)
    heatmap = heatmap / (max_val + tf.keras.backend.epsilon())
    return heatmap.numpy()


def _input_gradient_heatmap(model: keras.Model, img_batch: np.ndarray, pred_index: int) -> Optional[np.ndarray]:
    """Fallback: |d(score)/d(input)| max over channels — same 128×128 grid as the model input."""
    x = tf.constant(img_batch, dtype=tf.float32)

    with tf.GradientTape() as tape:
        tape.watch(x)
        predictions = model(x, training=False)
        class_score = predictions[0, pred_index]

    grads = tape.gradient(class_score, x)
    if grads is None:
        return None

    g = tf.abs(grads[0])
    hm = tf.reduce_max(g, axis=-1)
    hm = hm / (tf.reduce_max(hm) + tf.keras.backend.epsilon())
    return hm.numpy()


def compute_localization_heatmap(
    model: keras.Model, img_batch: np.ndarray, pred_index: int
) -> tuple[Optional[np.ndarray], Optional[str]]:
    """Grad-CAM on EfficientNetB7 feature maps; falls back to input saliency if needed.

    Returns (heatmap, method) where method is 'grad_cam', 'input_saliency', or None.
    """
    try:
        hm = _gradcam_heatmap(model, img_batch, pred_index)
        if hm is not None and hm.size > 0 and np.isfinite(hm).all():
            return hm, "grad_cam"
    except Exception:
        logger.exception("Grad-CAM failed; trying input-gradient saliency.")

    try:
        hm = _input_gradient_heatmap(model, img_batch, pred_index)
        if hm is not None and hm.size > 0 and np.isfinite(hm).all():
            return hm, "input_saliency"
    except Exception:
        logger.exception("Input-gradient saliency failed.")

    return None, None


def heatmap_to_png_base64(heatmap: np.ndarray, size: Tuple[int, int] = (128, 128)) -> str:
    hm = cv2.resize(heatmap.astype(np.float32), size, interpolation=cv2.INTER_CUBIC)
    hm_u8 = np.uint8(255 * np.clip(hm, 0, 1))
    colored = cv2.applyColorMap(hm_u8, cv2.COLORMAP_JET)
    colored_rgb = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)
    ok, buf = cv2.imencode(".png", cv2.cvtColor(colored_rgb, cv2.COLOR_RGB2BGR))
    if not ok:
        raise RuntimeError("Failed to encode heatmap PNG")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def overlay_heatmap_on_rgb(
    rgb_uint8: np.ndarray, heatmap: np.ndarray, alpha: float = 0.45
) -> str:
    h, w = rgb_uint8.shape[:2]
    hm = cv2.resize(heatmap.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    hm_u8 = np.uint8(255 * np.clip(hm, 0, 1))
    jet = cv2.applyColorMap(hm_u8, cv2.COLORMAP_JET)
    jet_rgb = cv2.cvtColor(jet, cv2.COLOR_BGR2RGB)
    blended = (alpha * jet_rgb + (1.0 - alpha) * rgb_uint8).astype(np.uint8)
    ok, buf = cv2.imencode(".png", cv2.cvtColor(blended, cv2.COLOR_RGB2BGR))
    if not ok:
        raise RuntimeError("Failed to encode overlay PNG")
    return base64.b64encode(buf.tobytes()).decode("ascii")
