"""Local Model Agent tool - wraps the existing TensorFlow detector + Grad-CAM.

Re-uses the singleton in `src/model/loader.py` and the localization helpers
in `api/services/gradcam.py` so the agentic flow does not duplicate model
load or inference logic.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Dict

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


def _empty(reason: str) -> Dict[str, Any]:
    return {
        "status": "error",
        "score": None,
        "summary": reason,
        "findings": [reason],
        "limitations": [
            "Neural detector weights could not be loaded; other evidence agents may still run.",
            "On a new PC: run ./setup.sh (do not copy .venv from another machine), include models/best_model_effatt.h5, "
            "and set FORCE_CPU_INFERENCE=1 in .env if you see CUDA/cuInit errors.",
        ],
        "data": {"model_loaded": False},
        "error": "model_not_loaded",
    }


def run_local_model(ctx) -> Dict[str, Any]:
    """Run the existing EfficientNetB7 + attention model and Grad-CAM.

    Returns a normalized evidence dict; `data` carries the raw fields the
    legacy /api/analyze response used (label, prob_fake, prob_real,
    heatmap_png_base64, overlay_png_base64) so the response stays
    backwards-compatible.
    """

    started = time.time()
    try:
        from model.loader import IMAGE_SIZE, load_model, model_provenance
        from preprocessing import preprocess_image
        from api.services.gradcam import (
            compute_localization_heatmap,
            heatmap_to_png_base64,
            overlay_heatmap_on_rgb,
        )
    except Exception as exc:
        logger.exception("Local model imports failed.")
        return {
            "status": "error",
            "score": None,
            "summary": "Local detector imports failed.",
            "findings": [],
            "limitations": ["Local TensorFlow stack unavailable in this environment."],
            "data": {},
            "error": str(exc),
        }

    model = load_model()
    if model is None:
        return _empty("Local detector model failed to load (no Hugging Face cache?).")

    arr = preprocess_image(ctx.pil_image)
    if arr is None:
        return {
            "status": "error",
            "score": None,
            "summary": "Preprocessing failed for local detector.",
            "findings": [],
            "limitations": ["Image could not be preprocessed for the local model."],
            "data": {},
            "error": "preprocess_failed",
        }

    batch = np.expand_dims(arr, axis=0)
    pred = model.predict(batch, verbose=0)
    probs = np.asarray(pred).squeeze().astype(float)
    if probs.ndim == 0 or probs.size < 2:
        return {
            "status": "error",
            "score": None,
            "summary": "Local detector produced an unexpected output shape.",
            "findings": [],
            "limitations": [f"Model returned shape {probs.shape}."],
            "data": {},
            "error": "bad_output_shape",
        }

    from api.services.calibration import calibrate_binary_probs, calibration_temperature

    prob_fake = float(probs[0])
    prob_real = float(probs[1])
    prob_fake, prob_real, calibrated = calibrate_binary_probs(prob_fake, prob_real)
    probs = np.array([prob_fake, prob_real])
    idx = int(np.argmax(probs))
    labels = ["Fake", "Real"]
    label = labels[idx]
    confidence_percent = float(probs[idx]) * 100.0

    heatmap_b64 = None
    overlay_b64 = None
    localization_method = None
    try:
        hm, localization_method = compute_localization_heatmap(model, batch, idx)
        if hm is not None:
            heatmap_b64 = heatmap_to_png_base64(hm, (IMAGE_SIZE, IMAGE_SIZE))
            rgb_display = np.array(
                ctx.pil_image.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.LANCZOS)
            )
            overlay_b64 = overlay_heatmap_on_rgb(rgb_display, hm, alpha=0.45)
    except Exception:
        logger.exception("Localization heatmap generation failed.")
        heatmap_b64 = None
        overlay_b64 = None
        localization_method = None

    findings = [
        f"EfficientNetB7+attention predicted {label} (class {idx}) with {confidence_percent:.2f}% confidence.",
        f"P(synthetic)={prob_fake*100:.2f}% / P(authentic)={prob_real*100:.2f}%.",
    ]
    if calibrated:
        findings.append(
            f"Probabilities temperature-scaled (T={calibration_temperature():.2f}) for calibration."
        )
    if localization_method:
        findings.append(f"Spatial attribution available via {localization_method}.")

    duration_ms = int((time.time() - started) * 1000)

    return {
        "status": "completed",
        "score": prob_fake,
        "summary": f"{label} with {confidence_percent:.2f}% softmax confidence.",
        "findings": findings,
        "limitations": [
            "Set MODEL_CALIBRATION_TEMPERATURE in .env to tune softmax calibration (default 1.0).",
            "Trained on a finite mix of GAN/diffusion generators; novel models may evade detection.",
        ],
        "data": {
            "label": label,
            "label_index": idx,
            "confidence_percent": round(confidence_percent, 4),
            "prob_fake": round(prob_fake, 6),
            "prob_real": round(prob_real, 6),
            "preprocessing": "training_match",
            "localization_method": localization_method,
            "heatmap_png_base64": heatmap_b64,
            "overlay_png_base64": overlay_b64,
            "calibrated": calibrated,
            "calibration_temperature": calibration_temperature(),
            "provenance": {
                **model_provenance(),
                "analysis_engine": "tensorflow_keras",
            },
        },
        "error": None,
        "duration_ms": duration_ms,
    }
