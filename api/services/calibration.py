"""Optional temperature scaling for detector softmax outputs."""

from __future__ import annotations

import os
from typing import Tuple

import numpy as np


def calibration_temperature() -> float:
    try:
        t = float(os.environ.get("MODEL_CALIBRATION_TEMPERATURE", "1.0") or "1.0")
    except (TypeError, ValueError):
        t = 1.0
    return max(0.05, min(5.0, t))


def calibrate_binary_probs(prob_fake: float, prob_real: float) -> Tuple[float, float, bool]:
    """Apply temperature scaling to a 2-class probability pair.

    Returns (prob_fake, prob_real, was_applied).
    """
    t = calibration_temperature()
    if abs(t - 1.0) < 1e-6:
        return prob_fake, prob_real, False
    p = np.array([max(1e-9, prob_fake), max(1e-9, prob_real)], dtype=np.float64)
    logits = np.log(p)
    scaled = np.exp(logits / t)
    scaled /= scaled.sum()
    return float(scaled[0]), float(scaled[1]), True
