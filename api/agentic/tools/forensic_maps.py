"""PNG forensic map helpers (ELA, noise residual) for reports."""

from __future__ import annotations

import base64
import io
from typing import Optional, Tuple

import numpy as np
from PIL import Image


def _array_to_png_b64(rgb_u8: np.ndarray) -> Optional[str]:
    if rgb_u8.size == 0:
        return None
    try:
        import cv2

        bgr = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR)
        ok, buf = cv2.imencode(".png", bgr)
        if not ok:
            return None
        return base64.b64encode(buf.tobytes()).decode("ascii")
    except Exception:
        try:
            img = Image.fromarray(rgb_u8)
            bio = io.BytesIO()
            img.save(bio, format="PNG")
            return base64.b64encode(bio.getvalue()).decode("ascii")
        except Exception:
            return None


def ela_heatmap_rgb(pil_image: Image.Image, quality: int = 90) -> Tuple[np.ndarray, float]:
    """Return RGB heatmap (JET-colored) and mean absolute ELA energy."""
    buf = io.BytesIO()
    pil_image.convert("RGB").save(buf, "JPEG", quality=quality)
    buf.seek(0)
    resaved = Image.open(buf).convert("RGB")
    a = np.asarray(pil_image.convert("RGB"), dtype=np.int16)
    b = np.asarray(resaved, dtype=np.int16)
    diff = np.abs(a - b).astype(np.float32)
    mean_ela = float(diff.mean())
    gray = diff.mean(axis=2)
    mx = float(gray.max()) + 1e-6
    norm = (gray / mx * 255.0).astype(np.uint8)
    try:
        import cv2

        colored = cv2.applyColorMap(norm, cv2.COLORMAP_JET)
        return cv2.cvtColor(colored, cv2.COLOR_BGR2RGB), mean_ela
    except Exception:
        rgb = np.stack([norm, norm // 2, 255 - norm], axis=-1)
        return rgb, mean_ela


def noise_residual_map_rgb(rgb: np.ndarray) -> np.ndarray:
    """Highlight high-frequency noise residual (grayscale JET)."""
    try:
        import cv2
    except Exception:
        return np.zeros((1, 1, 3), dtype=np.uint8)

    if rgb.dtype != np.uint8:
        rgb = np.clip(np.rint(rgb), 0, 255).astype(np.uint8)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    residual = np.abs(gray - blur)
    mx = float(residual.max()) + 1e-6
    norm = (residual / mx * 255.0).astype(np.uint8)
    colored = cv2.applyColorMap(norm, cv2.COLORMAP_VIRIDIS)
    return cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)


def ela_heatmap_png_base64(pil_image: Image.Image, quality: int = 90) -> Tuple[Optional[str], float]:
    rgb, mean_ela = ela_heatmap_rgb(pil_image, quality)
    return _array_to_png_b64(rgb), mean_ela


def noise_residual_png_base64(rgb: np.ndarray) -> Optional[str]:
    return _array_to_png_b64(noise_residual_map_rgb(rgb))
