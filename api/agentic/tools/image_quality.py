"""Image quality & compression forensics for deepfake screening.

Targets signals common in shared / re-encoded / low-quality uploads:
- Low resolution (small dimensions, low megapixels)
- High compression (low bytes-per-pixel, heavy JPEG)
- Re-encoding (elevated multi-quality ELA, double-compression hints)
- Unreliable-for-verdict flag when quality is too poor for confident calls
"""

from __future__ import annotations

import io
import logging
import os
import time
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

# Heuristic thresholds (tuned for typical phone/social uploads).
MIN_DIM_LOW = 320
MIN_DIM_VERY_LOW = 160
MEGAPIXELS_LOW = 0.25
MEGAPIXELS_VERY_LOW = 0.08
BYTES_PER_PIXEL_HIGH_COMPRESSION = 0.12
BYTES_PER_PIXEL_EXTREME = 0.06
ELA_HIGH = 10.0
ELA_VERY_HIGH = 16.0


def _ela_at_quality(pil_image: Image.Image, quality: int) -> float:
    buf = io.BytesIO()
    pil_image.save(buf, "JPEG", quality=quality)
    buf.seek(0)
    resaved = Image.open(buf).convert("RGB")
    a = np.asarray(pil_image.convert("RGB"), dtype=np.int16)
    b = np.asarray(resaved, dtype=np.int16)
    return float(np.abs(a - b).astype(np.float32).mean())


def _estimate_jpeg_quality_bracket(pil_image: Image.Image) -> Tuple[int, float]:
    """Return (best-guess quality bracket, mean ELA across qualities)."""
    qualities = (95, 85, 75, 65, 55)
    elas = [_ela_at_quality(pil_image, q) for q in qualities]
    mean_ela = float(np.mean(elas)) if elas else 0.0
    # Higher ELA at low re-save quality often means source was already heavily compressed.
    if mean_ela >= ELA_VERY_HIGH:
        return 55, mean_ela
    if mean_ela >= ELA_HIGH:
        return 65, mean_ela
    if mean_ela >= 6.0:
        return 75, mean_ela
    return 85, mean_ela


def run_image_quality(ctx) -> Dict[str, Any]:
    started = time.time()
    findings: List[str] = []
    limitations: List[str] = [
        "Resolution and compression heuristics cannot prove AI generation; they flag unreliable or heavily processed uploads.",
    ]

    w = int(ctx.width or 0)
    h = int(ctx.height or 0)
    megapixels = (w * h) / 1_000_000.0 if w > 0 and h > 0 else 0.0
    min_dim = min(w, h) if w > 0 and h > 0 else 0

    file_bytes = len(ctx.image_bytes) if ctx.image_bytes else 0
    try:
        file_bytes = max(file_bytes, os.path.getsize(str(ctx.image_path)))
    except OSError:
        pass
    bpp = file_bytes / float(w * h) if w > 0 and h > 0 else 0.0

    try:
        ela90 = _ela_at_quality(ctx.pil_image, 90)
        ela75 = _ela_at_quality(ctx.pil_image, 75)
        ela55 = _ela_at_quality(ctx.pil_image, 55)
        q_bracket, ela_mean = _estimate_jpeg_quality_bracket(ctx.pil_image)
    except Exception as exc:
        logger.exception("Image quality ELA failed.")
        return {
            "status": "error",
            "score": None,
            "summary": "Image quality analysis failed.",
            "findings": [],
            "limitations": limitations,
            "data": {},
            "error": str(exc),
        }

    reencode_spread = max(ela90, ela75, ela55) - min(ela90, ela75, ela55)
    double_reencode_hint = ela90 >= ELA_HIGH and ela75 >= ELA_HIGH
    high_compression = bpp > 0 and bpp < BYTES_PER_PIXEL_HIGH_COMPRESSION
    extreme_compression = bpp > 0 and bpp < BYTES_PER_PIXEL_EXTREME
    low_resolution = min_dim > 0 and min_dim < MIN_DIM_LOW
    very_low_resolution = min_dim > 0 and min_dim < MIN_DIM_VERY_LOW
    low_mp = megapixels < MEGAPIXELS_LOW
    very_low_mp = megapixels < MEGAPIXELS_VERY_LOW

    flags: Dict[str, bool] = {
        "low_resolution": low_resolution,
        "very_low_resolution": very_low_resolution,
        "low_megapixels": low_mp,
        "high_compression": high_compression,
        "extreme_compression": extreme_compression,
        "reencoding_suspected": double_reencode_hint or reencode_spread >= 4.0,
        "elevated_ela": ela_mean >= ELA_HIGH,
    }

    unreliable_for_verdict = (
        very_low_resolution or very_low_mp or extreme_compression
        or (low_resolution and high_compression)
    )
    flags["unreliable_for_verdict"] = unreliable_for_verdict

    score = 0.0
    if very_low_resolution or very_low_mp:
        findings.append(
            f"Very low resolution ({w}x{h}, {megapixels:.2f} MP); detector and face tools are less reliable."
        )
        score = max(score, 0.55)
    elif low_resolution or low_mp:
        findings.append(
            f"Low resolution ({w}x{h}, {megapixels:.2f} MP); common in chat forwards and cropped shares."
        )
        score = max(score, 0.42)

    if extreme_compression:
        findings.append(
            f"Extreme compression (≈{bpp:.3f} bytes/pixel); heavy JPEG or multiple saves likely."
        )
        score = max(score, 0.50)
    elif high_compression:
        findings.append(
            f"High compression (≈{bpp:.3f} bytes/pixel); re-sharing may hide generative artifacts."
        )
        score = max(score, 0.38)

    if double_reencode_hint:
        findings.append(
            f"Re-encoding suspected: elevated ELA at multiple JPEG qualities (Q90={ela90:.1f}, Q75={ela75:.1f})."
        )
        score = max(score, 0.45)
    elif reencode_spread >= 4.0:
        findings.append(
            f"Inconsistent compression history (ELA spread {reencode_spread:.1f} across quality levels)."
        )
        score = max(score, 0.35)

    if unreliable_for_verdict:
        findings.append(
            "Quality profile marked unreliable for a high-confidence verdict—prefer human review or a higher-resolution original."
        )
        score = max(score, 0.58)

    if not findings:
        findings.append(
            f"Resolution and compression within typical range ({w}x{h}, {megapixels:.2f} MP, bpp≈{bpp:.3f})."
        )

    data: Dict[str, Any] = {
        "width": w,
        "height": h,
        "min_dimension": min_dim,
        "megapixels": round(megapixels, 4),
        "file_bytes": file_bytes,
        "bytes_per_pixel": round(bpp, 5) if bpp else None,
        "ela_q90": round(ela90, 4),
        "ela_q75": round(ela75, 4),
        "ela_q55": round(ela55, 4),
        "ela_mean_across_qualities": round(ela_mean, 4),
        "ela_spread": round(reencode_spread, 4),
        "jpeg_quality_bracket_estimate": q_bracket,
        "quality_flags": flags,
    }

    summary = (
        "Resolution and compression acceptable for screening."
        if score < 0.35
        else "Low quality, heavy compression, or re-encoding—deepfake signals may be masked or unreliable."
    )

    return {
        "status": "completed",
        "score": round(min(1.0, score), 4),
        "summary": summary,
        "findings": findings,
        "limitations": limitations,
        "data": data,
        "error": None,
        "duration_ms": int((time.time() - started) * 1000),
    }
