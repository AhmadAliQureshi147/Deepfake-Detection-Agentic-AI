"""Visual Forensics Agent tool.

Computes a small set of classic image-forensic features:
- Error Level Analysis (ELA) energy
- Laplacian sharpness
- High-frequency noise residual energy
- 8x8 JPEG block discontinuity score
- FFT periodicity hint (resampling clue)

All checks use only OpenCV / Pillow / NumPy so they work out of the box
in the existing API container; no extra binaries are required.
"""

from __future__ import annotations

import io
import logging
import time
from typing import Any, Dict, List

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

ELA_HIGH = 10.0


def _ela_energy(pil_image: Image.Image, quality: int = 90) -> float:
    """Mean absolute pixel difference after one JPEG re-save round-trip."""
    buf = io.BytesIO()
    pil_image.save(buf, "JPEG", quality=quality)
    buf.seek(0)
    resaved = Image.open(buf).convert("RGB")
    a = np.asarray(pil_image.convert("RGB"), dtype=np.int16)
    b = np.asarray(resaved, dtype=np.int16)
    diff = np.abs(a - b).astype(np.float32)
    return float(diff.mean())


def _laplacian_var(rgb: np.ndarray) -> float:
    try:
        import cv2

        from .laplacian_util import laplacian_variance_gray
    except Exception:
        return float("nan")
    if rgb.size == 0:
        return float("nan")
    if rgb.dtype != np.uint8:
        rgb = np.clip(np.rint(rgb), 0, 255).astype(np.uint8)
    rgb = np.ascontiguousarray(rgb)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return laplacian_variance_gray(gray)


def _noise_residual(rgb: np.ndarray) -> float:
    try:
        import cv2
    except Exception:
        return float("nan")
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    residual = gray - blurred
    return float(residual.std())


def _block_grid_score(rgb: np.ndarray) -> float:
    """Sum of column/row gradient differences at 8-pixel boundaries vs other
    boundaries. Higher = more JPEG-like 8x8 block structure."""
    try:
        import cv2
    except Exception:
        return float("nan")
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    dx = np.abs(np.diff(gray, axis=1))
    dy = np.abs(np.diff(gray, axis=0))
    if dx.size == 0 or dy.size == 0:
        return 0.0
    cols = dx.shape[1]
    rows = dy.shape[0]
    boundary_cols = [c for c in range(7, cols, 8)]
    boundary_rows = [r for r in range(7, rows, 8)]
    if not boundary_cols or not boundary_rows:
        return 0.0
    boundary = (dx[:, boundary_cols].mean() + dy[boundary_rows, :].mean()) / 2.0
    overall = (dx.mean() + dy.mean()) / 2.0
    if overall <= 1e-6:
        return 0.0
    return float((boundary - overall) / overall)


def _fft_periodicity(rgb: np.ndarray) -> float:
    """Crude spectral peak-to-mean ratio - high values can hint at upsampling."""
    try:
        import cv2
    except Exception:
        return float("nan")
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    if gray.size == 0:
        return 0.0
    f = np.fft.fftshift(np.fft.fft2(gray))
    mag = np.log1p(np.abs(f))
    h, w = mag.shape
    cy, cx = h // 2, w // 2
    mask = np.ones_like(mag, dtype=bool)
    rr = max(8, min(h, w) // 16)
    mask[cy - rr : cy + rr, cx - rr : cx + rr] = False
    high = mag[mask]
    if high.size == 0:
        return 0.0
    return float((high.max() - high.mean()) / (high.std() + 1e-6))


def _jpeg_quantization_signal(pil_image: Image.Image) -> Dict[str, float]:
    """Extract lightweight JPEG quantization signals when available."""
    q = getattr(pil_image, "quantization", None)
    if not isinstance(q, dict) or not q:
        return {"present": 0.0, "mean_q": 0.0, "std_q": 0.0}
    vals: List[float] = []
    for _k, table in q.items():
        try:
            vals.extend(float(x) for x in table)
        except Exception:
            continue
    if not vals:
        return {"present": 0.0, "mean_q": 0.0, "std_q": 0.0}
    arr = np.asarray(vals, dtype=np.float32)
    return {
        "present": 1.0,
        "mean_q": float(arr.mean()),
        "std_q": float(arr.std()),
    }


def _noise_consistency_proxy(rgb: np.ndarray) -> float:
    """Proxy for PRNU-like consistency: patch-level residual variance stability.

    Lower values suggest more homogeneous sensor-like residuals; very high values
    suggest inconsistent processing across regions.
    """
    try:
        import cv2
    except Exception:
        return float("nan")
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    h, w = gray.shape
    if h < 64 or w < 64:
        return float("nan")
    patches = []
    ph, pw = max(32, h // 8), max(32, w // 8)
    for y in range(0, h - ph + 1, ph):
        for x in range(0, w - pw + 1, pw):
            p = gray[y : y + ph, x : x + pw]
            blur = cv2.GaussianBlur(p, (5, 5), 0)
            residual = p - blur
            patches.append(float(residual.std()))
    arr = np.asarray(patches, dtype=np.float32)
    if arr.size < 4:
        return float("nan")
    return float(arr.std() / (arr.mean() + 1e-6))


def _copy_move_proxy(rgb: np.ndarray) -> float:
    """Simple copy-move proxy via ORB descriptor self-matches."""
    try:
        import cv2
    except Exception:
        return float("nan")
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    orb = cv2.ORB_create(nfeatures=800)
    kp, des = orb.detectAndCompute(gray, None)
    if des is None or len(kp) < 20:
        return 0.0
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    matches = bf.knnMatch(des, des, k=3)
    good = 0
    total = 0
    for triplet in matches:
        if len(triplet) < 3:
            continue
        m0, m1, _m2 = triplet
        if m0.trainIdx == m0.queryIdx:
            m0 = m1
        q = kp[m0.queryIdx].pt
        t = kp[m0.trainIdx].pt
        dist = np.hypot(q[0] - t[0], q[1] - t[1])
        if dist < 24:  # near-identical neighborhood, not useful
            continue
        total += 1
        if m0.distance < 32:
            good += 1
    if total == 0:
        return 0.0
    return float(good / total)


def run_visual_forensics(ctx) -> Dict[str, Any]:
    started = time.time()
    findings: List[str] = []
    data: Dict[str, Any] = {}

    try:
        from .forensic_maps import ela_heatmap_png_base64, noise_residual_png_base64

        rgb = ctx.rgb_array
        ela = _ela_energy(ctx.pil_image)
        sharp = _laplacian_var(rgb)
        noise = _noise_residual(rgb)
        block = _block_grid_score(rgb)
        fft_peak = _fft_periodicity(rgb)
        qsig = _jpeg_quantization_signal(ctx.pil_image)
        noise_consistency = _noise_consistency_proxy(rgb)
        copy_move = _copy_move_proxy(rgb)
        ela_map_b64, ela_map_mean = ela_heatmap_png_base64(ctx.pil_image, 90)
        noise_map_b64 = noise_residual_png_base64(rgb)
        double_jpeg_hint = ela >= ELA_HIGH and not np.isnan(block) and block > 0.02
    except Exception as exc:
        logger.exception("Visual forensics failed.")
        return {
            "status": "error",
            "score": None,
            "summary": "Visual forensic checks failed.",
            "findings": [],
            "limitations": ["Numerical analysis raised an exception."],
            "data": {},
            "error": str(exc),
        }

    data.update(
        {
            "ela_mean_abs_diff": round(ela, 4),
            "laplacian_variance": None if np.isnan(sharp) else round(sharp, 4),
            "noise_residual_std": None if np.isnan(noise) else round(noise, 4),
            "jpeg_block_grid_excess": None if np.isnan(block) else round(block, 4),
            "fft_periodicity_score": None if np.isnan(fft_peak) else round(fft_peak, 4),
            "jpeg_quantization_present": bool(qsig.get("present", 0.0) > 0.5),
            "jpeg_quantization_mean": round(float(qsig.get("mean_q", 0.0)), 4),
            "jpeg_quantization_std": round(float(qsig.get("std_q", 0.0)), 4),
            "noise_consistency_proxy": None
            if np.isnan(noise_consistency)
            else round(noise_consistency, 4),
            "copy_move_proxy": None if np.isnan(copy_move) else round(copy_move, 4),
            "double_jpeg_reencode_hint": bool(double_jpeg_hint),
            "ela_heatmap_png_base64": ela_map_b64,
            "noise_residual_map_png_base64": noise_map_b64,
            "ela_heatmap_mean": round(ela_map_mean, 4) if ela_map_b64 else None,
        }
    )

    score: float = 0.0

    if double_jpeg_hint:
        findings.append(
            "Elevated ELA with JPEG block structure—consistent with prior compression or re-encoding."
        )
        score = max(score, 0.38)

    if not np.isnan(sharp) and sharp < 60:
        findings.append(f"Low Laplacian sharpness ({sharp:.1f}); image may be heavily smoothed (common in diffusion outputs).")
        score = max(score, 0.45)
    if not np.isnan(sharp) and sharp > 600:
        findings.append(f"Very high Laplacian sharpness ({sharp:.1f}); possible aggressive sharpening or AI upscaling.")
        score = max(score, 0.35)

    if ela > 12:
        findings.append(f"Elevated ELA energy ({ela:.2f}); inconsistent compression history is plausible.")
        score = max(score, 0.40)
    elif ela < 2:
        findings.append(f"Very low ELA energy ({ela:.2f}); image may be already heavily compressed or freshly rendered.")

    if not np.isnan(block) and block < -0.05:
        findings.append("8x8 block grid is weaker than overall texture (atypical for camera JPEGs).")
        score = max(score, 0.35)

    if not np.isnan(fft_peak) and fft_peak > 6.0:
        findings.append(f"Strong periodic spectral peak ({fft_peak:.2f}); possible resampling/upscaling artifact.")
        score = max(score, 0.35)

    if qsig.get("present", 0.0) > 0.5:
        findings.append(
            f"JPEG quantization tables present (mean={float(qsig.get('mean_q', 0.0)):.1f}, std={float(qsig.get('std_q', 0.0)):.1f})."
        )
    else:
        findings.append("No JPEG quantization table data exposed by decoder.")

    if not np.isnan(noise_consistency) and noise_consistency > 0.45:
        findings.append(
            f"Patch-level noise consistency proxy is high ({noise_consistency:.2f}); inconsistent local processing is plausible."
        )
        score = max(score, 0.30)

    if not np.isnan(copy_move) and copy_move > 0.25:
        findings.append(
            f"Copy-move proxy is elevated ({copy_move:.2f}); repeated local structures may exist."
        )
        score = max(score, 0.30)

    if not findings:
        findings.append("Numerical visual forensics within typical camera-photo ranges.")

    duration_ms = int((time.time() - started) * 1000)

    summary = "No strong synthetic visual artifacts." if score < 0.35 else "Visual artifacts consistent with synthetic or heavily processed origin."

    return {
        "status": "completed",
        "score": score,
        "summary": summary,
        "findings": findings,
        "limitations": [
            "Heuristic numerical features only; not forensic ground truth.",
            "Compression history alone cannot prove or disprove AI generation.",
        ],
        "data": data,
        "error": None,
        "duration_ms": duration_ms,
    }
