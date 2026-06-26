"""Face Region Agent — YuNet/Haar detection, partial-face cues, identity proxy, saliency map."""

from __future__ import annotations

import base64
import logging
import time
from typing import Any, Dict, List, Tuple

import numpy as np

from .face_detect import (
    detect_faces_bgr,
    face_saliency_overlay_png_base64,
    pairwise_identity_proxy,
)

logger = logging.getLogger(__name__)


def _face_overlay_png_base64(rgb: np.ndarray, faces: List[Tuple[int, int, int, int]]) -> str | None:
    try:
        import cv2
    except Exception:
        return None
    canvas = _ensure_rgb_u8(rgb).copy()
    for (x, y, w, h) in faces:
        cv2.rectangle(canvas, (int(x), int(y)), (int(x + w), int(y + h)), (34, 197, 94), 3)
    ok, buf = cv2.imencode(".png", cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))
    if not ok:
        return None
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _ensure_rgb_u8(rgb: np.ndarray) -> np.ndarray:
    if rgb.size == 0:
        return rgb
    if rgb.dtype != np.uint8:
        rgb = np.clip(np.rint(rgb), 0, 255).astype(np.uint8)
    return np.ascontiguousarray(rgb)


def _patch_metrics(rgb: np.ndarray) -> Dict[str, float]:
    from .laplacian_util import laplacian_variance_gray

    import cv2

    if rgb.size == 0:
        return {"sharpness": 0.0, "noise": 0.0}
    rgb = _ensure_rgb_u8(rgb)
    gray_u8 = np.ascontiguousarray(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
    g = gray_u8.astype(np.float64)

    try:
        from scipy.ndimage import gaussian_filter, laplace

        sharp = float(laplace(g).var())
        blurred = gaussian_filter(g, sigma=1.2)
        noise = float((g - blurred).std())
    except Exception:
        sharp = laplacian_variance_gray(gray_u8)
        try:
            blurred_u8 = cv2.GaussianBlur(gray_u8, (5, 5), 0).astype(np.float64)
            noise = float((g - blurred_u8).std())
        except Exception:
            noise = 0.0

    return {"sharpness": sharp, "noise": noise}


def run_face_region(ctx) -> Dict[str, Any]:
    try:
        import cv2
    except Exception:
        return {
            "status": "completed",
            "score": None,
            "summary": "OpenCV not available; face-region checks could not run.",
            "findings": ["Install opencv-python-headless to enable face detection."],
            "limitations": ["Face-region forensics disabled."],
            "data": {"faces_detected": 0, "detector": "none"},
            "error": None,
        }

    started = time.time()
    rgb = ctx.rgb_array
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    img_h, img_w = rgb.shape[:2]

    face_boxes, detector_name = detect_faces_bgr(bgr)
    findings: List[str] = []
    face_records: List[Dict[str, Any]] = []
    score: float = 0.0
    partial_face_count = 0
    small_face_count = 0
    edge_margin = max(4, int(min(img_w, img_h) * 0.02))

    if not face_boxes:
        findings.append(
            f"No faces detected ({detector_name}); face-region analysis skipped for this image."
        )
        return {
            "status": "completed",
            "score": None,
            "summary": "No faces detected.",
            "findings": findings,
            "limitations": ["Non-frontal or very small faces may be missed."],
            "data": {"faces_detected": 0, "detector": detector_name},
            "error": None,
            "duration_ms": int((time.time() - started) * 1000),
        }

    findings.append(f"Face detector: {detector_name} ({len(face_boxes)} face(s)).")

    identity = pairwise_identity_proxy(rgb, face_boxes)
    if identity.get("duplicate_face_hint"):
        findings.append(
            "Multiple faces show very similar texture histograms—possible duplicate/pasted face region."
        )
        score = max(score, 0.58)

    rects = [(x, y, w, h) for x, y, w, h, _ in face_boxes]
    bg_mask = np.ones(rgb.shape[:2], dtype=bool)
    for (x, y, w, h) in rects:
        bg_mask[y : y + h, x : x + w] = False

    bg_rgb = rgb.copy()
    bg_rgb[~bg_mask] = 0
    bg_metrics = _patch_metrics(bg_rgb)

    for i, (x, y, w, h, conf) in enumerate(face_boxes):
        crop = rgb[y : y + h, x : x + w]
        m = _patch_metrics(crop)
        sharp_ratio = (m["sharpness"] + 1.0) / (bg_metrics["sharpness"] + 1.0)
        noise_ratio = (m["noise"] + 1.0) / (bg_metrics["noise"] + 1.0)

        area_ratio = (w * h) / float(img_w * img_h) if img_w * img_h > 0 else 0.0
        touches_left = x <= edge_margin
        touches_top = y <= edge_margin
        touches_right = (x + w) >= (img_w - edge_margin)
        touches_bottom = (y + h) >= (img_h - edge_margin)
        edge_touches = sum((touches_left, touches_top, touches_right, touches_bottom))
        tiny_face = w < 72 or h < 72
        small_face = area_ratio < 0.04 or tiny_face
        partial_face = edge_touches >= 1 and (
            edge_touches >= 2 or small_face or area_ratio < 0.06
        )
        if partial_face:
            partial_face_count += 1
        if small_face:
            small_face_count += 1

        record = {
            "index": i,
            "bbox": [int(x), int(y), int(w), int(h)],
            "detector_confidence": round(conf, 3),
            "area_ratio": round(area_ratio, 4),
            "edge_touches": int(edge_touches),
            "partial_face": partial_face,
            "small_face": small_face,
            "sharpness": round(m["sharpness"], 3),
            "noise": round(m["noise"], 3),
            "sharpness_ratio_vs_bg": round(sharp_ratio, 3),
            "noise_ratio_vs_bg": round(noise_ratio, 3),
        }
        face_records.append(record)

        if partial_face:
            edges = []
            if touches_left:
                edges.append("left")
            if touches_top:
                edges.append("top")
            if touches_right:
                edges.append("right")
            if touches_bottom:
                edges.append("bottom")
            findings.append(
                f"Face #{i}: partial or cropped (touches {'/'.join(edges)} edge(s); "
                f"area {area_ratio * 100:.1f}% of frame)."
            )
            score = max(score, 0.62)
        if small_face and not partial_face:
            findings.append(
                f"Face #{i}: small in frame ({area_ratio * 100:.1f}% area); harder to assess manipulation."
            )
            score = max(score, 0.40)
        if sharp_ratio < 0.5 or sharp_ratio > 2.0:
            findings.append(
                f"Face #{i}: sharpness ratio {sharp_ratio:.2f} vs background (localized editing possible)."
            )
            score = max(score, 0.55)
        if noise_ratio < 0.5 or noise_ratio > 2.0:
            findings.append(f"Face #{i}: noise ratio {noise_ratio:.2f} vs background.")
            score = max(score, 0.45)

    if not any("ratio" in f or "partial" in f or "duplicate" in f for f in findings):
        findings.append(
            f"Detected {len(face_boxes)} face(s); per-face metrics broadly consistent with background."
        )

    if partial_face_count > 0 and score < 0.5:
        score = max(score, 0.55)

    saliency_b64 = face_saliency_overlay_png_base64(rgb, face_boxes)

    summary = (
        f"{len(face_boxes)} face(s) via {detector_name}; no strong localized mismatch."
        if score < 0.4
        else (
            f"{len(face_boxes)} face(s); partial/cropped or texture mismatch—possible face-region manipulation."
            if partial_face_count > 0
            else f"{len(face_boxes)} face(s); texture mismatch vs background."
        )
    )

    return {
        "status": "completed",
        "score": score,
        "summary": summary,
        "findings": findings,
        "limitations": [
            "Identity comparison uses lightweight histogram proxy, not ArcFace embeddings.",
            "Partial-face at edges can be innocent cropping.",
            "YuNet/Haar may miss profile or tiny faces.",
        ],
        "data": {
            "faces_detected": len(face_boxes),
            "detector": detector_name,
            "partial_faces_detected": partial_face_count,
            "small_faces_detected": small_face_count,
            "identity_proxy": identity,
            "image_dimensions": [int(img_w), int(img_h)],
            "background_metrics": bg_metrics,
            "faces": face_records,
            "face_overlay_png_base64": _face_overlay_png_base64(rgb, rects),
            "face_saliency_png_base64": saliency_b64,
        },
        "error": None,
        "duration_ms": int((time.time() - started) * 1000),
    }
