"""Face detection (YuNet ONNX with Haar fallback) and lightweight identity proxies."""

from __future__ import annotations

import logging
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

YUNET_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_detection_yunet/face_detection_yunet_2023mar.onnx"
)
_REPO_ROOT = Path(__file__).resolve().parents[3]
YUNET_PATH = _REPO_ROOT / "models" / "face_detection_yunet_2023mar.onnx"


def ensure_yunet_model() -> Optional[Path]:
    if YUNET_PATH.is_file():
        return YUNET_PATH
    try:
        YUNET_PATH.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(YUNET_URL, YUNET_PATH)
        if YUNET_PATH.is_file():
            return YUNET_PATH
    except Exception:
        logger.info("YuNet model download failed; using Haar cascade fallback.")
    return None


def detect_faces_bgr(
    bgr: np.ndarray, min_confidence: float = 0.55
) -> Tuple[List[Tuple[int, int, int, int, float]], str]:
    """Return list of (x, y, w, h, confidence) and detector name."""
    import cv2

    h, w = bgr.shape[:2]
    model = ensure_yunet_model()
    if model is not None:
        try:
            detector = cv2.FaceDetectorYN.create(
                str(model),
                "",
                (w, h),
                score_threshold=float(min_confidence),
                nms_threshold=0.3,
                top_k=5000,
            )
            detector.setInputSize((w, h))
            _, faces = detector.detect(bgr)
            if faces is not None and len(faces) > 0:
                out: List[Tuple[int, int, int, int, float]] = []
                for row in faces:
                    conf = float(row[-1])
                    if conf < min_confidence:
                        continue
                    x, y, fw, fh = int(row[0]), int(row[1]), int(row[2]), int(row[3])
                    if fw < 20 or fh < 20:
                        continue
                    out.append((x, y, fw, fh, conf))
                if out:
                    return out, "yunet"
        except Exception:
            logger.exception("YuNet detection failed; falling back to Haar.")

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    if cascade.empty():
        return [], "none"
    rects = cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(40, 40))
    out = [(int(x), int(y), int(w), int(h), 0.7) for (x, y, w, h) in rects]
    return out, "haar"


def _face_histogram(rgb: np.ndarray) -> Optional[np.ndarray]:
    import cv2

    if rgb.size == 0:
        return None
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    hist = cv2.calcHist([gray], [0], None, [48], [0, 256])
    cv2.normalize(hist, hist)
    return hist


def pairwise_identity_proxy(rgb: np.ndarray, boxes: List[Tuple[int, int, int, int, float]]) -> Dict[str, Any]:
    """Lightweight multi-face similarity (not ArcFace — avoids heavy deps)."""
    import cv2

    if len(boxes) < 2:
        return {"pair_count": 0, "min_bhattacharyya": None, "duplicate_face_hint": False}

    hists = []
    for x, y, w, h, _ in boxes:
        crop = rgb[y : y + h, x : x + w]
        hist = _face_histogram(crop)
        if hist is not None:
            hists.append(hist)
    if len(hists) < 2:
        return {"pair_count": 0, "min_bhattacharyya": None, "duplicate_face_hint": False}

    dists: List[float] = []
    for i in range(len(hists)):
        for j in range(i + 1, len(hists)):
            d = float(cv2.compareHist(hists[i], hists[j], cv2.HISTCMP_BHATTACHARYYA))
            dists.append(d)
    min_d = min(dists) if dists else None
    duplicate = min_d is not None and min_d < 0.12
    return {
        "pair_count": len(dists),
        "min_bhattacharyya": round(min_d, 4) if min_d is not None else None,
        "duplicate_face_hint": duplicate,
        "pairwise_distances": [round(d, 4) for d in dists[:6]],
    }


def face_saliency_overlay_png_base64(
    rgb: np.ndarray, boxes: List[Tuple[int, int, int, int, float]]
) -> Optional[str]:
    """Face-region emphasis map (Laplacian saliency inside face boxes)."""
    if not boxes:
        return None
    try:
        import cv2

        from .forensic_maps import _array_to_png_b64
        from .laplacian_util import laplacian_variance_gray
    except Exception:
        return None

    if rgb.dtype != np.uint8:
        rgb = np.clip(np.rint(rgb), 0, 255).astype(np.uint8)
    h, w = rgb.shape[:2]
    sal = np.zeros((h, w), dtype=np.float32)
    for x, y, fw, fh, _ in boxes:
        crop = rgb[y : y + fh, x : x + fw]
        if crop.size == 0:
            continue
        g = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
        lv = laplacian_variance_gray(g)
        sal[y : y + fh, x : x + fw] = lv
    mx = float(sal.max()) + 1e-6
    norm = (sal / mx * 255).astype(np.uint8)
    mask = (norm > 20).astype(np.float32)
    overlay = rgb.copy().astype(np.float32)
    colored = cv2.applyColorMap(norm, cv2.COLORMAP_INFERNO)
    colored = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB).astype(np.float32)
    for c in range(3):
        overlay[:, :, c] = overlay[:, :, c] * (1 - 0.55 * mask) + colored[:, :, c] * (0.55 * mask)
    out_u8 = np.clip(overlay, 0, 255).astype(np.uint8)
    for x, y, fw, fh, _ in boxes:
        cv2.rectangle(out_u8, (x, y), (x + fw, y + fh), (34, 197, 94), 2)
    return _array_to_png_b64(out_u8)
