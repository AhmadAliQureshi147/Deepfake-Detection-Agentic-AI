"""Model loading utilities."""

from __future__ import annotations

import logging
import os
import threading
from pathlib import Path
from typing import Optional

from tensorflow import keras

from .architecture import build_effatt_model

logger = logging.getLogger(__name__)

try:
    from huggingface_hub import hf_hub_download
except ImportError:  # pragma: no cover
    hf_hub_download = None  # type: ignore[misc, assignment]

IMAGE_SIZE = 128
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_WEIGHTS = _PROJECT_ROOT / "models" / "best_model_effatt.h5"
MODEL_FILENAME = os.environ.get("MODEL_FILENAME", "best_model_effatt.h5").strip() or "best_model_effatt.h5"
MODEL_REPO_ID = os.environ.get("MODEL_REPO_ID", "").strip()

_model_lock = threading.Lock()
_model_instance = None
_model_path: Optional[str] = None
_model_sha256: Optional[str] = None
_model_source: Optional[str] = None


def _resolve_weights_path() -> Optional[str]:
    explicit = os.environ.get("MODEL_WEIGHTS_PATH", "").strip()
    if explicit:
        p = Path(explicit).expanduser()
        if p.is_file():
            # Keep the caller's path; resolving HF cache symlinks to `blobs/`
            # can break Keras 3 weight loading on some installs.
            return str(p)
    if _DEFAULT_WEIGHTS.is_file():
        return str(_DEFAULT_WEIGHTS)
    if MODEL_REPO_ID and hf_hub_download is not None:
        return hf_hub_download(
            repo_id=MODEL_REPO_ID,
            filename=MODEL_FILENAME,
            repo_type="model",
        )
    return None


def _load_from_path(model_path: str):
    global _model_instance, _model_path, _model_sha256, _model_source

    # Weights-only load is reliable on Keras 3; a full `load_model` attempt can
    # leave the runtime in a state where `load_weights` on the same file fails.
    model = build_effatt_model(input_shape=(IMAGE_SIZE, IMAGE_SIZE, 3))
    model.load_weights(model_path)
    _model_instance = model
    _model_path = model_path
    _model_source = "weights_only"
    if _model_sha256 is None:
        _model_sha256 = _file_sha256(model_path)
    return model


def load_model():
    """Load trained weights (singleton).

    Resolution order:
    1. ``MODEL_WEIGHTS_PATH`` if set and the file exists
    2. ``models/best_model_effatt.h5`` in the project root
    3. Hugging Face Hub when ``MODEL_REPO_ID`` is set

    Returns:
        Loaded Keras model or None if loading fails
    """
    global _model_instance
    with _model_lock:
        if _model_instance is not None:
            return _model_instance
        try:
            model_path = _resolve_weights_path()
            if not model_path:
                logger.error(
                    "Local model weights not found. Copy models/best_model_effatt.h5 into the project "
                    "or set MODEL_REPO_ID / MODEL_WEIGHTS_PATH in .env."
                )
                return None
            return _load_from_path(model_path)
        except Exception:
            logger.exception("Local model load failed (check CUDA/CPU and models/best_model_effatt.h5).")
            return None


def model_provenance() -> dict:
    return {
        "model_repo_id": MODEL_REPO_ID or None,
        "model_filename": MODEL_FILENAME,
        "model_path": _model_path,
        "model_sha256": _model_sha256,
        "model_source": _model_source,
        "keras_version": getattr(keras, "__version__", None),
    }


def _file_sha256(path: str) -> str | None:
    try:
        h = hashlib.sha256()
        p = Path(path)
        with p.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
        return h.hexdigest()
    except Exception:
        return None
