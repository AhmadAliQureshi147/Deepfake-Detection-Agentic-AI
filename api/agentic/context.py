"""Per-request investigation context.

A `InvestigationContext` is created once per upload, shared across every
agent/tool, and torn down (temp dir removed) when the run finishes. Tools
should read from the cached fields rather than re-decoding the image.
"""

from __future__ import annotations

import hashlib
import io
import logging
import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


@dataclass
class InvestigationContext:
    image_bytes: bytes
    filename: str
    sha256: str
    mime: str
    width: int
    height: int
    pil_image: Image.Image
    rgb_array: np.ndarray
    tmp_dir: Path
    image_path: Path
    extras: Dict[str, Any] = field(default_factory=dict)
    settings: "AgenticSettings" = field(default_factory=lambda: AgenticSettings())

    def cleanup(self) -> None:
        try:
            shutil.rmtree(self.tmp_dir, ignore_errors=True)
        except Exception:
            logger.exception("Failed to remove temp dir %s", self.tmp_dir)


@dataclass
class AgenticSettings:
    """Runtime configuration loaded from environment variables."""

    openai_api_key: Optional[str] = None
    openai_model: str = "gpt-4o-mini"
    openai_base_url: Optional[str] = None
    sightengine_user: Optional[str] = None
    sightengine_secret: Optional[str] = None
    timeout_seconds: int = 60
    tool_timeout_seconds: int = 20
    include_raw_sightengine: bool = False
    max_concurrent_crews: int = 1
    exiftool_path: Optional[str] = None
    tesseract_path: Optional[str] = None
    fusion_weights: "FusionWeights" = field(default_factory=lambda: FusionWeights())
    fusion_core_blend: float = 0.85

    @classmethod
    def from_env(cls) -> "AgenticSettings":
        import os

        def _f(name: str, default: float) -> float:
            try:
                return float(os.environ.get(name, default))
            except (TypeError, ValueError):
                return default

        def _i(name: str, default: int) -> int:
            try:
                return int(os.environ.get(name, default))
            except (TypeError, ValueError):
                return default

        return cls(
            openai_api_key=os.environ.get("OPENAI_API_KEY") or None,
            openai_model=os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
            openai_base_url=(os.environ.get("OPENAI_BASE_URL") or "").strip() or None,
            sightengine_user=os.environ.get("SIGHTENGINE_API_USER") or None,
            sightengine_secret=os.environ.get("SIGHTENGINE_API_SECRET") or None,
            timeout_seconds=_i("AGENTIC_TIMEOUT_SECONDS", 60),
            tool_timeout_seconds=_i("AGENTIC_TOOL_TIMEOUT_SECONDS", 20),
            include_raw_sightengine=os.environ.get("AGENTIC_INCLUDE_RAW", "").lower() in ("1", "true", "yes"),
            max_concurrent_crews=_i("AGENTIC_MAX_CONCURRENT_CREWS", 1),
            exiftool_path=os.environ.get("EXIFTOOL_PATH") or None,
            tesseract_path=os.environ.get("TESSERACT_PATH") or None,
            fusion_weights=FusionWeights(
                local_model=_f("AGENTIC_W_LOCAL", 0.45),
                sightengine_genai=_f("AGENTIC_W_SIGHTENGINE_GENAI", 0.25),
                sightengine_deepfake=_f("AGENTIC_W_SIGHTENGINE_DEEPFAKE", 0.25),
                sightengine_ocr=_f("AGENTIC_W_SIGHTENGINE_OCR", 0.15),
                visual=_f("AGENTIC_W_VISUAL", 0.10),
                metadata=_f("AGENTIC_W_METADATA", 0.08),
                face_region=_f("AGENTIC_W_FACE", 0.25),
                ocr=_f("AGENTIC_W_OCR", 0.07),
                image_quality=_f("AGENTIC_W_IMAGE_QUALITY", 0.12),
            ),
            fusion_core_blend=_f("AGENTIC_FUSION_CORE_BLEND", 0.85),
        )


@dataclass
class FusionWeights:
    """Weights applied during deterministic evidence fusion. Defaults sum to
    a sane mix; missing signals are simply dropped from the weighted average."""

    local_model: float = 0.45
    sightengine_genai: float = 0.25
    sightengine_deepfake: float = 0.25
    sightengine_ocr: float = 0.15
    visual: float = 0.10
    metadata: float = 0.08
    face_region: float = 0.25
    ocr: float = 0.07
    image_quality: float = 0.12


def build_context(image_bytes: bytes, filename: str, settings: Optional[AgenticSettings] = None) -> InvestigationContext:
    """Decode the upload, validate it, write it to a temp file, and
    assemble the per-request investigation context.

    Raises `ValueError` for unsafe uploads (empty, oversize, wrong MIME).
    """
    from .tools.safety import assert_upload_allowed, safe_filename

    mime = assert_upload_allowed(image_bytes)
    sha256 = hashlib.sha256(image_bytes).hexdigest()

    try:
        pil = Image.open(io.BytesIO(image_bytes))
        pil.load()
    except Exception as exc:
        raise ValueError(f"Could not decode image: {exc}") from exc

    if pil.mode != "RGB":
        pil = pil.convert("RGB")
    width, height = pil.size
    rgb_array = np.array(pil)

    tmp_dir = Path(tempfile.mkdtemp(prefix="agentic_dfk_"))
    safe_name = safe_filename(filename or "image")
    image_path = tmp_dir / safe_name
    try:
        image_path.write_bytes(image_bytes)
    except Exception:
        logger.exception("Failed to write temp image to %s", image_path)

    return InvestigationContext(
        image_bytes=image_bytes,
        filename=filename or safe_name,
        sha256=sha256,
        mime=mime,
        width=width,
        height=height,
        pil_image=pil,
        rgb_array=rgb_array,
        tmp_dir=tmp_dir,
        image_path=image_path,
        settings=settings or AgenticSettings.from_env(),
    )
