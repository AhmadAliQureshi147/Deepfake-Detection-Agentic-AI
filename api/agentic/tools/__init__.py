"""Tool layer for the agentic crew.

Each evidence module exposes a `run_<name>(ctx)` function that returns a
JSON-serializable evidence dict with at least:

    {
        "status": "completed" | "skipped" | "error",
        "score": float | None,        # 0..1, higher = more synthetic-evidence
        "summary": str,
        "findings": list[str],
        "limitations": list[str],
        "data": dict,                  # raw structured evidence
        "error": str | None,
    }

The same functions are wrapped as CrewAI BaseTool subclasses by
`api.agentic.crew` so the LLM-driven manager can call them.
"""

from .face_region import run_face_region
from .image_quality import run_image_quality
from .fusion import fuse_evidence
from .local_model import run_local_model
from .metadata import run_metadata
from .ocr_string import run_ocr_string
from .safety import (
    CrewSemaphore,
    assert_upload_allowed,
    detect_mime,
    get_crew_semaphore,
    reconfigure_crew_semaphore,
    run_with_timeout,
    safe_filename,
)
from .sightengine import run_sightengine
from .visual_forensics import run_visual_forensics

__all__ = [
    "run_local_model",
    "run_sightengine",
    "run_metadata",
    "run_ocr_string",
    "run_visual_forensics",
    "run_face_region",
    "run_image_quality",
    "fuse_evidence",
    "CrewSemaphore",
    "assert_upload_allowed",
    "detect_mime",
    "get_crew_semaphore",
    "reconfigure_crew_semaphore",
    "run_with_timeout",
    "safe_filename",
]
