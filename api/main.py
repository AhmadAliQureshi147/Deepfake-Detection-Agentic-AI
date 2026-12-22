"""Unified image and recorded speech analysis API."""

from __future__ import annotations

import asyncio
import logging
import os
import sys
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None  # type: ignore[assignment, misc]

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse, Response

ROOT = Path(__file__).resolve().parent.parent
_API_DIR = Path(__file__).resolve().parent
if load_dotenv is not None:
    # Project root .env (recommended), then api/.env — latter overrides for local dev.
    load_dotenv(ROOT / ".env")
    load_dotenv(_API_DIR / ".env", override=True)
sys.path.insert(0, str(ROOT / "src"))

from api.agentic.tools.safety import MAX_UPLOAD_BYTES, detect_mime, ALLOWED_MIME
from api.audio.runner import investigate_audio
from api.agentic import (  # noqa: E402
    AgenticConfigurationError,
    run_agentic_investigation,
)
from api.agentic.llm import resolve_llm_brain

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    force=True,
)
logger = logging.getLogger(__name__)

MODEL_INFO = {
    "architecture": "EfficientNetB7 + custom spatial attention + dense head",
    "input_size": [128, 128, 3],
    "audio": {"max_seconds": 300, "max_bytes": MAX_UPLOAD_BYTES},
    "classes": ["Fake", "Real"],
    "localization_method": "Grad-CAM on EfficientNetB7 conv features; falls back to input-gradient saliency (128x128) if needed",
    "reported_notes": {
        "inference_cpu_seconds": "about 2-3 s per image on a typical laptop CPU",
        "inference_gpu_seconds": "often under 1 s with a mid-range GPU",
        "paper": "See model documentation for training data and evaluation metrics.",
    },
    "agentic_mode": {
        "endpoint": "/api/analyze",
        "description": "CrewAI-orchestrated multi-agent forensic investigation around the local detector.",
        "process": "hierarchical (CrewAI manager_agent + 8 specialists)",
        "agents": [
            "Crew Manager Agent",
            "Local Model Agent",
            "Sightengine Agent",
            "Metadata Agent",
            "OCR Agent",
            "Noise and Sharpness Analysis Agent",
            "Image Quality & Compression Agent",
            "Evidence Fusion Agent",
            "Report Writer Agent",
        ],
    },
}


app = FastAPI(title="GUARD Image and Audio Detection API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


UI_URL = os.environ.get("GUARD_UI_URL", "http://127.0.0.1:3000").rstrip("/")


@app.get("/", include_in_schema=False)
def open_app():
    """The page lives on the Next.js server. This port only runs analysis."""
    return RedirectResponse(UI_URL)


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    return Response(status_code=204)


@app.get("/health")
def health():
    from model.loader import load_model

    model = load_model()
    return {"status": "ok" if model is not None else "degraded", "model_loaded": model is not None}


@app.get("/api/meta")
def meta():
    return MODEL_INFO


@app.post("/api/analyze")
async def analyze(
    file: UploadFile = File(...),
    llm_brain: str = Form("none"),
):
    """Route by content. `llm_brain=none` scores the file without a language model."""
    raw = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Maximum upload size is 15 MiB.")
    if not raw:
        raise HTTPException(status_code=400, detail="Empty file.")
    name = file.filename or "upload"
    brain = resolve_llm_brain(llm_brain)
    logger.info("analyze_start filename=%s bytes=%s llm_brain=%s", name, len(raw), brain)
    try:
        # CrewAI kickoff uses async internally; must not run on FastAPI's event loop thread.
        investigate = run_agentic_investigation if detect_mime(raw) in ALLOWED_MIME else investigate_audio
        out = await asyncio.to_thread(investigate, raw, name, brain)
        logger.info(
            "analyze_done filename=%s verdict=%s ms=%s",
            name,
            out.get("verdict"),
            out.get("investigation_ms"),
        )
        return out
    except AgenticConfigurationError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception:
        logger.exception("Agentic investigation failed.")
        raise HTTPException(status_code=500, detail="Agentic investigation failed.")

