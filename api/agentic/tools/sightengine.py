"""Sightengine Agent tool - external AI/deepfake/OCR/quality checks.

Sends a single multipart POST with the upload to Sightengine's `check.json`
with `models=genai,deepfake,quality`. Skips gracefully when credentials
are missing so the rest of the crew can still run.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

SIGHTENGINE_URL = "https://api.sightengine.com/1.0/check.json"
# One request, multiple models: AI-image, face deepfake, image quality, OCR text extraction.
DEFAULT_MODELS = "genai,deepfake,quality,ocr"


def _plain_genai_finding(score: float) -> str:
    if score < 0.25:
        tone = "low — looks more like a normal photo than AI-made"
    elif score >= 0.5:
        tone = "high — online service sees signs of AI generation"
    else:
        tone = "medium — not decisive on its own"
    return (
        f"AI-made picture (online check): {score:.2f} ({tone}). "
        "Scale 0 to 1; higher means more likely AI-generated."
    )


def _plain_deepfake_finding(score: float) -> str:
    if score < 0.25:
        tone = "low — unlikely face swap or face deepfake"
    elif score >= 0.5:
        tone = "high — possible face manipulation"
    else:
        tone = "medium — watch with other clues"
    return (
        f"Face swap / face deepfake (online check): {score:.2f} ({tone}). "
        "Scale 0 to 1; higher means more concern about the face."
    )


def _plain_quality_finding(score: float) -> str:
    if score >= 0.7:
        tone = "good — file is clear enough for reliable screening"
    elif score < 0.4:
        tone = "poor — blur or heavy compression may weaken other scores"
    else:
        tone = "fair"
    return (
        f"Picture clarity (online check): {score:.2f} ({tone}). "
        "Higher means a sharper, cleaner file (not ‘more fake’)."
    )


def _plain_ocr_risk_finding(score: float) -> str:
    if score < 0.25:
        tone = "low — no worrying text pattern flagged"
    elif score >= 0.5:
        tone = "high — suspicious or risky wording detected"
    else:
        tone = "medium"
    return (
        f"Risky text in image (online check): {score:.2f} ({tone}). "
        "Higher means more concern about words shown in the picture."
    )


def _not_configured(reason: str) -> Dict[str, Any]:
    """Return completed (not skipped) so the evidence row always appears in the UI."""
    return {
        "status": "completed",
        "score": None,
        "summary": "Sightengine Agent not configured for this deployment.",
        "findings": [reason],
        "limitations": [
            "Add SIGHTENGINE_API_USER and SIGHTENGINE_API_SECRET in .env to enable the online checks.",
            "The report still uses on-device checks only.",
        ],
        "data": {"configured": False},
        "error": None,
    }


def run_sightengine(ctx) -> Dict[str, Any]:
    settings = ctx.settings
    if not settings.sightengine_user or not settings.sightengine_secret:
        return _not_configured(
            "Sightengine API credentials are not set; genai/deepfake/quality/cloud-OCR checks were not called."
        )

    try:
        import requests
    except Exception as exc:
        logger.exception("requests library missing for Sightengine.")
        return {
            "status": "error",
            "score": None,
            "summary": "requests library missing; cannot reach the external screening API.",
            "findings": [],
            "limitations": ["Install 'requests' to enable external screening."],
            "data": {},
            "error": str(exc),
        }

    started = time.time()
    try:
        with open(ctx.image_path, "rb") as fh:
            files = {"media": (ctx.filename, fh.read())}
        data = {
            "models": DEFAULT_MODELS,
            "api_user": settings.sightengine_user,
            "api_secret": settings.sightengine_secret,
        }
        resp = requests.post(SIGHTENGINE_URL, files=files, data=data, timeout=settings.tool_timeout_seconds)
        resp.raise_for_status()
        payload = resp.json()
    except Exception as exc:
        logger.exception("Sightengine call failed.")
        return {
            "status": "error",
            "score": None,
            "summary": f"External screening request failed: {exc}",
            "findings": [],
            "limitations": ["External API unavailable; treat absence of signal cautiously."],
            "data": {},
            "error": str(exc),
        }

    if not isinstance(payload, dict):
        return {
            "status": "error",
            "score": None,
            "summary": "External screening returned a non-JSON-object response.",
            "findings": [],
            "limitations": ["Unexpected payload shape from Sightengine."],
            "data": {},
            "error": "bad_payload",
        }

    status = (payload.get("status") or "").lower()
    if status and status != "success":
        err = payload.get("error", {}) or {}
        msg = err.get("message") or "External screening reported failure."
        return {
            "status": "error",
            "score": None,
            "summary": f"External screening error: {msg}",
            "findings": [],
            "limitations": ["External API rejected the request."],
            "data": {"raw": payload} if settings.include_raw_sightengine else {},
            "error": msg,
        }

    genai_score = _safe_float(payload.get("type", {}).get("ai_generated"))
    if genai_score is None:
        genai_score = _safe_float((payload.get("genai") or {}).get("score"))
    deepfake_score = _safe_float((payload.get("type", {}) or {}).get("deepfake"))
    if deepfake_score is None:
        deepfake_score = _safe_float((payload.get("deepfake") or {}).get("score"))
    quality_score = _safe_float((payload.get("quality") or {}).get("score"))
    ocr_text, ocr_risk = _extract_ocr_fields(payload)

    findings = []
    if genai_score is not None:
        findings.append(_plain_genai_finding(genai_score))
    if deepfake_score is not None:
        findings.append(_plain_deepfake_finding(deepfake_score))
    if quality_score is not None:
        findings.append(_plain_quality_finding(quality_score))
    if ocr_text:
        preview = ocr_text.strip().replace("\n", " ")[:180]
        findings.append(
            f"Words found in the picture (online reader): “{preview}{'...' if len(ocr_text) > 180 else ''}”"
        )
    if ocr_risk is not None:
        findings.append(_plain_ocr_risk_finding(ocr_risk))

    aggregated = max(v for v in (genai_score, deepfake_score) if v is not None) if (genai_score is not None or deepfake_score is not None) else None
    summary_parts = []
    if genai_score is not None and genai_score >= 0.5:
        summary_parts.append("flags AI-generated likely")
    if deepfake_score is not None and deepfake_score >= 0.5:
        summary_parts.append("flags deepfake likely")
    summary = ", ".join(summary_parts) or "no strong fake signal from the online service"

    duration_ms = int((time.time() - started) * 1000)

    data = {
        "genai_score": genai_score,
        "deepfake_score": deepfake_score,
        "quality_score": quality_score,
        "ocr_text": ocr_text,
        "ocr_risk_score": ocr_risk,
        "models": DEFAULT_MODELS,
    }
    if settings.include_raw_sightengine:
        data["raw"] = payload
    # Store for downstream agents (OCR string agent can merge if Tesseract is empty).
    try:
        ctx.extras["sightengine_ocr_text"] = ocr_text
        ctx.extras["sightengine_ocr_risk"] = ocr_risk
    except Exception:
        pass

    return {
        "status": "completed",
        "score": aggregated,
        "summary": f"Sightengine Agent: {summary}.",
        "findings": findings,
        "limitations": [
            "The face-manipulation check is face-focused; whole-image synthetic content is handled by the AI-image model.",
            "External commercial model: scores are opaque and may drift over time.",
        ],
        "data": data,
        "error": None,
        "duration_ms": duration_ms,
    }


def _safe_float(v: Any) -> Optional[float]:
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    if f < 0 or f > 1:
        return max(0.0, min(1.0, f))
    return f


def _extract_ocr_fields(payload: Dict[str, Any]) -> tuple[str, Optional[float]]:
    """Best-effort extraction of OCR text and a 0-1 'text risk' score from
    Sightengine's OCR / text-moderation objects. The exact JSON shape depends
    on the account and enabled models; we defensively walk common keys."""
    text = ""
    # Common places where OCR text may appear
    t_obj = payload.get("text")
    if isinstance(t_obj, dict):
        if isinstance(t_obj.get("raw"), str):
            text = t_obj["raw"]
        elif isinstance(t_obj.get("text"), str):
            text = t_obj["text"]
        elif isinstance(t_obj.get("content"), str):
            text = t_obj["content"]
    if not text and isinstance(payload.get("ocr"), dict) and isinstance(payload["ocr"].get("text"), str):
        text = payload["ocr"]["text"]

    risk: Optional[float] = None
    if isinstance(t_obj, dict):
        # Try to find a top-level profanity / personal / link risk if present
        for k in ("profanity", "personal", "link", "extremism", "medical", "drug", "weapon", "self-harm"):
            sub = t_obj.get(k)
            if isinstance(sub, dict) and "score" in sub:
                s = _safe_float(sub.get("score"))
                if s is not None:
                    risk = s if risk is None else max(risk, s)
        if risk is None and "score" in t_obj:
            risk = _safe_float(t_obj.get("score"))
    return text, risk
