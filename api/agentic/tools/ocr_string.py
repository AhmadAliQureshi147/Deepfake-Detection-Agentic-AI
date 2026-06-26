"""OCR + String Analysis Agent tool.

Uses Tesseract via pytesseract (or the `tesseract` binary as a fallback)
to extract visible text, then runs deterministic regex/string analysis to
flag prompt leftovers, AI watermarks, suspicious URLs, PII, and unicode
oddities.

The CLI binary `tesseract` is checked at runtime; if neither pytesseract
nor the binary is available the agent reports `skipped`.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import time
from typing import Any, Dict, List, Optional

from .safety import run_with_timeout

logger = logging.getLogger(__name__)

URL_RE = re.compile(r"https?://[^\s]+", re.IGNORECASE)
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
PHONE_RE = re.compile(r"(?:\+?\d[\d \-()]{6,}\d)")

AI_PROMPT_HINTS = (
    "stable diffusion",
    "midjourney",
    "dall-e",
    "dalle",
    "negative prompt",
    "prompt:",
    "--ar ",
    "--seed ",
    "--style ",
    "generated with",
    "made with ai",
    "ai generated",
    "deepai",
    "leonardo.ai",
    "firefly",
)


def analyze_text_signals(text: str) -> Dict[str, Any]:
    """Deterministic string/OCR analysis shared by both Tesseract OCR and
    cloud OCR merge paths."""
    text = (text or "").strip()
    lower = text.lower()
    findings: List[str] = []
    score: float = 0.0

    if not text:
        findings.append("No legible text detected in the image.")
    else:
        findings.append(f"Extracted {len(text)} characters of visible text.")

    urls = URL_RE.findall(text)
    emails = EMAIL_RE.findall(text)
    phones = PHONE_RE.findall(text)
    if urls:
        findings.append(f"URL(s) found in image: {', '.join(urls[:3])}{'...' if len(urls) > 3 else ''}.")
    if emails:
        findings.append(f"Email(s) found in image: {', '.join(emails[:3])}{'...' if len(emails) > 3 else ''}.")
    if phones:
        findings.append(f"Phone-like string(s) found: {len(phones)}.")

    ai_hits = [h for h in AI_PROMPT_HINTS if h in lower]
    if ai_hits:
        findings.append(f"AI prompt/watermark hints detected in text: {', '.join(ai_hits)}.")
        score = max(score, 0.85)

    non_ascii = sum(1 for c in text if ord(c) > 127)
    if text and non_ascii / max(len(text), 1) > 0.30:
        findings.append("Unusually high non-ASCII character ratio (possible OCR garble or generated glyphs).")
        score = max(score, 0.40)

    if text and re.search(r"(.)\1{6,}", text):
        findings.append("Long character repetitions (often a sign of degraded or generated text).")
        score = max(score, 0.30)

    summary = "No text-based AI signals." if score == 0.0 else "Suspicious text-based AI signals detected."
    return {
        "score": score if (text or score > 0) else None,
        "summary": summary,
        "findings": findings,
        "data": {
            "text": text[:4000],
            "char_count": len(text),
            "urls": urls[:20],
            "emails": emails[:20],
            "phones": phones[:20],
            "ai_hits": ai_hits,
        },
    }


def _ocr_via_pytesseract(image, override_path: Optional[str]) -> Optional[str]:
    try:
        import pytesseract  # type: ignore
    except Exception:
        return None
    try:
        if override_path and os.path.isfile(override_path):
            pytesseract.pytesseract.tesseract_cmd = override_path
        return pytesseract.image_to_string(image)
    except Exception as exc:
        msg = str(exc).lower()
        if "tesseract" in msg or exc.__class__.__name__.startswith("Tesseract"):
            logger.info(
                "Local OCR skipped: install `tesseract-ocr` (apt) or set TESSERACT_PATH to the binary."
            )
            return None
        logger.exception("pytesseract OCR failed.")
        return None


def _ocr_via_binary(image_path, timeout: int, override_path: Optional[str]) -> Optional[str]:
    binary = override_path if (override_path and os.path.isfile(override_path)) else shutil.which("tesseract")
    if not binary:
        return None
    code, stdout, _stderr = run_with_timeout([binary, str(image_path), "-", "-l", "eng"], timeout)
    if code != 0 and not stdout:
        return None
    return stdout


def run_ocr_string(ctx) -> Dict[str, Any]:
    started = time.time()
    override = ctx.settings.tesseract_path
    text = _ocr_via_pytesseract(ctx.pil_image, override)
    if text is None:
        text = _ocr_via_binary(ctx.image_path, ctx.settings.tool_timeout_seconds, override)

    if text is None:
        analyzed = analyze_text_signals("")
        analyzed["status"] = "completed"
        analyzed["summary"] = (
            "Local Tesseract OCR unavailable; no on-device text extracted "
            "(The Sightengine Agent may still read text in the image if configured)."
        )
        analyzed["findings"] = list(analyzed.get("findings") or []) + [
            "Install tesseract-ocr or set TESSERACT_PATH to enable local OCR.",
        ]
        analyzed["limitations"] = [
            "Local OCR engine not installed or failed.",
            "Absence of local OCR is not evidence of authenticity.",
        ]
        analyzed["data"] = {**(analyzed.get("data") or {}), "source": "none"}
        analyzed["duration_ms"] = int((time.time() - started) * 1000)
        analyzed["error"] = None
        return analyzed

    analyzed = analyze_text_signals(text)
    analyzed["status"] = "completed"
    analyzed["limitations"] = [
        "OCR quality varies with font, size, and contrast.",
        "Absence of text is not evidence of authenticity.",
    ]
    analyzed["data"]["source"] = "tesseract"
    analyzed["duration_ms"] = int((time.time() - started) * 1000)
    analyzed["error"] = None
    return analyzed
