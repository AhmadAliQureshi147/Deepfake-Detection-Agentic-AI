"""LLM helper for the CrewAI flow.

`none` is a valid brain: forensic tools still run, and no text is sent to
a language model. `grok` uses the OpenAI-compatible client configured by
OPENAI_API_KEY, OPENAI_MODEL, and OPENAI_BASE_URL.
"""

from __future__ import annotations

import logging
import os
from typing import Optional

logger = logging.getLogger(__name__)

_OFF = {"", "none", "off", "disabled", "null"}


def resolve_llm_brain(value: Optional[str]) -> str:
    """Return `none` or `grok`. A blank value uses LLM_BRAIN, then none."""
    raw = (value or "").strip().lower()
    if not raw:
        raw = (os.environ.get("LLM_BRAIN") or "none").strip().lower()
    if raw in _OFF:
        return "none"
    return "grok"


def crewai_model_id(model: Optional[str]) -> str:
    """LiteLLM provider prefix. `grok-3` becomes `openai/grok-3` for a custom base URL."""
    name = (model or "gpt-4o-mini").strip()
    if "/" not in name:
        return f"openai/{name}"
    return name


def build_llm(settings) -> Optional[object]:
    if not settings.openai_api_key:
        return None
    model_name = (getattr(settings, "openai_model", None) or "").strip()
    if model_name.lower() in _OFF:
        return None
    try:
        from crewai import LLM  # type: ignore

        kwargs = {
            "model": crewai_model_id(model_name),
            "api_key": settings.openai_api_key,
            "temperature": 0.2,
        }
        if getattr(settings, "openai_base_url", None):
            kwargs["base_url"] = settings.openai_base_url
        return LLM(**kwargs)
    except Exception:
        logger.exception("Could not build CrewAI LLM; falling back to deterministic mode.")
        return None
