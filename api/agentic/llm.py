"""LLM helper for the CrewAI flow.

Returns a CrewAI-compatible LLM instance when `OPENAI_API_KEY` is set,
otherwise `None`. The runner uses this to decide whether to enable the
full LLM-driven crew or fall back to deterministic execution.
"""

from __future__ import annotations

import logging
from typing import Optional

logger = logging.getLogger(__name__)


def build_llm(settings) -> Optional[object]:
    if not settings.openai_api_key:
        return None
    try:
        from crewai import LLM  # type: ignore

        return LLM(
            model=f"openai/{settings.openai_model}",
            api_key=settings.openai_api_key,
            temperature=0.2,
        )
    except Exception:
        logger.exception("Could not build CrewAI LLM; falling back to deterministic mode.")
        return None
