"""Agentic image deepfake investigation package.

CrewAI-based multi-agent forensic analysis around the existing TensorFlow
detector. The package exposes a single high-level entrypoint:

    from api.agentic.runner import run_agentic_investigation

The function returns a structured `AgenticAnalyzeResponse` dict containing
per-agent evidence, a fused verdict, and explainability sections suitable
for the Next.js UI and PDF report.
"""

from .runner import AgenticConfigurationError, run_agentic_investigation
from .schemas import (
    AgentReport,
    AgenticAnalyzeResponse,
    EvidenceBundle,
    Verdict,
)

__all__ = [
    "run_agentic_investigation",
    "AgenticConfigurationError",
    "AgentReport",
    "AgenticAnalyzeResponse",
    "EvidenceBundle",
    "Verdict",
]
