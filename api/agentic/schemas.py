"""Pydantic models for the agentic investigation pipeline.

Every agent in the crew returns an `AgentReport`. The orchestrator
aggregates them into an `AgenticAnalyzeResponse` that the FastAPI route
returns to the Next.js frontend.

Backwards compatibility: the response intentionally re-exports the same
fields as the legacy `/api/analyze` endpoint (label, prob_fake, prob_real,
heatmap_png_base64, overlay_png_base64) so existing UI code keeps working
during the rollout. New fields are added beside them.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class AgentStatus(str, Enum):
    completed = "completed"
    skipped = "skipped"
    error = "error"


class Verdict(str, Enum):
    likely_ai_generated = "likely_ai_generated"
    likely_face_manipulated = "likely_face_manipulated"
    likely_authentic = "likely_authentic"
    needs_human_review = "needs_human_review"


class RiskLevel(str, Enum):
    low = "low"
    medium = "medium"
    high = "high"
    unknown = "unknown"


class AgentReport(BaseModel):
    """Structured output of one agent. All fields are deterministic and
    auditable; `findings` and `limitations` are short bullet strings."""

    id: str
    name: str
    status: AgentStatus
    score: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Normalized 0-1 risk score the agent produced, if applicable.",
    )
    summary: str = ""
    findings: List[str] = Field(default_factory=list)
    limitations: List[str] = Field(default_factory=list)
    duration_ms: Optional[int] = None
    error: Optional[str] = None
    evidence: Dict[str, Any] = Field(default_factory=dict)


class EvidenceBundle(BaseModel):
    """All raw evidence dicts from the tool layer, keyed by tool id."""

    local_model: Dict[str, Any] = Field(default_factory=dict)
    sightengine: Dict[str, Any] = Field(default_factory=dict)
    metadata: Dict[str, Any] = Field(default_factory=dict)
    ocr: Dict[str, Any] = Field(default_factory=dict)
    visual_forensics: Dict[str, Any] = Field(default_factory=dict)
    face_region: Dict[str, Any] = Field(default_factory=dict)
    image_quality: Dict[str, Any] = Field(default_factory=dict)


class ExplainSection(BaseModel):
    title: str
    body: str


class FusionResult(BaseModel):
    verdict: Verdict
    risk_level: RiskLevel
    confidence: float = Field(ge=0.0, le=1.0)
    synthetic_score: float = Field(ge=0.0, le=1.0)
    face_swap_score: float = Field(ge=0.0, le=1.0)
    contradictions: List[str] = Field(default_factory=list)
    needs_human_review: bool = False
    summary: str = ""
    fusion_breakdown: Dict[str, Any] = Field(
        default_factory=dict,
        description="Deterministic fusion internals (weights, core vs auxiliary blend) for auditability.",
    )


class AgenticAnalyzeResponse(BaseModel):
    """Full response payload of /api/analyze/agentic.

    Backwards-compatible top-level fields mirror the legacy endpoint so the
    current Analyzer.tsx keeps rendering with no changes."""

    label: str
    label_index: int
    confidence_percent: float
    prob_fake: float
    prob_real: float
    preprocessing: str = "training_match"
    localization_method: Optional[str] = None
    heatmap_png_base64: Optional[str] = None
    overlay_png_base64: Optional[str] = None

    mode: str = "agentic"
    crew_engine: str = "deterministic"
    verdict: Verdict
    risk_level: RiskLevel
    needs_human_review: bool = False
    summary: str = ""
    contradictions: List[str] = Field(default_factory=list)
    agents: List[AgentReport] = Field(default_factory=list)
    evidence: EvidenceBundle = Field(default_factory=EvidenceBundle)
    explain_sections: List[ExplainSection] = Field(default_factory=list)
    investigation_log: List[str] = Field(
        default_factory=list,
        description="Chronological high-level audit log for UI/PDF reporting.",
    )
    image_sha256: Optional[str] = None
    investigation_ms: Optional[int] = None
    fusion_breakdown: Dict[str, Any] = Field(
        default_factory=dict,
        description="Same as FusionResult.fusion_breakdown; exposed at top level for API consumers.",
    )
    confidence_limited_by_quality: bool = Field(
        default=False,
        description="True when resolution/compression heuristics mark the upload unreliable for high-confidence verdicts.",
    )
