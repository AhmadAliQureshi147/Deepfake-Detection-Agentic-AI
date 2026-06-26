"""Deterministic evidence-fusion logic.

Combines the structured outputs of every evidence agent into:
- a `synthetic_score` (whole-image AI generation likelihood)
- a `face_swap_score` (localized face manipulation likelihood)
- a categorical `Verdict`
- a `RiskLevel`
- a list of contradictions between agents
- whether human review is required

The math is deterministic so the same evidence always produces the same
verdict. The LLM, when available, only writes the rationale text - it
never overrides the score.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from ..context import FusionWeights
from ..schemas import FusionResult, RiskLevel, Verdict


def _score_of(report: Dict[str, Any]) -> Optional[float]:
    if not report:
        return None
    if report.get("status") != "completed":
        return None
    s = report.get("score")
    if s is None:
        return None
    try:
        return max(0.0, min(1.0, float(s)))
    except (TypeError, ValueError):
        return None


def _weighted_average(items: List[Tuple[float, float]]) -> Optional[float]:
    items = [(s, w) for (s, w) in items if w > 0]
    if not items:
        return None
    total_w = sum(w for _, w in items)
    if total_w <= 0:
        return None
    return sum(s * w for s, w in items) / total_w


def _safe_float(v: Any) -> Optional[float]:
    if v is None:
        return None
    try:
        return max(0.0, min(1.0, float(v)))
    except (TypeError, ValueError):
        return None


def fuse_evidence(
    reports: Dict[str, Dict[str, Any]],
    weights: FusionWeights,
    core_blend: float = 0.85,
) -> FusionResult:
    b = max(0.0, min(1.0, float(core_blend)))

    local = _score_of(reports.get("local_model", {}))
    sightengine = reports.get("sightengine", {}) or {}
    se_data = sightengine.get("data") or {}
    se_genai = _safe_float(se_data.get("genai_score"))
    se_deepfake = _safe_float(se_data.get("deepfake_score"))
    se_ocr_risk = _safe_float(se_data.get("ocr_risk_score"))
    metadata = _score_of(reports.get("metadata", {}))
    visual = _score_of(reports.get("visual_forensics", {}))
    face = _score_of(reports.get("face_region", {}))
    image_quality = _score_of(reports.get("image_quality", {}))
    ocr = _score_of(reports.get("ocr", {}))

    iq_data = (reports.get("image_quality", {}) or {}).get("data") or {}
    quality_flags = iq_data.get("quality_flags") if isinstance(iq_data, dict) else {}
    if not isinstance(quality_flags, dict):
        quality_flags = {}
    face_data = (reports.get("face_region", {}) or {}).get("data") or {}
    partial_faces = int(face_data.get("partial_faces_detected") or 0) if isinstance(face_data, dict) else 0

    # Core = strong / API-aligned signals; auxiliary = heuristics (EXIF, ELA, string patterns).
    core_components: List[Tuple[float, float]] = []
    if local is not None:
        core_components.append((local, weights.local_model))
    if se_genai is not None:
        core_components.append((se_genai, weights.sightengine_genai))
    if se_ocr_risk is not None:
        core_components.append((se_ocr_risk, weights.sightengine_ocr))

    aux_components: List[Tuple[float, float]] = []
    if visual is not None:
        aux_components.append((visual, weights.visual))
    if metadata is not None:
        aux_components.append((metadata, weights.metadata))
    if ocr is not None:
        aux_components.append((ocr, weights.ocr))
    if image_quality is not None:
        aux_components.append((image_quality, weights.image_quality))

    core_avg = _weighted_average(core_components)
    aux_avg = _weighted_average(aux_components)
    if core_avg is not None and aux_avg is not None:
        synthetic_score = b * core_avg + (1.0 - b) * aux_avg
    elif core_avg is not None:
        synthetic_score = core_avg
    elif aux_avg is not None:
        synthetic_score = aux_avg
    else:
        synthetic_score = 0.0

    face_components: List[Tuple[float, float]] = []
    if se_deepfake is not None:
        face_components.append((se_deepfake, weights.sightengine_deepfake))
    if face is not None:
        face_components.append((face, weights.face_region))

    face_swap_score = _weighted_average(face_components) or 0.0

    if partial_faces > 0 and (
        quality_flags.get("high_compression")
        or quality_flags.get("reencoding_suspected")
        or quality_flags.get("low_resolution")
    ):
        face_swap_score = min(1.0, face_swap_score + 0.10)

    contradictions: List[str] = []
    if local is not None and se_genai is not None and abs(local - se_genai) > 0.4:
        contradictions.append(
            f"On-device checker and online AI-made score disagree by {abs(local - se_genai):.2f} (device={local:.2f}, online={se_genai:.2f})."
        )
    if metadata is not None and local is not None and abs(metadata - local) > 0.5:
        contradictions.append(
            f"Metadata signal and local detector diverge (metadata={metadata:.2f}, local={local:.2f})."
        )
    if (
        face is not None
        and se_deepfake is not None
        and abs(face - se_deepfake) > 0.4
        and max(face, se_deepfake) >= 0.45
        and not (local is not None and local < 0.25 and face < 0.65)
    ):
        contradictions.append(
            f"On-device face check and online face-deepfake score disagree (device face={face:.2f}, online={se_deepfake:.2f})."
        )
    if se_ocr_risk is not None and ocr is not None and abs(se_ocr_risk - ocr) > 0.5:
        contradictions.append(
            f"Online text-risk and on-device text check disagree (online={se_ocr_risk:.2f}, device={ocr:.2f})."
        )
    if quality_flags.get("unreliable_for_verdict"):
        contradictions.append(
            "Low resolution and/or heavy compression: automated verdict confidence is reduced—use original file if possible."
        )
    if partial_faces > 0 and quality_flags.get("low_resolution"):
        contradictions.append(
            "Partial face in a low-resolution frame: face deepfake cues are harder to separate from compression blur."
        )

    available_core = len(core_components)
    available_aux = len(aux_components)
    available_synth = available_core + available_aux
    available_face = len(face_components)

    verdict: Verdict
    if face_swap_score >= 0.6 and face_swap_score >= synthetic_score:
        verdict = Verdict.likely_face_manipulated
    elif synthetic_score >= 0.7 and available_synth >= 2:
        verdict = Verdict.likely_ai_generated
    elif synthetic_score >= 0.7 and available_synth == 1:
        verdict = Verdict.needs_human_review
    elif synthetic_score <= 0.35 and face_swap_score <= 0.35 and available_synth >= 1:
        verdict = Verdict.likely_authentic
    else:
        verdict = Verdict.needs_human_review

    risk_level: RiskLevel
    headline = max(synthetic_score, face_swap_score)
    if available_synth == 0 and available_face == 0:
        risk_level = RiskLevel.unknown
    elif headline >= 0.7:
        risk_level = RiskLevel.high
    elif headline >= 0.4:
        risk_level = RiskLevel.medium
    else:
        risk_level = RiskLevel.low

    needs_human_review = (
        verdict == Verdict.needs_human_review
        or len(contradictions) > 0
        or risk_level == RiskLevel.unknown
        or quality_flags.get("unreliable_for_verdict")
        or (partial_faces > 0 and face_swap_score >= 0.55 and synthetic_score >= 0.35)
    )

    confidence_basis = headline if verdict != Verdict.likely_authentic else (1.0 - headline)
    confidence = max(0.0, min(1.0, confidence_basis))

    summary_parts = [
        f"Overall fake-looking score {synthetic_score:.2f} (from {available_core} main checks and {available_aux} supporting checks).",
        f"Face-edit score {face_swap_score:.2f} (from {available_face} face-related check(s)).",
    ]
    if contradictions:
        summary_parts.append("Conflicting evidence between agents - human review recommended.")

    breakdown: Dict[str, Any] = {
        "core_blend": b,
        "weights": {
            "local_model": weights.local_model,
            "sightengine_genai": weights.sightengine_genai,
            "sightengine_deepfake": weights.sightengine_deepfake,
            "sightengine_ocr": weights.sightengine_ocr,
            "visual": weights.visual,
            "metadata": weights.metadata,
            "face_region": weights.face_region,
            "ocr_string": weights.ocr,
            "image_quality": weights.image_quality,
        },
        "signals": {
            "local_model": local,
            "sightengine_genai": se_genai,
            "sightengine_deepfake": se_deepfake,
            "sightengine_ocr_risk": se_ocr_risk,
            "metadata": metadata,
            "visual_forensics": visual,
            "ocr_string": ocr,
            "face_region": face,
            "image_quality": image_quality,
        },
        "quality_flags": quality_flags,
        "partial_faces_detected": partial_faces,
        "core_weighted_avg": None if core_avg is None else round(core_avg, 6),
        "aux_weighted_avg": None if aux_avg is None else round(aux_avg, 6),
        "core_components": len(core_components),
        "aux_components": len(aux_components),
    }

    return FusionResult(
        verdict=verdict,
        risk_level=risk_level,
        confidence=confidence,
        synthetic_score=round(synthetic_score, 4),
        face_swap_score=round(face_swap_score, 4),
        contradictions=contradictions,
        needs_human_review=needs_human_review,
        summary=" ".join(summary_parts),
        fusion_breakdown=breakdown,
    )
