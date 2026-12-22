"""Top-level entrypoint for the agentic investigation.

`run_agentic_investigation(image_bytes, filename)` executes the full
9-agent CrewAI pipeline and returns a JSON-ready dict matching the
`AgenticAnalyzeResponse` Pydantic model.

Per the implementation plan, this is now the only entry point: the
FastAPI route `POST /api/analyze` calls into here. `llm_brain=none` runs
the forensic tools only. `llm_brain=grok` uses the configured model and
returns 503 when that key is missing.

A deterministic re-run of the evidence tools is always performed after
the crew kickoff. This guarantees:

- The response payload is built from typed dicts, not parsed LLM strings.
- Per-agent timing/status is captured for observability.
- Fusion math is fully deterministic and reproducible.

The LLM-driven crew adds the investigator narrative and the
report-writer's explanation sections on top of this.
"""

from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Callable, Dict, List, Optional, Tuple

from .agents import AGENT_DISPLAY_NAMES
from .context import AgenticSettings, InvestigationContext, build_context
from .schemas import (
    AgentReport,
    AgenticAnalyzeResponse,
    AgentStatus,
    EvidenceBundle,
    ExplainSection,
    Verdict,
)
from .tools import (
    fuse_evidence,
    get_crew_semaphore,
    reconfigure_crew_semaphore,
    run_face_region,
    run_local_model,
    run_metadata,
    run_ocr_string,
    run_sightengine,
    run_image_quality,
    run_visual_forensics,
)
from .tools.ocr_string import analyze_text_signals

logger = logging.getLogger(__name__)


class AgenticConfigurationError(RuntimeError):
    """Raised when grok was selected but the API key is missing.
    The FastAPI layer maps this to HTTP 503. None does not raise."""


EVIDENCE_AGENT_DEFINITIONS: List[Tuple[str, str, Callable[[InvestigationContext], Dict[str, Any]]]] = [
    ("local_model", AGENT_DISPLAY_NAMES["local_model"], run_local_model),
    ("sightengine", AGENT_DISPLAY_NAMES["sightengine"], run_sightengine),
    ("metadata", AGENT_DISPLAY_NAMES["metadata"], run_metadata),
    ("ocr", AGENT_DISPLAY_NAMES["ocr"], run_ocr_string),
    ("visual_forensics", AGENT_DISPLAY_NAMES["visual_forensics"], run_visual_forensics),
    ("image_quality", AGENT_DISPLAY_NAMES["image_quality"], run_image_quality),
    ("face_region", AGENT_DISPLAY_NAMES["face_region"], run_face_region),
]


def _safe_call(fn, ctx: InvestigationContext, agent_id: str) -> Dict[str, Any]:
    started = time.time()
    try:
        result = fn(ctx)
        if not isinstance(result, dict):
            raise TypeError(f"Tool {agent_id} returned non-dict result.")
    except Exception as exc:
        logger.exception("Agent %s raised", agent_id)
        return {
            "status": "error",
            "score": None,
            "summary": "Tool raised an unexpected exception.",
            "findings": [],
            "limitations": ["Internal error inside this agent."],
            "data": {},
            "error": str(exc),
            "duration_ms": int((time.time() - started) * 1000),
        }
    if "duration_ms" not in result:
        result["duration_ms"] = int((time.time() - started) * 1000)
    logger.info(
        "agent_run agent=%s status=%s score=%s duration_ms=%s",
        agent_id,
        result.get("status"),
        result.get("score"),
        result.get("duration_ms"),
    )
    return result


def _execute_evidence_tools(ctx: InvestigationContext) -> Dict[str, Dict[str, Any]]:
    results: Dict[str, Dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=min(6, len(EVIDENCE_AGENT_DEFINITIONS))) as pool:
        futures = {
            pool.submit(_safe_call, fn, ctx, agent_id): agent_id
            for (agent_id, _name, fn) in EVIDENCE_AGENT_DEFINITIONS
        }
        for fut in as_completed(futures):
            agent_id = futures[fut]
            try:
                results[agent_id] = fut.result(timeout=ctx.settings.tool_timeout_seconds + 5)
            except Exception as exc:
                logger.exception("Tool %s exceeded timeout", agent_id)
                results[agent_id] = {
                    "status": "error",
                    "score": None,
                    "summary": "Tool exceeded its time budget.",
                    "findings": [],
                    "limitations": ["Tool wall-clock timeout."],
                    "data": {},
                    "error": str(exc),
                }
    return results


def _merge_sightengine_ocr_into_ocr_report(reports: Dict[str, Dict[str, Any]]) -> None:
    """After parallel tool runs, fold Sightengine OCR text into the OCR agent
    when local Tesseract produced nothing. This avoids race conditions on
    ctx.extras during concurrent execution."""
    se = reports.get("sightengine") or {}
    ocr_rep = reports.get("ocr")
    if ocr_rep is None:
        ocr_rep = {}
    if (se.get("status") or "").lower() != "completed":
        return

    se_data = se.get("data") or {}
    se_text = str(se_data.get("ocr_text") or "").strip()
    if not se_text:
        return

    ocr_data = ocr_rep.get("data") or {}
    local_text = str(ocr_data.get("text") or "").strip()
    need_merge = (
        (ocr_rep.get("status") or "").lower() == "skipped"
        or ((ocr_rep.get("status") or "").lower() == "completed" and not local_text)
    )
    if not need_merge:
        return

    analyzed = analyze_text_signals(se_text)
    findings = list(analyzed.get("findings") or [])
    findings.insert(
        0,
        "Words were read by the online service because on-device text reading was not available.",
    )
    limitations = list(analyzed.get("limitations") or [])
    limitations.extend(
        [
            "Online text reading depends on your API account and what the service returns.",
            "Treat this as a hint, not proof of what the image says.",
        ]
    )
    data = dict(analyzed.get("data") or {})
    data["source"] = "sightengine_ocr"
    data["sightengine_ocr_risk_score"] = se_data.get("ocr_risk_score")

    reports["ocr"] = {
        "status": "completed",
        "score": analyzed.get("score"),
        "summary": analyzed.get("summary") or "",
        "findings": findings,
        "limitations": limitations,
        "data": data,
        "error": None,
        "duration_ms": ocr_rep.get("duration_ms"),
    }


def _to_agent_report(agent_id: str, name: str, raw: Dict[str, Any]) -> AgentReport:
    status_value = (raw.get("status") or "error").lower()
    try:
        status = AgentStatus(status_value)
    except ValueError:
        status = AgentStatus.error
    score = raw.get("score")
    if score is not None:
        try:
            score = max(0.0, min(1.0, float(score)))
        except (TypeError, ValueError):
            score = None
    findings = list(raw.get("findings") or [])
    limitations = list(raw.get("limitations") or [])
    return AgentReport(
        id=agent_id,
        name=name,
        status=status,
        score=score,
        summary=str(raw.get("summary") or ""),
        findings=[str(x) for x in findings],
        limitations=[str(x) for x in limitations],
        duration_ms=raw.get("duration_ms"),
        error=raw.get("error"),
        evidence={
            k: v
            for k, v in (raw.get("data") or {}).items()
            if k not in ("heatmap_png_base64", "overlay_png_base64", "raw")
        },
    )


def _build_evidence_bundle(reports: Dict[str, Dict[str, Any]]) -> EvidenceBundle:
    bundle = EvidenceBundle()
    bundle.local_model = reports.get("local_model", {}).get("data", {}) or {}
    bundle.sightengine = reports.get("sightengine", {}).get("data", {}) or {}
    bundle.metadata = reports.get("metadata", {}).get("data", {}) or {}
    bundle.ocr = reports.get("ocr", {}).get("data", {}) or {}
    bundle.visual_forensics = reports.get("visual_forensics", {}).get("data", {}) or {}
    bundle.image_quality = reports.get("image_quality", {}).get("data", {}) or {}
    bundle.face_region = reports.get("face_region", {}).get("data", {}) or {}
    return bundle


def _investigation_log(reports: Dict[str, Dict[str, Any]], fusion=None, *, use_llm: bool = True) -> List[str]:
    rows: List[str] = []
    rows.append("Upload validated; SHA-256 computed; safe temporary working copy created.")
    for agent_id, name, _ in EVIDENCE_AGENT_DEFINITIONS:
        rep = reports.get(agent_id, {}) or {}
        status = rep.get("status") or "missing"
        duration = rep.get("duration_ms")
        summary = rep.get("summary") or ""
        dur = f" in {duration} ms" if isinstance(duration, int) else ""
        rows.append(f"{name}: {status}{dur}. {summary}".strip())
    if fusion is not None:
        rows.append(
            f"Evidence fusion complete: verdict={fusion.verdict.value}, risk={fusion.risk_level.value}, "
            f"synthetic_score={fusion.synthetic_score:.2f}, face_score={fusion.face_swap_score:.2f}."
        )
        if use_llm:
            rows.append(
                "Crew Manager Agent supervised specialist checks: local model, Sightengine, metadata, OCR, "
                "noise/sharpness, image quality, then Evidence Fusion."
            )
        else:
            rows.append("LLM brain: None. Specialist tools ran without a language model.")
    return rows


def _legacy_fields(local: Dict[str, Any], fusion) -> Dict[str, Any]:
    """Map fusion + local-model outputs onto the legacy /api/analyze response keys
    so the existing frontend continues to render a verdict and probability bars."""
    data = local.get("data") or {}
    has_probs = (
        local.get("status") == "completed"
        and data
        and data.get("model_loaded") is not False
        and ("confidence_percent" in data or "prob_fake" in data)
    )
    if has_probs:
        label = data.get("label") or "Fake"
        label_index = data.get("label_index", 0 if str(label).lower() == "fake" else 1)
        return {
            "label": label,
            "label_index": int(label_index),
            "confidence_percent": float(data.get("confidence_percent", 0.0)),
            "prob_fake": float(data.get("prob_fake", 0.0)),
            "prob_real": float(data.get("prob_real", 0.0)),
            "preprocessing": data.get("preprocessing", "training_match"),
            "localization_method": data.get("localization_method"),
            "heatmap_png_base64": data.get("heatmap_png_base64"),
            "overlay_png_base64": data.get("overlay_png_base64"),
        }
    is_fake = fusion.verdict in (Verdict.likely_ai_generated, Verdict.likely_face_manipulated)
    return {
        "label": "Fake" if is_fake else "Real",
        "label_index": 0 if is_fake else 1,
        "confidence_percent": round(fusion.confidence * 100.0, 4),
        "prob_fake": round(fusion.synthetic_score, 6),
        "prob_real": round(1.0 - fusion.synthetic_score, 6),
        "preprocessing": "training_match",
        "localization_method": None,
        "heatmap_png_base64": None,
        "overlay_png_base64": None,
    }


def _build_explain_sections(
    fusion,
    reports: Dict[str, Dict[str, Any]],
    llm_summary: Optional[str] = None,
) -> List[ExplainSection]:
    sections: List[ExplainSection] = []
    headline = (
        "Assessment: synthetic / AI-generated appearance likely"
        if fusion.verdict == Verdict.likely_ai_generated
        else "Assessment: face manipulation likely"
        if fusion.verdict == Verdict.likely_face_manipulated
        else "Assessment: authentic photograph likely"
        if fusion.verdict == Verdict.likely_authentic
        else "Assessment: inconclusive — human review recommended"
    )
    sections.append(
        ExplainSection(
            title="Overall assessment",
            body=(
                f"{headline}. "
                "The headline uses the on-device photo model first, then file tags, texture, faces, any words in the picture, "
                "and the online second opinion when available. "
                f"Fake-looking score {fusion.synthetic_score:.2f}; face-edit score {fusion.face_swap_score:.2f}; "
                f"risk: {fusion.risk_level.value}."
            ),
        )
    )
    contributing: List[str] = []
    for agent_id, name in (
        ("local_model", "Local Model Agent"),
        ("metadata", "File tags"),
        ("visual_forensics", "Noise and Sharpness Analysis Agent"),
        ("face_region", "Noise and Sharpness Analysis Agent"),
        ("ocr", "OCR Agent"),
        ("sightengine", "Sightengine Agent"),
    ):
        rep = reports.get(agent_id, {}) or {}
        if rep.get("status") == "completed":
            score = rep.get("score")
            score_text = f"{float(score):.2f}" if score is not None else "—"
            contributing.append(f"{name} ({score_text}): {rep.get('summary', '')}")
    if contributing:
        sections.append(
            ExplainSection(
                title="Evidence modules (priority order)",
                body=(
                    "Primary line: neural detector. "
                    "Then metadata, pixel statistics, faces, visible text, and optional cloud screening — "
                    + " · ".join(contributing)
                ),
            )
        )
    if fusion.contradictions:
        sections.append(
            ExplainSection(
                title="Contradictions",
                body=" ".join(fusion.contradictions)
                + " When sources disagree, treat the result as preliminary and consider expert review.",
            )
        )
    if llm_summary:
        sections.append(ExplainSection(title="Narrative summary", body=llm_summary))
    return sections


def _try_llm_summary(ctx: InvestigationContext, reports: Dict[str, Dict[str, Any]], fusion) -> Optional[str]:
    settings = ctx.settings
    try:
        from openai import OpenAI  # type: ignore
    except Exception:
        return None
    try:
        client = OpenAI(
            api_key=settings.openai_api_key,
            base_url=settings.openai_base_url or None,
        )
        evidence_text = []
        for agent_id, name, _ in EVIDENCE_AGENT_DEFINITIONS:
            rep = reports.get(agent_id, {}) or {}
            evidence_text.append(
                f"- {name} [{rep.get('status')}]: score={rep.get('score')}, "
                f"summary={rep.get('summary')}, findings={rep.get('findings')[:5] if rep.get('findings') else []}"
            )
        evidence_text.append(
            f"- Fusion: verdict={fusion.verdict.value}, risk={fusion.risk_level.value}, "
            f"synthetic={fusion.synthetic_score:.2f}, face_swap={fusion.face_swap_score:.2f}, "
            f"contradictions={fusion.contradictions}"
        )
        prompt = (
            "You are a senior image-forensics analyst with 20 years of deepfake and photo-authenticity casework. "
            "Write a short professional summary for a non-expert reader about this deepfake-screening run. "
            "Lead with the fused verdict and the on-device photo model outcome; mention online checks only as "
            "supporting context (do not name vendors unless necessary). Use plain English for non-experts. "
            "Use only the structured evidence below; do not invent numbers. "
            "If sources disagree, say so plainly. Avoid hype and legal certainty. "
            "Return one plain paragraph only: no markdown, no headings, no bullet points.\n\n"
            + "\n".join(evidence_text)
        )
        resp = client.chat.completions.create(
            model=settings.openai_model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
            max_tokens=400,
            timeout=settings.tool_timeout_seconds,
        )
        usage = getattr(resp, "usage", None)
        if usage is not None:
            logger.info(
                "llm_usage prompt=%s completion=%s total=%s",
                getattr(usage, "prompt_tokens", None),
                getattr(usage, "completion_tokens", None),
                getattr(usage, "total_tokens", None),
            )
        return (resp.choices[0].message.content or "").strip() or None
    except Exception:
        logger.exception("LLM summary failed; skipping narrative.")
        return None


def _crew_kickoff_once(ctx: InvestigationContext, *, hierarchical: bool) -> Tuple[Optional[str], Optional[str]]:
    from .crew import build_crew
    from .llm import build_llm

    llm = build_llm(ctx.settings)
    if llm is None:
        return None, "llm_unavailable"
    crew = build_crew(ctx, llm, hierarchical=hierarchical)
    if crew is None:
        return None, "crew_build_failed"

    mode = "hierarchical" if hierarchical else "sequential"
    logger.info("crew_kickoff_start filename=%s mode=%s", ctx.filename, mode)
    kickoff_started = time.time()
    inputs = {"image_path": str(ctx.image_path), "filename": ctx.filename}
    try:
        # Isolated thread avoids "kickoff from within a running event loop" (uvicorn/async).
        with ThreadPoolExecutor(max_workers=1) as pool:
            crew_timeout = max(480, ctx.settings.timeout_seconds * 8)
            result = pool.submit(crew.kickoff, inputs=inputs).result(timeout=crew_timeout)
    except Exception as exc:
        logger.exception("CrewAI kickoff failed mode=%s", mode)
        return None, f"kickoff_failed_{mode}: {exc}"
    logger.info(
        "crew_kickoff_done filename=%s mode=%s duration_ms=%s",
        ctx.filename,
        mode,
        int((time.time() - kickoff_started) * 1000),
    )

    text = None
    try:
        text = getattr(result, "raw", None) or getattr(result, "result", None) or str(result)
    except Exception:
        text = None
    return (text.strip() if isinstance(text, str) else None), None


def _kickoff_crew(ctx: InvestigationContext) -> Tuple[Optional[str], Optional[str], str]:
    """Run the CrewAI crew. Tries hierarchical (supervised) first, then sequential.
    Returns (final_text, error_message, process_label)."""
    try:
        from .crew import build_crew  # noqa: F401
        from .llm import build_llm  # noqa: F401
    except Exception:
        logger.exception("Could not import CrewAI helpers.")
        return None, "crewai_import_failed", "unavailable"

    text, err = _crew_kickoff_once(ctx, hierarchical=True)
    if err:
        logger.warning("hierarchical crew failed (%s); retrying sequential", err)
        text, err = _crew_kickoff_once(ctx, hierarchical=False)
        if err:
            return None, err, "failed"
        return text, None, "sequential"
    return text, None, "hierarchical"


def _manager_confidence_percent(reports: Dict[str, Dict[str, Any]], fusion) -> int:
    """Calibrated 0-100 confidence for supervisor display (deterministic)."""
    local = reports.get("local_model", {}) or {}
    data = local.get("data") or {}
    prob_real = data.get("prob_real")
    if isinstance(prob_real, (int, float)) and not isinstance(prob_real, bool):
        return int(max(0, min(100, round(float(prob_real) * 100))))
    synthetic = float(getattr(fusion, "synthetic_score", 0.5) or 0.5)
    face = float(getattr(fusion, "face_swap_score", 0.5) or 0.5)
    if fusion.verdict.value == "likely_authentic":
        return int(max(0, min(100, round((1.0 - max(synthetic, face)) * 100))))
    return int(max(0, min(100, round(max(synthetic, face) * 100))))


def _try_llm_manager_verdict(
    ctx: InvestigationContext,
    reports: Dict[str, Dict[str, Any]],
    fusion,
    confidence_percent: int,
) -> Optional[str]:
    settings = ctx.settings
    try:
        from openai import OpenAI  # type: ignore
    except Exception:
        return None
    try:
        client = OpenAI(
            api_key=settings.openai_api_key,
            base_url=settings.openai_base_url or None,
        )
        lines = []
        for agent_id, name, _ in EVIDENCE_AGENT_DEFINITIONS:
            rep = reports.get(agent_id, {}) or {}
            lines.append(
                f"- {name} [{rep.get('status')}]: score={rep.get('score')}, summary={rep.get('summary')}"
            )
        lines.append(
            f"- Fused verdict={fusion.verdict.value}, risk={fusion.risk_level.value}, "
            f"synthetic={fusion.synthetic_score:.2f}, face_swap={fusion.face_swap_score:.2f}, "
            f"contradictions={fusion.contradictions}"
        )
        prompt = (
            "You are the Crew Manager Agent supervising an agentic AI image deepfake investigation. "
            "Write a short supervisor decision (3-5 sentences) for a non-expert reader. "
            "State whether you endorse the fused verdict, cite the strongest supporting agents, "
            f"and end with exactly one line: Confidence: {confidence_percent}% "
            "(you may adjust by at most ±5 points only if contradictions in the evidence justify it). "
            "Use only the evidence below; do not invent metrics.\n\n"
            + "\n".join(lines)
        )
        resp = client.chat.completions.create(
            model=settings.openai_model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
            max_tokens=350,
            timeout=settings.tool_timeout_seconds,
        )
        return (resp.choices[0].message.content or "").strip() or None
    except Exception:
        logger.exception("Crew manager verdict LLM failed.")
        return None


def _augment_with_llm_agents(
    agent_reports: List[AgentReport],
    fusion,
    crew_text: Optional[str],
    crew_error: Optional[str],
    llm_summary: Optional[str],
    manager_verdict: Optional[str],
    crew_process: str,
    confidence_percent: int,
) -> List[AgentReport]:
    """Append synthesized reports for manager, fusion, and report writer."""

    verdict_label = fusion.verdict.value.replace("_", " ")
    llm_off = crew_process == "none"
    supervisor_ok = manager_verdict is not None
    manager_status = AgentStatus.completed if (llm_off or supervisor_ok or not crew_error) else AgentStatus.error
    if llm_off:
        manager_summary = (
            f"LLM brain is off (None). Fused verdict stands: {verdict_label} "
            f"with {confidence_percent}% confidence."
        )
    else:
        manager_summary = manager_verdict or (
            f"Supervisor endorses fused verdict ({verdict_label}) with {confidence_percent}% confidence."
            if not crew_error
            else f"Supervisor summary unavailable; fused verdict: {verdict_label}."
        )
    manager_findings: List[str] = []
    if llm_off:
        manager_findings.append("LLM brain: None. No text was sent to a language model.")
    elif not crew_error:
        manager_findings.append(
            f"Process: CrewAI {crew_process} with Crew Manager Agent supervising 7 specialists + fusion + report."
        )
    elif supervisor_ok:
        manager_findings.append(
            "Process: deterministic forensic agents + OpenAI supervisor summary "
            "(full CrewAI orchestration did not complete)."
        )
    manager_findings.append(
        f"Final verdict: {verdict_label} | Risk: {fusion.risk_level.value} | Confidence: {confidence_percent}%"
    )
    if crew_text and crew_text not in manager_findings:
        manager_findings.append(f"Crew output excerpt: {crew_text[:500]}")

    manager_limitations: List[str] = []
    if crew_error:
        manager_limitations.append(
            f"CrewAI orchestration note: {str(crew_error)[:400]}"
        )

    manager_report = AgentReport(
        id="crew_manager",
        name=AGENT_DISPLAY_NAMES["crew_manager"],
        status=manager_status,
        score=confidence_percent / 100.0,
        summary=manager_summary,
        findings=manager_findings,
        limitations=manager_limitations,
        error=None if supervisor_ok else crew_error,
    )

    fusion_report = AgentReport(
        id="evidence_fusion",
        name=AGENT_DISPLAY_NAMES["evidence_fusion"],
        status=AgentStatus.completed,
        score=max(fusion.synthetic_score, fusion.face_swap_score),
        summary=fusion.summary,
        findings=[
            f"Verdict: {fusion.verdict.value}",
            f"Risk level: {fusion.risk_level.value}",
            f"Synthetic score: {fusion.synthetic_score:.2f}",
            f"Face-swap score: {fusion.face_swap_score:.2f}",
        ],
        limitations=fusion.contradictions or [],
        evidence=fusion.fusion_breakdown or {},
    )

    report_findings: List[str] = []
    if llm_summary:
        report_findings.append(llm_summary[:1500])
    if llm_off:
        report_findings.append(
            "Report sections were built from the forensic tools. The language model was not called."
        )
    elif not report_findings and not crew_error:
        report_findings.append(
            "Deterministic report sections were built from structured agent outputs "
            "(no separate LLM narrative was required)."
        )
    report_writer_report = AgentReport(
        id="report_writer",
        name=AGENT_DISPLAY_NAMES["report_writer"],
        status=AgentStatus.completed,
        score=None,
        summary=(
            "Report built without an LLM. None is selected."
            if llm_off
            else "Generated user-facing explanation from structured evidence."
            if (crew_text or llm_summary)
            else "Report sections built deterministically from agent outputs."
        ),
        findings=report_findings,
        limitations=[
            "No language model was called."
            if llm_off
            else "Narrative is generated from evidence dicts; phrasing may vary between runs.",
        ],
    )

    return agent_reports + [manager_report, fusion_report, report_writer_report]


def run_agentic_investigation(
    image_bytes: bytes,
    filename: str,
    llm_brain: str = "none",
) -> Dict[str, Any]:
    """Main entry point. `none` never calls a language model. `grok` raises
    `AgenticConfigurationError` when OPENAI_API_KEY is missing."""
    started = time.time()
    settings = AgenticSettings.from_env()
    use_llm = llm_brain == "grok"
    if use_llm and not settings.openai_api_key:
        raise AgenticConfigurationError(
            "Grok was selected but OPENAI_API_KEY is not set. "
            "Choose None, or add the key to .env."
        )

    reconfigure_crew_semaphore(settings.max_concurrent_crews)
    ctx = build_context(image_bytes, filename, settings=settings)

    try:
        with get_crew_semaphore():
            logger.info("investigation_start filename=%s llm_brain=%s", ctx.filename, llm_brain)
            if use_llm:
                crew_text, crew_error, crew_process = _kickoff_crew(ctx)
            else:
                crew_text, crew_error, crew_process = None, None, "none"
            reports = _execute_evidence_tools(ctx)
            logger.info(
                "evidence_tools_done filename=%s agents=%s",
                ctx.filename,
                list(reports.keys()),
            )
            _merge_sightengine_ocr_into_ocr_report(reports)
            fusion = fuse_evidence(reports, settings.fusion_weights, settings.fusion_core_blend)
            confidence_percent = _manager_confidence_percent(reports, fusion)
            if use_llm:
                manager_verdict = _try_llm_manager_verdict(
                    ctx, reports, fusion, confidence_percent
                )
                llm_summary = _try_llm_summary(ctx, reports, fusion)
            else:
                manager_verdict = None
                llm_summary = None

        evidence_agent_reports: List[AgentReport] = [
            _to_agent_report(agent_id, name, reports.get(agent_id, {}))
            for (agent_id, name, _fn) in EVIDENCE_AGENT_DEFINITIONS
        ]
        all_agent_reports = _augment_with_llm_agents(
            evidence_agent_reports,
            fusion,
            crew_text,
            crew_error,
            llm_summary,
            manager_verdict,
            crew_process,
            confidence_percent,
        )

        evidence_bundle = _build_evidence_bundle(reports)
        legacy = _legacy_fields(reports.get("local_model", {}), fusion)
        if not use_llm:
            crew_engine = "none"
        elif not crew_error:
            crew_engine = f"crewai_{crew_process}"
        elif manager_verdict:
            crew_engine = "deterministic_with_supervisor"
        else:
            crew_engine = "deterministic_fallback"
        explain_sections = _build_explain_sections(fusion, reports, llm_summary)

        fb = fusion.fusion_breakdown or {}
        qf = fb.get("quality_flags") if isinstance(fb.get("quality_flags"), dict) else {}

        response = AgenticAnalyzeResponse(
            mode="agentic",
            crew_engine=crew_engine,
            verdict=fusion.verdict,
            risk_level=fusion.risk_level,
            needs_human_review=fusion.needs_human_review,
            summary=fusion.summary,
            contradictions=fusion.contradictions,
            agents=all_agent_reports,
            evidence=evidence_bundle,
            explain_sections=explain_sections,
            investigation_log=_investigation_log(reports, fusion, use_llm=use_llm),
            image_sha256=ctx.sha256,
            investigation_ms=int((time.time() - started) * 1000),
            fusion_breakdown=fb,
            confidence_limited_by_quality=bool(qf.get("unreliable_for_verdict")),
            **legacy,
        )
        return response.model_dump(mode="json")
    finally:
        ctx.cleanup()

