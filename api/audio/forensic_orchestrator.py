"""Forensic orchestrator and evidence fusion for Phase 3.

The final decision is genuine, synthetic, or inconclusive. The numeric
confidence is the mean detector P(fake) and is not used as a decision cutoff.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from time import perf_counter

from .forensic_agents import AGENT_NAMES, AGENT_ORDER

FIXED_ORDER = list(AGENT_ORDER)


def adaptive_plan(quality_evidence, detection_evidence=None):
    """Choose agents from measured quality and detector agreement. No label or condition name."""
    order = ["metadata", "quality", "detection"]
    weak = bool(quality_evidence.get("weak_evidence"))
    split = (detection_evidence or {}).get("majority") == "split"
    if weak or split:
        # Harder evidence: deepen the examination.
        order.extend(["spectral", "temporal", "voice", "segments", "embedded"])
    else:
        order.extend(["spectral", "embedded"])
    seen = []
    for name in order:
        if name not in seen:
            seen.append(name)
    return seen


def fuse_decision(findings, called):
    """Combine called agents. No single numeric threshold decides the case."""
    quality = findings.get("quality", {}).get("evidence", {}) if "quality" in called else {}
    detection = findings.get("detection", {}).get("evidence", {}) if "detection" in called else {}
    segments = findings.get("segments", {}).get("evidence", {}) if "segments" in called else {}
    spectral = findings.get("spectral", {}).get("evidence", {}) if "spectral" in called else {}
    voice = findings.get("voice", {}).get("evidence", {}) if "voice" in called else {}
    temporal = findings.get("temporal", {}).get("evidence", {}) if "temporal" in called else {}
    embedded = findings.get("embedded", {}).get("evidence", {}) if "embedded" in called else {}

    confidence = detection.get("mean_p_fake")
    reasons = []

    if "detection" not in called or detection.get("majority") is None:
        reasons.append("Detector evidence was not available.")
        return "inconclusive", confidence, reasons

    if "quality" in called and quality.get("weak_evidence"):
        reasons.append("The quality agent judged the recording too weak for a firm conclusion.")
        reasons.extend(quality.get("weak_reasons") or [])
        return "inconclusive", confidence, reasons

    majority = detection.get("majority")
    if majority == "split":
        reasons.append("The seven detectors did not reach a majority of five.")
        return "inconclusive", confidence, reasons

    contradictions = 0
    if spectral.get("anomaly"):
        contradictions += 1
    if voice.get("anomaly"):
        contradictions += 1
    if temporal.get("flat_prosody"):
        contradictions += 1
    if segments.get("disagree"):
        reasons.append("Segment levels change sharply inside the recording.")
        return "inconclusive", confidence, reasons

    # Acoustic anomalies alone do not prove synthesis. They can block a firm
    # genuine decision when several forensic agents disagree with that vote.
    if majority == "genuine" and contradictions >= 2:
        reasons.append("Forensic agents found anomalies that conflict with a genuine detector majority.")
        return "inconclusive", confidence, reasons

    if embedded.get("mark_found") and majority == "genuine":
        reasons.append("An embedded mark was found while detectors voted genuine.")
        return "inconclusive", confidence, reasons

    if majority == "synthetic":
        reasons.append("At least five detectors voted synthetic and the recording was usable.")
        return "synthetic", confidence, reasons
    reasons.append("At least five detectors voted genuine and the recording was usable.")
    return "genuine", confidence, reasons


def write_explanation(decision, confidence, findings, called, reasons):
    parts = [f"Decision: {decision}."]
    if confidence is not None:
        parts.append(
            f"Confidence that the clip is synthetic is {confidence:.3f}. "
            "This number was not used as a decision cutoff."
        )
    parts.append("Agents called: " + ", ".join(AGENT_NAMES[name] for name in called) + ".")
    for name in called:
        summary = findings.get(name, {}).get("summary")
        if summary:
            parts.append(f"{AGENT_NAMES[name]}: {summary}")
    if reasons:
        parts.append(" ".join(reasons))
    parts.append("This explanation describes the measured evidence. It does not establish legal authenticity.")
    return " ".join(parts)


def llm_decide(findings, called, timeout=40):
    """Ask the configured language model for a decision. Returns None on failure."""
    key = (os.getenv("OPENAI_API_KEY") or "").strip()
    if not key:
        return None
    base = (os.getenv("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
    model = (os.getenv("OPENAI_MODEL") or "grok-3").strip()
    evidence = []
    for name in called:
        item = findings.get(name) or {}
        evidence.append(
            {
                "agent": AGENT_NAMES.get(name, name),
                "summary": item.get("summary"),
                "findings": item.get("findings") or [],
            }
        )
    prompt = (
        "You are the forensic orchestrator. Use only the supplied agent findings. "
        "Do not invent measurements. Decide genuine, synthetic, or inconclusive. "
        "Return JSON only with keys decision, confidence, explanation. "
        "confidence is your estimate that the clip is synthetic, from 0 to 1. "
        "If the recording is too weak, choose inconclusive.\n"
        + json.dumps(evidence)
    )
    body = json.dumps(
        {
            "model": model,
            "temperature": 0,
            "messages": [{"role": "user", "content": prompt}],
        }
    ).encode("utf-8")
    request = urllib.request.Request(
        base + "/chat/completions",
        data=body,
        headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"},
        method="POST",
    )
    started = perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, KeyError):
        return None
    text = payload["choices"][0]["message"]["content"]
    usage = payload.get("usage") or {}
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start < 0 or end <= start:
            return None
        parsed = json.loads(text[start : end + 1])
    decision = str(parsed.get("decision", "")).strip().lower()
    if decision not in {"genuine", "synthetic", "inconclusive"}:
        return None
    confidence = parsed.get("confidence")
    try:
        confidence = float(confidence)
    except (TypeError, ValueError):
        confidence = None
    if confidence is not None:
        confidence = min(1.0, max(0.0, confidence))
    return {
        "decision": decision,
        "confidence": confidence,
        "explanation": str(parsed.get("explanation") or "").strip(),
        "llm_calls": 1,
        "input_tokens": usage.get("prompt_tokens"),
        "output_tokens": usage.get("completion_tokens"),
        "llm_seconds": round(perf_counter() - started, 3),
        "model": model,
    }


def examine(findings, mode="adaptive", drop_agent=None, detection_only=False):
    started = perf_counter()
    if detection_only:
        called = ["detection"]
    elif mode == "fixed":
        called = [name for name in FIXED_ORDER if name != drop_agent]
    else:
        quality = findings.get("quality", {}).get("evidence", {})
        # Adaptive planning needs the quality finding even if quality is later dropped
        # from the decision record. If quality itself is ablated, plan from duration only.
        if drop_agent == "quality":
            quality = {"weak_evidence": False, "duration_seconds": findings.get("metadata", {}).get("evidence", {}).get("duration_seconds")}
        detection = findings.get("detection", {}).get("evidence", {}) if drop_agent != "detection" else {}
        called = [name for name in adaptive_plan(quality, detection) if name != drop_agent]
        if "detection" not in called and drop_agent != "detection":
            called.insert(0, "detection")
    decision, confidence, reasons = fuse_decision(findings, called)
    explanation = write_explanation(decision, confidence, findings, called, reasons)
    referred = decision == "inconclusive"
    return {
        "decision": decision,
        "confidence": confidence,
        "agents_called": called,
        "n_agents": len(called),
        "explanation": explanation,
        "reasons": reasons,
        "referred_for_human_review": referred,
        "orchestration_ms": round((perf_counter() - started) * 1000.0, 3),
    }
