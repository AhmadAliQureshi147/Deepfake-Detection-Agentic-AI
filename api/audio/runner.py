"""Run audio investigations without coupling evidence availability to LLM access."""

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import logging
import os
from threading import BoundedSemaphore
from time import perf_counter

from . import acoustics, detectors
from .cursor_rank import rank as cursor_rank
from .fusion import FAKE, fuse, waveform, UNKNOWN
from .intake import decode

_slot = BoundedSemaphore(1)
logger = logging.getLogger(__name__)
NAMES = {
    "manager": "AI Forensics Orchestrator",
    "local": "Local Audio Deepfake Detection",
    "cloud": "Cloud Audio Verification",
    "metadata": "Audio Integrity and Metadata",
    "quality": "Acoustic Quality and Enhancement",
    "spectral": "Spectral Forensics",
    "temporal": "Temporal Analysis",
    "prosody": "Prosodic Analysis",
    "segments": "Segment Localisation",
    "splicing": "Audio Splicing Detection",
    "fusion": "Evidence Fusion",
    "reasoning": "LLM Forensic Reasoning",
    "writer": "Forensic Report Writer",
}


def _card(key, summary, findings=None, status="completed", limitations=None, evidence=None, **extra):
    return dict(id=key, name=NAMES[key] + " Agent", status=status, summary=summary,
                findings=findings or [], limitations=limitations or [], evidence=evidence or {},
                score=None, **extra)


def _execute(key, fn, *args):
    start = perf_counter()
    try:
        report = _card(key, **fn(*args))
    except Exception:
        logger.exception("Audio check failed: %s", key)
        report = _card(key, "Check unavailable.", status="error", limitations=["No evidence produced."])
    report["duration_ms"] = round((perf_counter() - start)*1000)
    return report


def _prioritize(role, instruction, context, choices, *, use_llm=True):
    """CrewAI may order jobs and curate evidence, never generate new facts or change scores."""
    if not use_llm:
        return None
    if os.getenv("CURSOR_API_KEY"):
        order = cursor_rank(instruction, context, choices)
        if order:
            return order
        return None
    if not os.getenv("OPENAI_API_KEY"):
        return None
    try:
        from crewai import Agent, Crew, LLM, Task
        model_name = (os.getenv("OPENAI_MODEL") or "gpt-4o-mini").strip()
        if "/" not in model_name:
            model_name = "openai/" + model_name
        llm_kwargs = {
            "model": model_name,
            "api_key": os.getenv("OPENAI_API_KEY"),
            "temperature": 0,
            "timeout": 25,
        }
        if os.getenv("OPENAI_BASE_URL"):
            llm_kwargs["base_url"] = os.getenv("OPENAI_BASE_URL")
        llm = LLM(**llm_kwargs)
        agent = Agent(role=NAMES[role], goal=instruction, llm=llm, max_iter=2,
                      backstory="Audio forensics coordinator. Only use the supplied evidence.")
        task = Task(agent=agent, description=instruction + "\n" + json.dumps(context)
                    + "\nChoices: " + json.dumps(choices),
                    expected_output="JSON array of the choice IDs in order of priority. No other text.")
        result = Crew(agents=[agent], tasks=[task], verbose=False).kickoff()
        order = json.loads(result.raw)
        if isinstance(order, list) and sorted(order) == sorted(choices):
            return order
    except Exception:
        logger.warning("CrewAI %s unavailable; using deterministic fallback.", role)
    return None


def investigate_audio(raw, filename, llm_brain="none"):
    with _slot:
        return _investigate(raw, filename, llm_brain == "grok")


def _investigate(raw, filename, use_llm=False):
    start = perf_counter()
    samples, meta = decode(raw)
    duration = meta["duration_ms"]
    cards = {"metadata": _card("metadata", "Decoded a single audio stream.",
             [f"{k}: {v}" for k, v in meta.items() if v],
             limitations=["Tags can be edited. Decoding cannot establish recording history."], evidence=meta)}
    cards["quality"] = _execute("quality", acoustics.quality, samples, {**meta, "compare_highpass": True})
    quality = cards["quality"]["evidence"]
    if quality:
        for field, title in (("snr_proxy_db", "Level contrast (SNR proxy, dB)"),
                             ("noise_floor_dbfs", "Quiet level (dBFS)"),
                             ("median_tail_relative_db", "Decay tail (dB)")):
            if quality.get(field) is not None:
                cards["quality"]["findings"].append(f"{title}: {quality[field]:.1f}")
    jobs = {
        "local": (detectors.local, samples, meta),
        "cloud": (detectors.cloud, raw, filename),
        **{fn.__name__: (fn, samples, meta) for fn in
           (acoustics.spectral, acoustics.temporal, acoustics.prosody, acoustics.splicing)},
    }
    if quality.get("active_seconds", 1) == 0:
        for key in ("local", "cloud", "prosody"):
            jobs.pop(key)
            cards[key] = _card(key, "No active signal.", status="skipped")
    plan = _prioritize("manager", "Schedule these checks based on signal quality. Prioritize detectors "
                       "on usable speech and acoustic checks on degraded recordings.", quality, list(jobs),
                       use_llm=use_llm)
    order = plan or list(jobs)
    with ThreadPoolExecutor(max_workers=3) as pool:
        pending = {pool.submit(_execute, key, *jobs[key]): key for key in order}
        for future in as_completed(pending):
            cards[pending[future]] = future.result()
    cards["manager"] = _card("manager", "Scheduled from the evidence." if plan else "Rule-based scheduling.",
                             [f"{NAMES[k]}: {cards[k]['status']}" for k in order])
    frames = {}
    for key in ("local", "cloud"):
        frames[key] = cards[key].pop("frames", [])
        cards[key]["evidence"]["frames"] = frames[key]
    local = cards["local"]["evidence"]
    if local.get("synthetic_score") is not None:
        cards["local"]["findings"].append(
            f"Uncalibrated scores: synthetic {local['synthetic_score']:.3f}, genuine {local['genuine_score']:.3f}."
        )
    for frame in frames["cloud"]:
        if frame["verdict"] == "synthetic":
            cards["cloud"]["findings"].append(
                f"{frame['start_ms']/1000:g}–{frame['end_ms']/1000:g} s: synthetic flag "
                f"({frame['confidence']:.1%} provider confidence)."
            )
    unreliable = quality.get("unreliable", True)
    result = fuse(frames["local"], frames["cloud"], duration, unreliable,
                  local_score=local.get("synthetic_score"),
                  cutoff=local.get("local_cutoff"))
    timeline_note = "Window boundaries approximate timing, not exact edit points."
    if local.get("scope") == "clip":
        if frames["cloud"]:
            result["segments"] = fuse([], frames["cloud"], duration, unreliable)["segments"]
            timeline_note = "Only cloud windows supply timestamps. Pellav3 contributes to the overall decision."
        else:
            timeline_note = "Whole recording only. No timestamped detector was available."
    segments = result["segments"]
    suspects = [s for s in segments if s["verdict"] == FAKE]
    cards["segments"] = _card("segments", f"{len(suspects)} of {len(segments)} intervals flagged.",
                              [f"{s['start_ms']/1000:.2f}–{s['end_ms']/1000:.2f} s" for s in suspects],
                              limitations=[timeline_note])
    charts = {"Waveform: green real speech / red fake speech / amber inconclusive": waveform(samples, segments)}
    for card in cards.values():
        charts.update(card.pop("charts", {}))

    verdict = result["verdict"]
    facts = {"local": cards["local"]["summary"], "cloud": cards["cloud"]["summary"],
             "quality": cards["quality"]["summary"], "edits": cards["splicing"]["summary"]}
    if result["contradictions"]:
        facts["review"] = " ".join(result["contradictions"])
    lean = result.get("weighted_score")
    lean_text = f" Duration-weighted index {lean:.2f} (0 real speech, 1 fake speech)." if lean is not None else ""
    if verdict == UNKNOWN:
        explanation = "Evidence does not support a single reliable classification. " + " ".join(result["contradictions"]) + lean_text
    else:
        explanation = f"The recording is {verdict}." + lean_text
        if result["contradictions"]:
            explanation += " " + " ".join(result["contradictions"])
        elif result["confidence"] == "Limited":
            explanation += " Only one detector supplied usable evidence; independent confirmation is missing."
    cards["fusion"] = _card("fusion", f"{verdict}. {explanation}", result["contradictions"],
                            limitations=["Segment scores are uncalibrated directional indices, not probabilities.",
                                         "Acoustic or edit cues alone cannot establish synthesis."])
    ranking = _prioritize("reasoning", "Prioritize facts explaining this verdict. Lead with conflicts "
                          "and uncertainty when applicable.", {"verdict": verdict}, facts, use_llm=use_llm)
    if ranking:
        reasoning_summary, reasoning_status = "Evidence priorities.", "completed"
    elif not use_llm:
        reasoning_summary, reasoning_status = "LLM brain is off (None).", "completed"
    else:
        reasoning_summary, reasoning_status = (
            "Detector results only. The language model did not return a ranking.",
            "completed",
        )
    cards["reasoning"] = _card("reasoning", reasoning_summary, status=reasoning_status,
                               findings=[facts[k] for k in ranking] if ranking else [])
    highlights = [facts[k] for k in (ranking or list(facts)) if k != "review"]
    summary = " ".join([explanation, *highlights[:2]])
    cards["writer"] = _card("writer", summary, ["Review the original recording alongside flagged intervals.",
                                               "This does not verify speaker identity or intent."])
    return dict(media_type="audio", filename=filename, duration_ms=duration, sha256=meta["sha256"],
                investigation_ms=round((perf_counter()-start)*1000), agents=[cards[k] for k in NAMES],
                charts=charts, summary=summary, **result)
