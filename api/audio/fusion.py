"""Screening policy, not a calibrated estimate of authenticity."""

import base64
import io

import numpy as np
from PIL import Image, ImageDraw

REAL = "Real speech"
FAKE = "Fake speech"
UNKNOWN = "Inconclusive speech type"
# The Agentic AI Deepfake Audio Model is the primary vote. Cloud is a second check.
# The cutoff is frozen on development audio.
LOCAL_CUTOFF = 0.534526258197


def _vote(frames, start, end):
    # Average within a detector first: overlapping windows are not independent votes.
    values = []
    for frame in frames:
        if frame["start_ms"] < end and frame["end_ms"] > start and frame["verdict"] != "no-content":
            direction = 1 if frame["verdict"] == "synthetic" else -1
            values.append(direction * frame["confidence"])
    return sum(values) / len(values) if values else None


def _keep_boundaries(boundaries, duration):
    # Detector windows rarely share edges. Cuts shorter than 250 ms are grid
    # artifacts, not separate passages of speech.
    times = sorted(boundaries)
    kept = [times[0]]
    for mark in times[1:-1]:
        if mark - kept[-1] >= 250:
            kept.append(mark)
    if duration - kept[-1] >= 250:
        kept.append(duration)
    else:
        kept[-1] = duration
    return kept


def _merge_same(segments):
    merged = []
    for segment in segments:
        if merged and merged[-1]["verdict"] == segment["verdict"]:
            previous = merged[-1]
            left = previous["end_ms"] - previous["start_ms"]
            right = segment["end_ms"] - segment["start_ms"]
            if previous["score"] is not None and segment["score"] is not None and left + right:
                previous["score"] = round((previous["score"] * left + segment["score"] * right) / (left + right), 3)
            elif segment["score"] is not None:
                previous["score"] = segment["score"]
            previous["end_ms"] = segment["end_ms"]
        else:
            merged.append(dict(segment))
    return merged


def _centered(score, cutoff):
    # Map each frozen route so its cutoff sits at 0.50 on the reported fusion score.
    if score >= cutoff:
        return 0.5 + 0.5 * (score - cutoff) / max(1e-6, 1.0 - cutoff)
    return 0.5 * score / max(1e-6, cutoff)


def _clip_vote(frames):
    values = []
    for frame in frames:
        if frame["verdict"] != "no-content":
            direction = 1 if frame["verdict"] == "synthetic" else -1
            values.append(direction * frame["confidence"])
    return sum(values) / len(values) if values else None


def fuse(local, cloud, duration, unreliable, local_score=None, cutoff=None):
    cutoff = LOCAL_CUTOFF if cutoff is None else cutoff
    primary = local if local else cloud
    boundaries = {0, duration}
    for frame in local + cloud:
        boundaries.update(min(duration, max(0, frame[key])) for key in ("start_ms", "end_ms"))
    segments, warnings = [], []
    conflict_ms = 0
    marks = _keep_boundaries(boundaries, duration)
    for start, end in zip(marks, marks[1:]):
        a, b = _vote(local, start, end), _vote(cloud, start, end)
        source = a if a is not None else b
        score, label = None, UNKNOWN
        if source is not None:
            score = round((source + 1) / 2, 3)  # directional index, not P(synthetic)
            # A weak opposite sign is not a dispute. Both sides must be decided.
            if a is not None and b is not None and a * b < 0 and abs(a) >= 0.35 and abs(b) >= 0.35:
                conflict_ms += end - start
            # Unreliable audio keeps the score for later metrics, and the verdict stays Inconclusive.
            if not unreliable:
                label = FAKE if score >= cutoff else REAL
        segments.append(dict(start_ms=start, end_ms=end, verdict=label, score=score))
    segments = _merge_same(segments)

    scored = [s for s in segments if s["score"] is not None]
    total = sum(s["end_ms"] - s["start_ms"] for s in scored)
    weighted = (sum(s["score"] * (s["end_ms"] - s["start_ms"]) for s in scored) / total) if total else None
    raw_local = None if local_score is None else float(local_score)
    if raw_local is not None:
        weighted = _centered(raw_local, cutoff)
    dispute = conflict_ms / duration if duration else 0
    local_vote, cloud_vote = _clip_vote(local), _clip_vote(cloud)
    disagrees = (
        local_vote is not None and cloud_vote is not None
        and local_vote * cloud_vote < 0 and abs(local_vote) >= 0.35 and abs(cloud_vote) >= 0.35
    )
    if conflict_ms or disagrees:
        warnings.append(
            f"Local and cloud detectors disagree on {conflict_ms / 1000:.1f} s of overlapping audio."
            if conflict_ms else
            "Local and cloud detectors disagree. The local answer is kept for review."
        )
    if unreliable:
        warnings.append("Insufficient reliable acoustic evidence.")
    if not scored and not unreliable:
        warnings.append("No usable detector results. Silence and missing checks are not genuine speech.")
    labels = {s["verdict"] for s in scored}
    if {REAL, FAKE} <= labels:
        warnings.append("Mixed findings: inspect the flagged intervals.")

    verdict = UNKNOWN
    if raw_local is not None and not unreliable:
        # A confident local answer is kept even when the cloud check disagrees.
        verdict = FAKE if raw_local >= cutoff else REAL
    elif weighted is not None and not unreliable:
        verdict = FAKE if weighted >= 0.50 else REAL
    if verdict == UNKNOWN and not any("ambiguous" in item or "No usable" in item for item in warnings):
        if labels == {UNKNOWN} or UNKNOWN in labels:
            warnings.append("Detector evidence is ambiguous across too much of the recording.")
    both = local_vote is not None and cloud_vote is not None
    confidence = "Moderate" if both and verdict != UNKNOWN and not disagrees else "Limited"
    return dict(verdict=verdict, confidence=confidence, contradictions=warnings,
                needs_human_review=verdict == UNKNOWN or disagrees or not both,
                weighted_score=None if weighted is None else round(weighted, 3),
                dispute_fraction=round(dispute, 3),
                segments=segments)


def waveform(samples, segments):
    img = Image.new("RGB", (960, 180), "#0f172a")
    draw = ImageDraw.Draw(img)
    colors = {REAL: "#34d399", FAKE: "#fb7185", UNKNOWN: "#fbbf24"}
    duration = segments[-1]["end_ms"]
    scale = 82 / max(.001, float(np.abs(samples).max()))
    i = 0
    for x, chunk in enumerate(np.array_split(samples, img.width)):
        while segments[i]["end_ms"] <= x * duration / img.width:
            i += 1
        draw.line((x, 90 - chunk.max()*scale, x, 90 - chunk.min()*scale),
                  fill=colors[segments[i]["verdict"]])
    data = io.BytesIO()
    img.save(data, format="PNG")
    return base64.b64encode(data.getvalue()).decode("ascii")
