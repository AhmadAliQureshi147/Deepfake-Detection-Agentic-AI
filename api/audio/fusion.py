"""Screening policy, not a calibrated estimate of authenticity."""

import base64
import io

import numpy as np
from PIL import Image, ImageDraw

REAL = "Real speech"
FAKE = "Fake speech"
UNKNOWN = "Inconclusive speech type"
# Modulate, the cloud API, counts three times the on-PC model.
CLOUD_WEIGHT = 3.0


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


def fuse(local, cloud, duration, unreliable):
    boundaries = {0, duration}
    for frame in local + cloud:
        boundaries.update(min(duration, max(0, frame[key])) for key in ("start_ms", "end_ms"))
    segments, warnings = [], []
    conflict_ms = 0
    marks = _keep_boundaries(boundaries, duration)
    for start, end in zip(marks, marks[1:]):
        a, b = _vote(local, start, end), _vote(cloud, start, end)
        votes = [(v, w) for v, w in [(a, 1.0), (b, CLOUD_WEIGHT)] if v is not None]
        score, label = None, UNKNOWN
        if votes and not unreliable and not (cloud and b is None):
            margin = sum(v * w for v, w in votes) / sum(w for _, w in votes)
            score = round((margin + 1) / 2, 3)  # directional index, not P(synthetic)
            # A weak opposite sign is not a dispute. Both sides must be decided.
            if a is not None and b is not None and a * b < 0 and abs(a) >= 0.35 and abs(b) >= 0.35:
                conflict_ms += end - start
            # The heavier cloud vote can still name the passage.
            if abs(margin) >= 0.45:
                label = FAKE if margin > 0 else REAL
        segments.append(dict(start_ms=start, end_ms=end, verdict=label, score=score))
    segments = _merge_same(segments)

    scored = [s for s in segments if s["score"] is not None]
    total = sum(s["end_ms"] - s["start_ms"] for s in scored)
    weighted = (sum(s["score"] * (s["end_ms"] - s["start_ms"]) for s in scored) / total) if total else None
    dispute = conflict_ms / duration if duration else 0
    if conflict_ms:
        warnings.append(
            f"Local and cloud detectors disagree on {conflict_ms / 1000:.1f} s of overlapping audio."
        )
    if unreliable:
        warnings.append("Insufficient reliable acoustic evidence.")
    if not scored and not unreliable:
        warnings.append("No usable detector results. Silence and missing checks are not genuine speech.")
    labels = {s["verdict"] for s in scored}
    if {REAL, FAKE} <= labels:
        warnings.append("Mixed findings: inspect the flagged intervals.")

    verdict = UNKNOWN
    if weighted is not None and not unreliable and dispute < 0.35:
        if weighted <= 0.40:
            verdict = REAL
        elif weighted >= 0.60:
            verdict = FAKE
    if verdict == UNKNOWN and not any("ambiguous" in item or "No usable" in item for item in warnings):
        if labels == {UNKNOWN} or UNKNOWN in labels or dispute >= 0.35:
            warnings.append("Detector evidence is ambiguous across too much of the recording.")
    both = all(any(f["verdict"] != "no-content" for f in frames) for frames in (local, cloud))
    confidence = "Moderate" if both and verdict != UNKNOWN and dispute < 0.2 else "Limited"
    return dict(verdict=verdict, confidence=confidence, contradictions=warnings,
                needs_human_review=verdict == UNKNOWN or dispute >= 0.2 or confidence == "Limited",
                weighted_score=None if weighted is None else round(weighted, 3),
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
