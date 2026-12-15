"""Screening policy, not a calibrated estimate of authenticity."""

import base64
import io

import numpy as np
from PIL import Image, ImageDraw

UNKNOWN = "Inconclusive"


def _vote(frames, start, end):
    # Average within a detector first: overlapping windows are not independent votes.
    values = []
    for frame in frames:
        if frame["start_ms"] < end and frame["end_ms"] > start and frame["verdict"] != "no-content":
            direction = 1 if frame["verdict"] == "synthetic" else -1
            values.append(direction * frame["confidence"])
    return sum(values) / len(values) if values else None


def fuse(local, cloud, duration, unreliable):
    boundaries = {0, duration}
    for frame in local + cloud:
        boundaries.update(min(duration, frame[key]) for key in ("start_ms", "end_ms"))
    times = sorted(boundaries)
    segments, warnings = [], []
    conflict = False
    for start, end in zip(times, times[1:]):
        a, b = _vote(local, start, end), _vote(cloud, start, end)
        votes = [(v, w) for v, w in [(a, 1), (b, 1.25)] if v is not None]
        score, label = None, UNKNOWN
        if votes and not unreliable and not (cloud and b is None):
            margin = sum(v*w for v, w in votes) / sum(w for _, w in votes)
            score = round((margin + 1) / 2, 3)  # directional index, not P(synthetic)
            if a is not None and b is not None and a*b < 0:
                conflict = True
            elif abs(margin) >= .7:
                label = "Synthetic" if margin > 0 else "Genuine"
        segments.append(dict(start_ms=start, end_ms=end, verdict=label, score=score))

    if conflict:
        warnings.append("Local and cloud detectors disagree on overlapping audio.")
    if unreliable:
        warnings.append("Insufficient reliable acoustic evidence.")
    labels = {s["verdict"] for s in segments if s["score"] is not None}
    if not labels and not unreliable:
        warnings.append("No usable detector results. Silence and missing checks are not genuine speech.")
    if {"Genuine", "Synthetic"} <= labels:
        warnings.append("Mixed findings: inspect the flagged intervals.")
    if labels == {UNKNOWN} or (UNKNOWN in labels and not warnings):
        warnings.append("Detector evidence is ambiguous.")
    verdict = next(iter(labels)) if len(labels) == 1 and not warnings else UNKNOWN
    both = all(any(f["verdict"] != "no-content" for f in frames) for frames in (local, cloud))
    confidence = "Moderate" if both and verdict != UNKNOWN else "Limited"
    return dict(verdict=verdict, confidence=confidence, contradictions=warnings,
                needs_human_review=confidence == "Limited", segments=segments)


def waveform(samples, segments):
    img = Image.new("RGB", (960, 180), "#0f172a")
    draw = ImageDraw.Draw(img)
    colors = {"Genuine": "#34d399", "Synthetic": "#fb7185", UNKNOWN: "#fbbf24"}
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
