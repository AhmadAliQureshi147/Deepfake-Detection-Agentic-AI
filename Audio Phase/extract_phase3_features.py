"""Recompute metadata and acoustic measures for every Phase 3 clip."""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from api.audio import acoustics
from api.audio.intake import decode

HERE = Path(__file__).resolve().parent
OUT = HERE / "phase3_full" / "feature_results.jsonl"
CACHE = HERE / "phase3_full" / "clip_results.jsonl"


def load_jsonl(path):
    rows = []
    if not path.exists():
        return rows
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def key_of(row):
    return (row["clip_id"], row["level"])


def measure(row):
    path = Path(row["path"])
    samples, meta = decode(path.read_bytes())
    spectral = acoustics.spectral(samples, meta).get("evidence") or {}
    temporal = acoustics.temporal(samples, meta).get("evidence") or {}
    prosody = acoustics.prosody(samples, meta).get("evidence") or {}
    splicing = acoustics.splicing(samples, meta).get("evidence") or {}
    frames = row.get("spectra_frames") or []
    fake_frames = [frame for frame in frames if frame.get("verdict") == "synthetic"]
    flagged_ms = sum(max(0, frame.get("end_ms", 0) - frame.get("start_ms", 0)) for frame in fake_frames)
    return {
        "set": "phase3",
        "clip_id": row["clip_id"],
        "level": row["level"],
        "level_name": row.get("level_name"),
        "condition": row.get("condition"),
        "true_label": row.get("true_label"),
        "duration_seconds": (meta.get("duration_ms") or 0) / 1000,
        "sample_rate": meta.get("sample_rate"),
        "codec": meta.get("codec"),
        "bitrate": meta.get("bit_rate"),
        "channels": meta.get("channels"),
        "median_flux": spectral.get("median_flux"),
        "median_phase_error": spectral.get("median_phase_error_rad"),
        "mean_supported_harmonics": spectral.get("mean_supported_harmonics"),
        "pause_count": temporal.get("pause_count"),
        "level_step_count": temporal.get("level_step_count"),
        "repeated_pair_count": len(temporal.get("repeated_pairs_seconds") or []),
        "median_pitch": prosody.get("pitch_median_hz"),
        "pitch_span_semitones": prosody.get("pitch_span_semitones"),
        "periodic_fraction": prosody.get("periodic_fraction"),
        "energy_peaks_per_second": prosody.get("energy_peaks_per_second"),
        "sample_jump_count": len(splicing.get("sample_jump_seconds") or []),
        "phase_break_count": len(splicing.get("phase_break_seconds") or []),
        "noise_floor_shift_count": len(splicing.get("noise_floor_shift_seconds") or []),
        "boundary_found": "yes" if (splicing.get("sample_jump_seconds") or splicing.get("phase_break_seconds")) else "no",
        "interval_count": len(frames),
        "fake_flagged_count": len(fake_frames),
        "fake_flagged_seconds": flagged_ms / 1000,
    }


def measure_safe(row):
    try:
        return measure(row)
    except Exception as exc:
        return {"clip_id": row["clip_id"], "level": row["level"], "error": str(exc)}


def main():
    items = []
    for row in load_jsonl(CACHE):
        items.append({**row, "set": "phase3"})
    if len(items) != 43200:
        raise SystemExit(f"expected 43200 clips, found {len(items)}")
    kept = {}
    for row in load_jsonl(OUT):
        if not row.get("error") and row.get("duration_seconds") is not None:
            kept[key_of(row)] = row
    with OUT.open("w", encoding="utf-8") as handle:
        for row in kept.values():
            handle.write(json.dumps(row) + "\n")
    pending = [row for row in items if key_of(row) not in kept]
    print(f"features saved {len(kept)} pending {len(pending)}", flush=True)
    workers = 4
    rounds = 0
    while pending and rounds < 4:
        rounds += 1
        print(f"features round {rounds} pending {len(pending)} workers {workers}", flush=True)
        failed = []
        with OUT.open("a", encoding="utf-8") as handle:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                for index, result in enumerate(pool.map(measure_safe, pending, chunksize=8), 1):
                    if result.get("error"):
                        failed.append(pending[index - 1])
                    else:
                        handle.write(json.dumps(result) + "\n")
                        kept[key_of(result)] = result
                    if index == 1 or index % 200 == 0 or index == len(pending):
                        handle.flush()
                        print(
                            f"features {len(kept)}/43200 {result.get('level')} {result.get('clip_id')}",
                            flush=True,
                        )
        pending = failed
    if pending:
        raise SystemExit(f"feature rows still missing {len(pending)}")
    print("feature extraction complete", flush=True)


if __name__ == "__main__":
    main()
