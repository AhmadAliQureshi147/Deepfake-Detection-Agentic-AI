"""Recompute the upload agents on the scored files and compare with the saved rows."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SEED0 = Path(__file__).resolve().parent / "phase3_scenario1" / "clip_results_local_primary.jsonl"
SEED1 = Path(__file__).resolve().parent / "phase3_seeds" / "clip_results_seed1.jsonl"
SEED2 = Path(__file__).resolve().parent / "phase3_seeds" / "clip_results_seed2.jsonl"


def load_env():
    for line in (ROOT / ".env").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip())
    os.environ["AUDIO_LOCAL_MODEL"] = "spectra_wavlm"


def load(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def close(a, b, tol=1e-4):
    if a is None and b is None:
        return True
    if a is None or b is None:
        return False
    return abs(float(a) - float(b)) <= tol


def check_rows(rows, label):
    from api.audio import acoustics
    from api.audio.intake import decode

    mismatches = []
    checked = 0
    for row in rows:
        raw = Path(row["path"]).read_bytes()
        samples, meta = decode(raw)
        quality = acoustics.quality(samples, {**meta, "compare_highpass": True})["evidence"]
        spectral = acoustics.spectral(samples, meta)["evidence"]
        temporal = acoustics.temporal(samples, meta)["evidence"]
        prosody = acoustics.prosody(samples, meta)["evidence"]
        splicing = acoustics.splicing(samples, meta)["evidence"]
        saved_temporal = row["temporal"]
        saved_quality = row["quality"]
        saved_spectral = row["spectral"]
        saved_prosody = row["prosody"]
        saved_splicing = row["splicing"]
        pairs = [
            ("duration_ms", meta.get("duration_ms"), row["metadata"].get("duration_ms"), 1),
            ("active_seconds", quality.get("active_seconds"), saved_quality.get("active_seconds"), 1e-4),
            ("bandwidth", quality.get("bandwidth_99_hz"), saved_quality.get("bandwidth_99_hz"), 0),
            ("unreliable", quality.get("unreliable"), saved_quality.get("unreliable"), None),
            ("flux", spectral.get("median_flux"), saved_spectral.get("median_flux"), 1e-5),
            ("phase", spectral.get("median_phase_error_rad"), saved_spectral.get("median_phase_error_rad"), 1e-5),
            ("harmonics", spectral.get("mean_supported_harmonics"), saved_spectral.get("mean_supported_harmonics"), 1e-5),
            ("pause_count", temporal.get("pause_count"), saved_temporal.get("pause_count"), 0),
            ("level_step_count", temporal.get("level_step_count"), saved_temporal.get("level_step_count"), 0),
            ("repeated_pair_count", len(temporal.get("repeated_pairs_seconds") or []), saved_temporal.get("repeated_pair_count"), 0),
            ("pitch", prosody.get("pitch_median_hz"), saved_prosody.get("pitch_median_hz"), 1e-3),
            ("periodic", prosody.get("periodic_fraction"), saved_prosody.get("periodic_fraction"), 1e-5),
            ("sample_jump_count", len(splicing.get("sample_jump_seconds") or []), saved_splicing.get("sample_jump_count"), 0),
            ("phase_break_count", len(splicing.get("phase_break_seconds") or []), saved_splicing.get("phase_break_count"), 0),
            ("noise_floor_shift_count", len(splicing.get("noise_floor_shift_seconds") or []), saved_splicing.get("noise_floor_shift_count"), 0),
        ]
        for name, fresh, saved, tol in pairs:
            if tol is None:
                ok = fresh == saved
            elif isinstance(fresh, bool) or isinstance(saved, bool):
                ok = fresh == saved
            else:
                ok = close(fresh, saved, tol if tol else 0)
            if not ok:
                mismatches.append((row["level"], row["clip_id"], name, fresh, saved))
        # Verdict must follow the frozen local cutoff, and the writer must repeat it.
        cutoff = row.get("local_cutoff")
        local = row.get("local_score")
        if cutoff is None or local is None:
            mismatches.append((row["level"], row["clip_id"], "missing_local", local, cutoff))
        else:
            expected = "Fake speech" if float(local) >= float(cutoff) else "Real speech"
            if row["quality"].get("unreliable"):
                expected = "Inconclusive speech type"
            if row["verdict"] != expected:
                mismatches.append((row["level"], row["clip_id"], "verdict", row["verdict"], expected))
        if row["verdict"] not in (row.get("writer_summary") or ""):
            mismatches.append((row["level"], row["clip_id"], "writer", row.get("writer_summary"), row["verdict"]))
        checked += 1
        if checked % 50 == 0 or checked == len(rows):
            print(f"{label}: checked {checked}/{len(rows)} mismatches {len(mismatches)}", flush=True)
    return mismatches


def main():
    load_env()
    all_mismatches = []
    for label, path in (("seed0", SEED0), ("seed1", SEED1), ("seed2", SEED2)):
        rows = load(path)
        all_mismatches.extend(check_rows(rows, label))
    print("total mismatches", len(all_mismatches), flush=True)
    for item in all_mismatches[:30]:
        print(item, flush=True)
    if all_mismatches:
        raise SystemExit(1)
    print("all recomputed agent values match the saved rows", flush=True)


if __name__ == "__main__":
    main()
