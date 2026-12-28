"""Call the cloud speech check on every Phase 3 clip.

Only HTTP 200 scores are saved. Failed or rejected calls stay pending and are
retried. Audio under 1 second is repeated to 1.05 seconds so the cloud check
can score it. Modulate is not used.
"""
from __future__ import annotations

import io
import json
import os
import sys
import time
import wave
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

HERE = Path(__file__).resolve().parent
OUT = HERE / "phase3_full" / "cloud_results.jsonl"
CACHE = HERE / "phase3_full" / "clip_results.jsonl"
WORKERS = int(os.getenv("PHASE3_CLOUD_WORKERS", "3"))


def load_env():
    path = ROOT / ".env"
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip())
    os.environ["MODULATE_API_KEY"] = ""


def load_jsonl(path):
    rows = []
    if not path.exists():
        return rows
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def needs_repeat(row):
    duration = (row.get("quality") or {}).get("duration_seconds")
    return duration is None or float(duration) < 1.0


def cloud_audio(row):
    path = Path(row["path"])
    raw = path.read_bytes()
    if not needs_repeat(row):
        return raw, path.name, False
    from api.audio.intake import decode

    samples, _metadata = decode(raw)
    samples = np.asarray(samples, dtype=np.float32).reshape(-1)
    if samples.size == 0:
        raise ValueError("empty audio")
    need = int(16000 * 1.05)
    if samples.size < need:
        repeats = int(np.ceil(need / samples.size))
        samples = np.tile(samples, repeats)[:need]
    pcm = (np.clip(samples, -1, 1) * 32767).astype(np.int16)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16000)
        handle.writeframes(pcm.tobytes())
    return buffer.getvalue(), path.stem + ".wav", True


def key_of(row):
    return (row["clip_id"], row["level"])


def score_one(row):
    from api.audio.detectors import _oruk

    raw, filename, padded = cloud_audio(row)
    result = None
    http_status = None
    score = None
    for attempt in range(6):
        result = _oruk(raw, filename)
        evidence = result.get("evidence") or {}
        http_status = evidence.get("http_status")
        score = evidence.get("synthetic_score")
        if result.get("status") == "completed" and http_status == 200 and score is not None:
            break
        if http_status == 429:
            time.sleep(min(30, 2 ** attempt))
        else:
            time.sleep(1 + attempt)
    usable = result is not None and result.get("status") == "completed" and http_status == 200 and score is not None
    if not usable:
        return None
    return {
        "set": "phase3",
        "clip_id": row["clip_id"],
        "level": row["level"],
        "provider": "OrukZero",
        "http_status": 200,
        "usable": True,
        "score": float(score),
        "prediction": "Fake speech" if float(score) >= 0.5 else "Real speech",
        "padded": padded,
    }


def usable_rows(rows):
    kept = {}
    for row in rows:
        if row.get("usable") and row.get("http_status") == 200 and row.get("score") is not None:
            if row.get("set") not in (None, "phase3"):
                continue
            kept[key_of(row)] = {
                "set": "phase3",
                "clip_id": row["clip_id"],
                "level": row["level"],
                "provider": row.get("provider") or "OrukZero",
                "http_status": 200,
                "usable": True,
                "score": float(row["score"]),
                "prediction": row.get("prediction") or ("Fake speech" if float(row["score"]) >= 0.5 else "Real speech"),
                "padded": bool(row.get("padded")),
            }
    return kept


def main():
    load_env()
    if not os.getenv("ORUK_API_KEY", "").strip():
        raise SystemExit("ORUK_API_KEY is missing.")
    scored = load_jsonl(CACHE)
    if len(scored) != 43200:
        raise SystemExit(f"expected 43200 scored clips, found {len(scored)}")
    wanted = list(scored)
    kept = usable_rows(load_jsonl(OUT))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as handle:
        for row in kept.values():
            handle.write(json.dumps(row) + "\n")
    pending = [row for row in wanted if key_of(row) not in kept]
    print(
        f"cloud files {len(wanted)} saved {len(kept)} pending {len(pending)} workers {WORKERS}",
        flush=True,
    )
    rounds = 0
    while pending and rounds < 12:
        rounds += 1
        print(f"cloud round {rounds} pending {len(pending)}", flush=True)
        failed = []
        finished = 0
        with OUT.open("a", encoding="utf-8") as handle:
            with ThreadPoolExecutor(max_workers=WORKERS) as pool:
                futures = {pool.submit(score_one, row): row for row in pending}
                for future in as_completed(futures):
                    row = futures[future]
                    try:
                        result = future.result()
                    except Exception:
                        result = None
                    finished += 1
                    if result is None:
                        failed.append(row)
                    else:
                        handle.write(json.dumps(result) + "\n")
                        handle.flush()
                        kept[key_of(result)] = result
                    if finished == 1 or finished % 25 == 0 or finished == len(pending):
                        print(
                            f"cloud {len(kept)}/{len(wanted)} round {rounds} {row['level']} {row['clip_id']} "
                            f"saved_this_round={finished - len(failed)} retry={len(failed)}",
                            flush=True,
                        )
        pending = failed
        if pending:
            print(f"cloud retrying {len(pending)} calls that did not return a score", flush=True)
            time.sleep(8)
    if pending:
        raise SystemExit(f"cloud scores still missing {len(pending)}")
    print("cloud scoring complete", flush=True)


if __name__ == "__main__":
    main()
