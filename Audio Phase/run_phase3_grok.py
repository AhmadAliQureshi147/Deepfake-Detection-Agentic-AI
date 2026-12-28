"""Run the Grok LLM brain on every Phase 3 clip.

One call returns both rankings. Only successful rankings are saved.
Failed calls stay pending and are retried. Grok does not change the verdict.
"""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

HERE = Path(__file__).resolve().parent
CACHE = HERE / "phase3_full" / "clip_results.jsonl"
CLOUD_PATH = HERE / "phase3_full" / "cloud_results.jsonl"
OUT = HERE / "phase3_full" / "grok_results.jsonl"
WORKERS = 1
JOBS = ["local", "cloud", "spectral", "temporal", "prosody", "splicing"]
CLOUD = {}
STALE_CLOUD = "No cloud speech key is configured."
OLD_CONFIRM = "Only one detector supplied usable evidence; independent confirmation is missing."


def load_env():
    path = ROOT / ".env"
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip())
    os.environ["LLM_BRAIN"] = "grok"


def load_jsonl(path):
    rows = []
    if not path.exists():
        return rows
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def agent_summary(row, name):
    for agent in row.get("agents") or []:
        if agent.get("agent") == name:
            return agent.get("summary") or ""
    return ""


def cloud_sentence(cloud_row):
    text = f"Cloud check score {float(cloud_row['score']):.4f}. {cloud_row['prediction']}."
    if cloud_row.get("padded"):
        text += " Short audio was repeated to 1.05 seconds."
    return text


def confirmation_sentence(verdict, cloud_row):
    if verdict == "Inconclusive speech type":
        return "The local verdict stays Inconclusive. The cloud check is recorded separately."
    if cloud_row.get("prediction") == verdict:
        return "The cloud check agrees with the local verdict."
    return "The cloud check disagrees with the local verdict."


def repair_text(text, verdict, cloud_row):
    text = text or ""
    if cloud_row:
        text = text.replace(STALE_CLOUD, cloud_sentence(cloud_row))
        text = text.replace(OLD_CONFIRM, confirmation_sentence(verdict, cloud_row))
    return text.strip()


def facts_for(row):
    cloud_row = CLOUD.get((row["clip_id"], row["level"]))
    facts = {
        "local": agent_summary(row, "Local Audio Deepfake Detection"),
        "cloud": cloud_sentence(cloud_row) if cloud_row else "Cloud score is not saved yet.",
        "quality": agent_summary(row, "Acoustic Quality and Enhancement"),
        "edits": agent_summary(row, "Audio Splicing Detection"),
    }
    if row.get("contradictions"):
        facts["review"] = " ".join(row.get("contradictions") or [])
    return facts


def repair_saved(saved, clip):
    facts = facts_for(clip)
    order = saved.get("reasoning_order") or []
    saved["reasoning_findings"] = [facts[key] for key in order if key in facts]
    cloud_row = CLOUD.get((clip["clip_id"], clip["level"]))
    writer = saved.get("writer_summary") or agent_summary(clip, "Forensic Report Writer")
    saved["writer_summary"] = repair_text(writer, clip.get("verdict"), cloud_row)
    saved["verdict"] = clip.get("verdict")
    saved["verdict_changed_by_llm"] = "no"
    return saved


def score_one(row):
    from api.audio.cursor_rank import rank_both

    facts = facts_for(row)
    try:
        pair = rank_both(
            "Schedule these checks based on signal quality. Prioritize detectors "
            "on usable speech and acoustic checks on degraded recordings.",
            dict(row.get("quality") or {}),
            JOBS,
            "Prioritize facts explaining this verdict. Lead with conflicts "
            "and uncertainty when applicable.",
            {"verdict": row.get("verdict"), "facts": facts},
            list(facts),
        )
    except Exception:
        pair = None
    if pair is None:
        return None
    manager, reasoning = pair
    if manager == ["splicing", "prosody", "temporal", "spectral", "cloud", "local"]:
        return None
    return {
        "clip_id": row["clip_id"],
        "level": row["level"],
        "level_name": row["level_name"],
        "condition": row["condition"],
        "starred": row["starred"],
        "llm_brain": "grok",
        "verdict": row["verdict"],
        "fusion_score": row.get("fusion_score"),
        "manager_ok": True,
        "manager_order": manager,
        "reasoning_ok": True,
        "reasoning_order": reasoning,
        "reasoning_findings": [facts[key] for key in reasoning],
        "writer_summary": repair_text(
            agent_summary(row, "Forensic Report Writer"),
            row.get("verdict"),
            CLOUD.get((row["clip_id"], row["level"])),
        ),
        "orchestrator_source": "Grok ranking",
        "verdict_changed_by_llm": "no",
    }


def successful(rows):
    kept = {}
    for row in rows:
        copied = row.get("manager_order") == ["splicing", "prosody", "temporal", "spectral", "cloud", "local"]
        if (
            row.get("manager_ok")
            and row.get("reasoning_ok")
            and row.get("manager_order")
            and row.get("reasoning_order")
            and not copied
        ):
            kept[(row["clip_id"], row["level"])] = row
    return kept


def main():
    load_env()
    os.environ["LOCAL_LLM_MODEL"] = os.getenv("LOCAL_LLM_MODEL", "qwen2.5:7b")
    scored = load_jsonl(CACHE)
    if len(scored) != 43200:
        raise SystemExit(f"expected 43200 scored clips, found {len(scored)}")
    clips = {(row["clip_id"], row["level"]): row for row in scored}
    CLOUD.clear()
    for row in load_jsonl(CLOUD_PATH):
        if row.get("usable") and row.get("http_status") == 200 and row.get("score") is not None:
            CLOUD[(row["clip_id"], row["level"])] = row
    if len(CLOUD) != 43200:
        raise SystemExit(f"expected 43200 cloud scores, found {len(CLOUD)}")
    kept = {}
    for key, row in successful(load_jsonl(OUT)).items():
        clip = clips.get(key)
        if clip is None or key not in CLOUD:
            continue
        kept[key] = repair_saved(row, clip)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as handle:
        for row in kept.values():
            handle.write(json.dumps(row) + "\n")
    pending = [row for row in scored if (row["clip_id"], row["level"]) not in kept]
    print(f"grok scored {len(scored)} saved {len(kept)} pending {len(pending)} workers {WORKERS}", flush=True)
    rounds = 0
    while pending and rounds < 12:
        rounds += 1
        print(f"grok round {rounds} pending {len(pending)}", flush=True)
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
                        kept[(result["clip_id"], result["level"])] = result
                    if finished == 1 or finished % 20 == 0 or finished == len(pending):
                        print(
                            f"grok {len(kept)}/43200 round {rounds} {row['level']} {row['clip_id']} "
                            f"saved_this_round={finished - len(failed)} retry={len(failed)}",
                            flush=True,
                        )
        pending = failed
        if pending:
            print(f"grok retrying {len(pending)} clips that did not return a ranking", flush=True)
            time.sleep(5)
    if pending:
        raise SystemExit(f"grok rankings still missing {len(pending)}")
    print("grok pass complete", flush=True)


if __name__ == "__main__":
    main()
