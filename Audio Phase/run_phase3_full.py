"""Score Phase 3 on the same Phase 2 audio: 1,600 clips at clean and every damaged level.

The local verdict does not use the cloud check. Cloud is skipped on this full set.
The true label is used only after scoring, when the workbook is filled.
"""
from __future__ import annotations

import csv
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DATA = Path(r"D:\Maam Deepfake")
IDS = DATA / "phase2" / "results" / "paper" / "phase2_test_ids.csv"
CLEAN = DATA / "LA" / "LA" / "ASVspoof2019_LA_eval" / "flac"
AUDIO = DATA / "phase2" / "audio"
PER_CLIP = DATA / "phase2" / "results" / "paper" / "per_clip"
OUT = Path(__file__).resolve().parent / "phase3_full"
CACHE = OUT / "clip_results.jsonl"
WORKBOOK = Path(__file__).resolve().parents[1] / "Phase3_Results_Updated.xlsx"
WORKBOOK_COPY = Path(__file__).resolve().parent / "Phase3_Results.xlsx"

PROJECT = "DeepFake Audio Agentic AI"
LOCAL_NAME = "Agentic AI Deepfake Audio Model"
SEED = 0
FORCED_CUTOFF = 0.50
LLM_BRAIN = "none"
LEVELS = (
    ("clean", "Clean", "clean", False),
    ("mp3_16", "Lossy compression", "MP3 16 kbps", True),
    ("reenc_3", "Re-encoding", "3 passes at 64 kbps", True),
    ("pink_10", "Background noise", "Pink noise 10 dB", True),
    ("rt60_0.5", "Reverberation", "RT60 0.5 s", True),
    ("band_300_3400", "Bandwidth limitation", "Band-pass 300-3400 Hz", True),
    ("speech_1", "Short duration", "1 s from speech start", True),
    ("mp3_64", "Lossy compression", "MP3 64 kbps", False),
    ("mp3_32", "Lossy compression", "MP3 32 kbps", False),
    ("opus_32", "Lossy compression", "Opus 32 kbps", False),
    ("opus_16", "Lossy compression", "Opus 16 kbps", False),
    ("reenc_1", "Re-encoding", "1 pass at 64 kbps", False),
    ("reenc_2", "Re-encoding", "2 passes at 64 kbps", False),
    ("reenc_5", "Re-encoding", "5 passes at 64 kbps", False),
    ("pink_20", "Background noise", "Pink noise 20 dB", False),
    ("pink_5", "Background noise", "Pink noise 5 dB", False),
    ("pink_0", "Background noise", "Pink noise 0 dB", False),
    ("white_10", "Background noise", "White noise 10 dB", False),
    ("rt60_0.3", "Reverberation", "RT60 0.3 s", False),
    ("rt60_0.8", "Reverberation", "RT60 0.8 s", False),
    ("rt60_1.2", "Reverberation", "RT60 1.2 s", False),
    ("band_50_7000", "Bandwidth limitation", "Band-pass 50-7000 Hz", False),
    ("lowpass_2000", "Bandwidth limitation", "Low-pass 2000 Hz", False),
    ("speech_3", "Short duration", "3 s from speech start", False),
    ("speech_2", "Short duration", "2 s from speech start", False),
    ("speech_0.5", "Short duration", "0.5 s from speech start", False),
    ("first_1", "Short duration", "First 1 s of the file", False),
)
DETECTORS = (
    "WavLM-Base",
    "Wav2Vec2-Base",
    "AASIST",
    "AASIST-L",
    "RawNet2",
    "RawGAT-ST",
    "LFCC-LCNN",
)
STARRED = tuple(level for level, _c, _n, starred in LEVELS if starred)


def load_env():
    path = ROOT / ".env"
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip())
    os.environ["AUDIO_LOCAL_MODEL"] = "spectra_wavlm"
    os.environ["LLM_BRAIN"] = LLM_BRAIN
    # The locked verdict is the local score. Cloud stays a verified second check,
    # and is not called on every full-set clip: OrukZero rejects audio under 1 s
    # and 43,200 cloud calls would dominate runtime.
    os.environ["ORUK_API_KEY"] = ""
    os.environ["MODULATE_API_KEY"] = ""


def read_ids():
    with IDS.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def all_items(rows):
    items = []
    for level, condition, level_name, starred in LEVELS:
        for row in rows:
            genuine = row["true_label"] == "0"
            items.append({
                "clip_id": row["clip_id"],
                "true_label": "Genuine" if genuine else "Fake",
                "attack": "" if genuine else row["attack_id"],
                "condition": condition,
                "level": level,
                "level_name": level_name,
                "starred": "yes" if starred else "no",
            })
    return items


def clip_path(item):
    if item["level"] == "clean":
        return CLEAN / f"{item['clip_id']}.flac"
    folder = "real" if item["true_label"] == "Genuine" else "fake"
    return AUDIO / item["level"] / folder / f"{item['clip_id']}.wav"


def load_cache():
    done = {}
    if not CACHE.exists():
        return done
    with CACHE.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                done[(row["clip_id"], row["level"])] = row
    return done


def agent_map(report):
    found = {}
    for card in report.get("agents") or []:
        found[card["name"].replace(" Agent", "")] = card
    return found


def score_one(item):
    from api.audio.runner import investigate_audio

    path = clip_path(item)
    started = time.perf_counter()
    raw = path.read_bytes()
    report = investigate_audio(raw, path.name, llm_brain=LLM_BRAIN)
    cards = agent_map(report)
    local = cards.get("Local Audio Deepfake Detection", {})
    quality = cards.get("Acoustic Quality and Enhancement", {})
    local_ev = local.get("evidence") or {}
    quality_ev = quality.get("evidence") or {}
    verdict = report.get("verdict")
    true_fake = item["true_label"] == "Fake"
    correct = (verdict == "Fake speech" and true_fake) or (verdict == "Real speech" and not true_fake)
    agents = []
    for name in (
        "AI Forensics Orchestrator",
        "Local Audio Deepfake Detection",
        "Cloud Audio Verification",
        "Audio Integrity and Metadata",
        "Acoustic Quality and Enhancement",
        "Spectral Forensics",
        "Temporal Analysis",
        "Prosodic Analysis",
        "Segment Localisation",
        "Audio Splicing Detection",
        "Evidence Fusion",
        "LLM Forensic Reasoning",
        "Forensic Report Writer",
    ):
        card = cards.get(name, {})
        agents.append({
            "agent": name,
            "status": card.get("status", "error"),
            "summary": card.get("summary", ""),
            "time_ms": card.get("duration_ms"),
        })
    required = [
        "Local Audio Deepfake Detection",
        "Audio Integrity and Metadata",
        "Acoustic Quality and Enhancement",
        "Spectral Forensics",
        "Temporal Analysis",
        "Prosodic Analysis",
        "Segment Localisation",
        "Audio Splicing Detection",
        "Evidence Fusion",
    ]
    failed = [agent["agent"] for agent in agents if agent["agent"] in required and agent["status"] not in {"completed", "skipped"}]
    if local.get("status") != "completed" or local_ev.get("synthetic_score") is None:
        failed.append("Local Audio Deepfake Detection")
    provider = local_ev.get("wavlm_provider") or local_ev.get("execution_provider")
    if provider not in {"DmlExecutionProvider", "CUDAExecutionProvider"}:
        failed.append(f"GPU provider {provider}")
    return {
        **item,
        "path": str(path),
        "llm_brain": LLM_BRAIN,
        "spectra_score": local_ev.get("spectra_synthetic_score", local_ev.get("synthetic_score")),
        "wavlm_score": local_ev.get("wavlm_score"),
        "local_score": local_ev.get("synthetic_score"),
        "local_route": local_ev.get("route"),
        "local_cutoff": local_ev.get("local_cutoff"),
        "local_status": local.get("status"),
        "spectra_provider": provider,
        "cloud_provider": "",
        "cloud_score": None,
        "cloud_prediction": "",
        "cloud_http_status": "",
        "modulate_http_status": "",
        "fusion_score": report.get("weighted_score"),
        "verdict": verdict,
        "confidence": report.get("confidence"),
        "human_review": "yes" if report.get("needs_human_review") else "no",
        "dispute_fraction": report.get("dispute_fraction"),
        "correct": "yes" if correct else "no",
        "inconclusive": "yes" if verdict == "Inconclusive speech type" else "no",
        "runtime_ms": round((time.perf_counter() - started) * 1000),
        "contradictions": report.get("contradictions") or [],
        "quality": quality_ev,
        "spectra_frames": local_ev.get("frames") or [],
        "agents": agents,
        "agent_faults": failed,
    }


def scan(items):
    OUT.mkdir(parents=True, exist_ok=True)
    done = load_cache()
    pending = [item for item in items if (item["clip_id"], item["level"]) not in done]
    print(f"cached {len(done)} pending {len(pending)} total {len(items)}", flush=True)
    with CACHE.open("a", encoding="utf-8") as handle:
        for index, item in enumerate(pending, 1):
            try:
                row = score_one(item)
            except Exception as exc:
                row = {
                    **item,
                    "path": str(clip_path(item)),
                    "llm_brain": LLM_BRAIN,
                    "spectra_score": None,
                    "local_score": None,
                    "local_route": "",
                    "local_cutoff": None,
                    "local_status": "error",
                    "spectra_provider": "",
                    "fusion_score": None,
                    "verdict": "Inconclusive speech type",
                    "confidence": "Limited",
                    "human_review": "yes",
                    "dispute_fraction": 0,
                    "correct": "no",
                    "inconclusive": "yes",
                    "runtime_ms": None,
                    "contradictions": [str(exc)],
                    "quality": {},
                    "spectra_frames": [],
                    "cloud_provider": "",
                    "cloud_score": None,
                    "cloud_prediction": "",
                    "cloud_http_status": "",
                    "modulate_http_status": "",
                    "agents": [],
                    "agent_faults": ["score_one exception"],
                }
            handle.write(json.dumps(row) + "\n")
            handle.flush()
            done[(row["clip_id"], row["level"])] = row
            if row.get("agent_faults"):
                print(
                    f"FAULT {item['level']} {item['clip_id']} {row['agent_faults']}",
                    flush=True,
                )
            if index == 1 or index % 50 == 0 or index == len(pending):
                print(
                    f"{len(done)}/{len(items)} {item['level']} {item['clip_id']} "
                    f"{row['true_label']} {row['verdict']} {row['runtime_ms']} ms "
                    f"{row.get('spectra_provider')} faults={row.get('agent_faults') or []}",
                    flush=True,
                )
    return [done[(item["clip_id"], item["level"])] for item in items]


def eer(y, scores):
    fpr, tpr, _ = roc_curve(y, scores)
    fnr = 1 - tpr
    index = int(np.nanargmin(np.abs(fpr - fnr)))
    return float((fpr[index] + fnr[index]) / 2)


def safe_auc(y, scores, kind="roc"):
    if len(set(y)) < 2 or len(y) == 0:
        return None
    if kind == "roc":
        return float(roc_auc_score(y, scores))
    return float(average_precision_score(y, scores))


def detector_table(level):
    rows = {}
    for name in DETECTORS:
        path = PER_CLIP / f"{name}__{level}.csv"
        with path.open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                rows[(name, row["clip_id"])] = row
    return rows


def binary_metrics(y, pred, scores=None):
    y = np.asarray(y)
    pred = np.asarray(pred)
    genuine = y == 0
    fake = y == 1
    result = {
        "accuracy": float(accuracy_score(y, pred)) if len(y) else None,
        "precision": float(precision_score(y, pred, zero_division=0)) if len(y) else None,
        "recall": float(recall_score(y, pred, zero_division=0)) if len(y) else None,
        "specificity": float(recall_score(1 - y, 1 - pred, zero_division=0)) if len(y) else None,
        "f1": float(f1_score(y, pred, zero_division=0)) if len(y) else None,
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)) if len(y) else None,
        "fpr": float(np.mean(pred[genuine] == 1)) if genuine.any() else None,
        "fnr": float(np.mean(pred[fake] == 0)) if fake.any() else None,
        "fake_recall": float(np.mean(pred[fake] == 1)) if fake.any() else None,
        "genuine_recall": float(np.mean(pred[genuine] == 0)) if genuine.any() else None,
        "genuine_called_fake": int(np.sum(pred[genuine] == 1)) if genuine.any() else 0,
        "fake_missed": int(np.sum(pred[fake] == 0)) if fake.any() else 0,
    }
    if scores is not None and len(y):
        result["roc_auc"] = safe_auc(y, scores, "roc")
        result["pr_auc"] = safe_auc(y, scores, "pr")
        result["eer"] = eer(y, scores) if len(set(y)) == 2 else None
    else:
        result["roc_auc"] = result["pr_auc"] = result["eer"] = None
    return result


def subset(rows, level):
    return [row for row in rows if row["level"] == level]


def agentic_forced(rows):
    y, pred, scores = [], [], []
    for row in rows:
        score = row.get("fusion_score")
        if score is None:
            continue
        y.append(1 if row["true_label"] == "Fake" else 0)
        scores.append(float(score))
        pred.append(1 if float(score) >= FORCED_CUTOFF else 0)
    return y, pred, scores


def detector_metrics(saved, name, clip_ids):
    y, pred, scores = [], [], []
    for clip_id in clip_ids:
        item = saved[(name, clip_id)]
        y.append(int(item["true_label"]))
        pred.append(int(item["predicted_label"]))
        scores.append(float(item["score_p_fake"]))
    return binary_metrics(y, pred, scores)


def write_sheet(wb, title, headers, records):
    ws = wb.create_sheet(title)
    ws.append(headers)
    for cell in ws[1]:
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor="1F4E79")
    for record in records:
        ws.append([record.get(key) for key in headers])
    ws.auto_filter.ref = ws.dimensions
    ws.freeze_panes = "A2"
    return ws


def rank_rows(damaged_records, systems, starred_only):
    scored = []
    for name in systems:
        part = [
            row for row in damaged_records
            if row["System"] == name and (row["Starred"] == "yes" if starred_only else True)
        ]
        macros = [row["Macro-F1"] for row in part if row["Macro-F1"] is not None]
        drops = [row["Macro-F1 drop"] for row in part if row["Macro-F1 drop"] is not None]
        coverage = [row["Coverage"] for row in part if row["Coverage"] is not None]
        scored.append({
            "System": name,
            "Mean damaged macro-F1": float(np.mean(macros)) if macros else None,
            "Worst-case macro-F1": float(np.min(macros)) if macros else None,
            "Mean drop": float(np.mean(drops)) if drops else None,
            "Maximum drop": float(np.max(drops)) if drops else None,
            "Mean coverage": float(np.mean(coverage)) if coverage else None,
        })
    scored.sort(key=lambda row: (
        row["Mean drop"] if row["Mean drop"] is not None else 1e9,
        -(row["Mean damaged macro-F1"] or -1),
    ))
    return [{"Rank": index, **row} for index, row in enumerate(scored, 1)]


def winner_text(clean_records, starred_rank):
    agentic = next(row for row in clean_records if row["System"] == LOCAL_NAME)
    detectors = [row for row in clean_records if row["System"] in DETECTORS]
    best_auc = max(row["ROC-AUC"] for row in detectors)
    best_eer = min(row["EER"] for row in detectors)
    best_strict = max(row["Strict accuracy"] for row in detectors)
    clean_win = (
        agentic["ROC-AUC"] > best_auc
        and agentic["EER"] < best_eer
        and agentic["Strict accuracy"] > best_strict
    )
    agentic_rank = next(row for row in starred_rank if row["System"] == LOCAL_NAME)
    detector_rank = [row for row in starred_rank if row["System"] in DETECTORS]
    damaged_win = (
        agentic_rank["Mean damaged macro-F1"] > max(row["Mean damaged macro-F1"] for row in detector_rank)
        or agentic_rank["Mean drop"] < min(row["Mean drop"] for row in detector_rank)
        or agentic_rank["Worst-case macro-F1"] > max(row["Worst-case macro-F1"] for row in detector_rank)
    )
    coverage_ok = (agentic_rank["Mean coverage"] or 0) >= 0.95
    if clean_win and damaged_win and coverage_ok:
        return LOCAL_NAME
    if damaged_win and coverage_ok and not clean_win:
        return f"{LOCAL_NAME} on damaged audio; clean win rule not met"
    if clean_win and not damaged_win:
        return f"{LOCAL_NAME} on clean audio; damaged win rule not met"
    return "No system meets the full win rule"


def build_workbook(rows):
    wb = Workbook()
    overview = wb.active
    overview.title = "Overview"
    clean = subset(rows, "clean")
    clip_ids = [row["clip_id"] for row in clean]
    gpu = sorted({row.get("spectra_provider") for row in rows if row.get("spectra_provider")})
    n_genuine = sum(row["true_label"] == "Genuine" for row in clean)
    n_fake = sum(row["true_label"] == "Fake" for row in clean)

    clean_saved = detector_table("clean")
    clean_records = []
    clean_macro = {}
    for name in DETECTORS:
        metrics = detector_metrics(clean_saved, name, clip_ids)
        clean_macro[name] = metrics["macro_f1"]
        clean_records.append({
            "System": name, "Accuracy": metrics["accuracy"], "Precision": metrics["precision"],
            "Recall": metrics["recall"], "Specificity": metrics["specificity"], "F1": metrics["f1"],
            "Macro-F1": metrics["macro_f1"], "ROC-AUC": metrics["roc_auc"], "PR-AUC": metrics["pr_auc"],
            "EER": metrics["eer"], "Fake recall": metrics["fake_recall"],
            "Genuine recall": metrics["genuine_recall"], "Coverage": 1.0, "Inconclusive rate": 0.0,
            "Strict accuracy": metrics["accuracy"], "Genuine called fake": metrics["genuine_called_fake"],
            "Fake missed": metrics["fake_missed"], "Sample files": len(clip_ids),
        })
    y, pred, scores = agentic_forced(clean)
    metrics = binary_metrics(y, pred, scores)
    decided = [row for row in clean if row["inconclusive"] == "no"]
    clean_macro[LOCAL_NAME] = metrics["macro_f1"]
    clean_records.append({
        "System": LOCAL_NAME, "Accuracy": metrics["accuracy"], "Precision": metrics["precision"],
        "Recall": metrics["recall"], "Specificity": metrics["specificity"], "F1": metrics["f1"],
        "Macro-F1": metrics["macro_f1"], "ROC-AUC": metrics["roc_auc"], "PR-AUC": metrics["pr_auc"],
        "EER": metrics["eer"], "Fake recall": metrics["fake_recall"],
        "Genuine recall": metrics["genuine_recall"],
        "Coverage": (len(decided) / len(clean)) if clean else None,
        "Inconclusive rate": (sum(row["inconclusive"] == "yes" for row in clean) / len(clean)) if clean else None,
        "Strict accuracy": (sum(row["correct"] == "yes" for row in clean) / len(clean)) if clean else None,
        "Genuine called fake": metrics["genuine_called_fake"], "Fake missed": metrics["fake_missed"],
        "Sample files": len(clean),
    })

    damaged_records = []
    for level, condition, level_name, starred in LEVELS:
        if level == "clean":
            continue
        block = subset(rows, level)
        ids = [row["clip_id"] for row in block]
        saved_level = detector_table(level)
        for name in DETECTORS:
            metrics = detector_metrics(saved_level, name, ids)
            drop = None if clean_macro[name] is None or metrics["macro_f1"] is None else (
                (clean_macro[name] - metrics["macro_f1"]) * 100
            )
            damaged_records.append({
                "Condition": condition, "Level": level_name, "Starred": "yes" if starred else "no",
                "System": name, "Macro-F1": metrics["macro_f1"], "FPR": metrics["fpr"],
                "FNR": metrics["fnr"], "ROC-AUC": metrics["roc_auc"], "EER": metrics["eer"],
                "Macro-F1 drop": drop, "Coverage": 1.0, "Inconclusive rate": 0.0,
                "Strict accuracy": metrics["accuracy"], "Sample files": len(ids),
            })
        y, pred, scores = agentic_forced(block)
        metrics = binary_metrics(y, pred, scores)
        drop = None if clean_macro[LOCAL_NAME] is None or metrics["macro_f1"] is None else (
            (clean_macro[LOCAL_NAME] - metrics["macro_f1"]) * 100
        )
        decided = [row for row in block if row["inconclusive"] == "no"]
        damaged_records.append({
            "Condition": condition, "Level": level_name, "Starred": "yes" if starred else "no",
            "System": LOCAL_NAME, "Macro-F1": metrics["macro_f1"], "FPR": metrics["fpr"],
            "FNR": metrics["fnr"], "ROC-AUC": metrics["roc_auc"], "EER": metrics["eer"],
            "Macro-F1 drop": drop,
            "Coverage": (len(decided) / len(block)) if block else None,
            "Inconclusive rate": (sum(row["inconclusive"] == "yes" for row in block) / len(block)) if block else None,
            "Strict accuracy": (sum(row["correct"] == "yes" for row in block) / len(block)) if block else None,
            "Sample files": len(block),
        })

    systems = list(DETECTORS) + [LOCAL_NAME]
    starred_rank = rank_rows(damaged_records, systems, True)
    all_rank = rank_rows(damaged_records, systems, False)
    winner = winner_text(clean_records, starred_rank)

    overview_rows = [
        ("Project", PROJECT),
        ("Phase", "Phase 3 full Phase 2 audio"),
        ("System", "Agentic audio crew on the upload path"),
        ("Local detector", LOCAL_NAME),
        ("Local blend", "0.4 WavLM + 0.6 Spectra. Default cutoff 0.5345, short cutoff 0.6920, chosen on development audio"),
        ("Reverb route", "If duration is over 1.25 s and the frozen reverb cue fires, the local reverb route decides, cutoff 0.9576"),
        ("Short route", "If duration is at most 1.25 s, the blend decides with cutoff 0.6920"),
        ("Spectra execution provider", ", ".join(str(item) for item in gpu)),
        ("Cloud detector", "The cloud API is not a Phase 3 score. No failed or rejected API call is used as a result. The local model is the verdict."),
        ("Agents", "Local upload agents run on every scored clip."),
        ("GPU", "Spectra and WavLM use the RTX 4050 through DirectML."),
        ("LLM brain", "off for the scored verdicts. Failed Grok ranking calls are not included in this workbook."),
        ("Fusion rule", "The local score is the verdict. Unreliable audio is Inconclusive."),
        ("Forced macro-F1 cutoff", 0.50),
        ("Fusion score", "Routed local score, mapped so each frozen cutoff sits at 0.50"),
        ("Sample seed", SEED),
        ("Clean files", str(CLEAN)),
        ("Damaged files", str(AUDIO)),
        ("Clip ID list", str(IDS)),
        ("Clean files scored", f"{n_genuine} genuine + {n_fake} fake = {len(clean)}"),
        ("Each damaged level", "800 genuine + 800 fake = 1600 files"),
        ("Damaged levels", "26, the same levels as Phase 2"),
        ("Total files", len(rows)),
        ("Win rule", "Clean ROC-AUC and EER better than the Phase 2 detectors, higher strict accuracy; damaged macro-F1 higher, smaller drop, or higher worst-case macro-F1; coverage stays high."),
        ("Winner", winner),
        ("Files per level", "1,600 at clean and at every damaged level, including every starred level. This replaces the earlier 400-file sample."),
        ("Three-way decision", "Real speech, Fake speech, and Inconclusive speech type are all recorded. Inconclusive occurs when the audio is unreliable."),
        ("Note", "This workbook scores the same 1,600 clip IDs and the same 26 damaged levels as Phase 2. Rows are the completed local-model scores only."),
    ]
    overview.append(["Setting", "Value"])
    for cell in overview[1]:
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor="1F4E79")
    for key, value in overview_rows:
        overview.append([key, value])

    count_rows = []
    for level, condition, level_name, starred in LEVELS:
        block = subset(rows, level)
        count_rows.append({
            "Phase": "Phase 2 and Phase 3",
            "Set": level_name if level != "clean" else "Clean",
            "Condition": condition,
            "Starred": "yes" if starred else "no",
            "Genuine": sum(row["true_label"] == "Genuine" for row in block),
            "Fake": sum(row["true_label"] == "Fake" for row in block),
            "Files scored": len(block),
            "Phase 2 files": 1600,
            "Counts match": "yes" if len(block) == 1600 else "no",
        })
    write_sheet(wb, "Audio counts", [
        "Phase", "Set", "Condition", "Starred", "Genuine", "Fake", "Files scored",
        "Phase 2 files", "Counts match",
    ], count_rows)

    write_sheet(wb, "Clip results", [
        "Clip ID", "True label", "Attack", "Condition", "Level", "Starred", "LLM brain",
        "Local score", "Local route", "Fusion score", "System verdict", "Confidence",
        "Human review", "Correct", "Inconclusive", "Runtime ms", "Local provider",
    ], [{
        "Clip ID": row["clip_id"], "True label": row["true_label"], "Attack": row["attack"],
        "Condition": row["condition"], "Level": row["level_name"], "Starred": row["starred"],
        "LLM brain": row["llm_brain"], "Local score": row.get("local_score"),
        "Local route": row.get("local_route"), "Fusion score": row.get("fusion_score"),
        "System verdict": row["verdict"], "Confidence": row.get("confidence"),
        "Human review": row.get("human_review"), "Correct": row["correct"],
        "Inconclusive": row["inconclusive"], "Runtime ms": row.get("runtime_ms"),
        "Local provider": row.get("spectra_provider"),
    } for row in rows])

    write_sheet(wb, "Clean comparison", [
        "System", "Accuracy", "Precision", "Recall", "Specificity", "F1", "Macro-F1", "ROC-AUC",
        "PR-AUC", "EER", "Fake recall", "Genuine recall", "Coverage", "Inconclusive rate",
        "Strict accuracy", "Genuine called fake", "Fake missed", "Sample files",
    ], clean_records)

    three_way = []
    for level, condition, level_name, starred in LEVELS:
        block = subset(rows, level)
        for label in ("Genuine", "Fake"):
            part = [row for row in block if row["true_label"] == label]
            three_way.append({
                "Condition": condition, "Level": level_name, "True label": label,
                "Called Real": sum(row["verdict"] == "Real speech" for row in part),
                "Called Fake": sum(row["verdict"] == "Fake speech" for row in part),
                "Inconclusive": sum(row["verdict"] == "Inconclusive speech type" for row in part),
            })
    write_sheet(wb, "Three-way counts", [
        "Condition", "Level", "True label", "Called Real", "Called Fake", "Inconclusive",
    ], three_way)

    write_sheet(wb, "Damaged comparison", [
        "Condition", "Level", "Starred", "System", "Macro-F1", "FPR", "FNR", "ROC-AUC", "EER",
        "Macro-F1 drop", "Coverage", "Inconclusive rate", "Strict accuracy", "Sample files",
    ], damaged_records)

    write_sheet(wb, "Robustness rank", [
        "Rank", "System", "Mean damaged macro-F1", "Worst-case macro-F1", "Mean drop",
        "Maximum drop", "Mean coverage",
    ], starred_rank)
    write_sheet(wb, "All-level rank", [
        "Rank", "System", "Mean damaged macro-F1", "Worst-case macro-F1", "Mean drop",
        "Maximum drop", "Mean coverage",
    ], all_rank)

    agent_summary = []
    grouped = defaultdict(list)
    for row in rows:
        for agent in row.get("agents") or []:
            grouped[(agent["agent"], row["condition"])].append(agent)
    for (agent, condition), items in grouped.items():
        times = [item["time_ms"] for item in items if item.get("time_ms") is not None]
        agent_summary.append({
            "Agent": agent, "Condition": condition,
            "Completed": sum(item["status"] == "completed" for item in items),
            "Skipped": sum(item["status"] == "skipped" for item in items),
            "Error": sum(item["status"] == "error" for item in items),
            "Mean time ms": float(np.mean(times)) if times else None,
        })
    write_sheet(wb, "Agent summary", [
        "Agent", "Condition", "Completed", "Skipped", "Error", "Mean time ms",
    ], agent_summary)

    write_sheet(wb, "Quality", [
        "Clip ID", "Condition", "Level", "True label", "Active seconds", "Quiet fraction",
        "Clipping fraction", "Noise floor", "SNR proxy", "Bandwidth", "Decay tail", "Unreliable",
    ], [{
        "Clip ID": row["clip_id"], "Condition": row["condition"], "Level": row["level_name"],
        "True label": row["true_label"], "Active seconds": (row.get("quality") or {}).get("active_seconds"),
        "Quiet fraction": (row.get("quality") or {}).get("quiet_fraction"),
        "Clipping fraction": (row.get("quality") or {}).get("clipping_fraction"),
        "Noise floor": (row.get("quality") or {}).get("noise_floor_dbfs"),
        "SNR proxy": (row.get("quality") or {}).get("snr_proxy_db"),
        "Bandwidth": (row.get("quality") or {}).get("bandwidth_99_hz"),
        "Decay tail": (row.get("quality") or {}).get("median_tail_relative_db"),
        "Unreliable": (row.get("quality") or {}).get("unreliable"),
    } for row in rows])

    spectra_rows = []
    for level, condition, level_name, starred in LEVELS:
        block = subset(rows, level)
        y, scores = [], []
        for row in block:
            if row.get("spectra_score") is None:
                continue
            y.append(1 if row["true_label"] == "Fake" else 0)
            scores.append(float(row["spectra_score"]))
        spectra_rows.append({
            "Condition": condition, "Level": level_name,
            "Mean synthetic score": float(np.mean(scores)) if scores else None,
            "ROC-AUC": safe_auc(y, scores) if scores else None,
            "EER": eer(y, scores) if len(set(y)) == 2 else None,
            "Sample files": len(block),
        })
    write_sheet(wb, "Spectra", [
        "Condition", "Level", "Mean synthetic score", "ROC-AUC", "EER", "Sample files",
    ], spectra_rows)

    write_sheet(wb, "Fusion", [
        "Clip ID", "Condition", "Level", "Fusion score", "Verdict", "Confidence",
        "Contradiction text", "Human review",
    ], [{
        "Clip ID": row["clip_id"], "Condition": row["condition"], "Level": row["level_name"],
        "Fusion score": row.get("fusion_score"), "Verdict": row["verdict"],
        "Confidence": row.get("confidence"),
        "Contradiction text": " ".join(row.get("contradictions") or []),
        "Human review": row.get("human_review"),
    } for row in rows])

    miss_rows = []
    attacks = [f"A{n:02d}" for n in range(7, 20)]
    for level, condition, level_name, starred in LEVELS:
        block = [row for row in subset(rows, level) if row["true_label"] == "Fake"]
        ids = [row["clip_id"] for row in block]
        saved_level = detector_table(level)
        for name in DETECTORS:
            for attack in attacks:
                part = [saved_level[(name, clip_id)] for clip_id in ids
                        if saved_level[(name, clip_id)]["attack_id"] == attack]
                missed = sum(int(item["predicted_label"]) == 0 for item in part)
                miss_rows.append({
                    "Condition": condition, "Level": level_name, "System": name, "Attack": attack,
                    "Fake clips": len(part), "Fake missed": missed,
                    "Fake-miss rate": (missed / len(part)) if part else None,
                })
        for attack in attacks:
            part = [row for row in block if row["attack"] == attack]
            missed = sum(row["verdict"] != "Fake speech" for row in part)
            miss_rows.append({
                "Condition": condition, "Level": level_name, "System": LOCAL_NAME,
                "Attack": attack, "Fake clips": len(part), "Fake missed": missed,
                "Fake-miss rate": (missed / len(part)) if part else None,
            })
    write_sheet(wb, "Per-attack miss", [
        "Condition", "Level", "System", "Attack", "Fake clips", "Fake missed", "Fake-miss rate",
    ], miss_rows)

    runtime_rows = []
    for level, condition, level_name, starred in LEVELS:
        times = [row["runtime_ms"] / 1000 for row in subset(rows, level) if row.get("runtime_ms") is not None]
        runtime_rows.append({
            "Condition": condition, "Level": level_name,
            "Mean seconds": float(np.mean(times)) if times else None,
            "Median seconds": float(np.median(times)) if times else None,
            "95th percentile seconds": float(np.percentile(times, 95)) if times else None,
            "Sample files": len(times),
        })
    write_sheet(wb, "Runtime", [
        "Condition", "Level", "Mean seconds", "Median seconds", "95th percentile seconds", "Sample files",
    ], runtime_rows)

    WORKBOOK.parent.mkdir(parents=True, exist_ok=True)
    wb.save(WORKBOOK)
    wb.save(WORKBOOK_COPY)
    print(f"wrote {WORKBOOK}", flush=True)
    print(f"wrote {WORKBOOK_COPY}", flush=True)
    print("winner", winner, flush=True)
    print("starred rank", [(row["Rank"], row["System"], row["Mean damaged macro-F1"], row["Mean drop"]) for row in starred_rank], flush=True)


def main():
    load_env()
    mode = sys.argv[1] if len(sys.argv) > 1 else "scan"
    items = all_items(read_ids())
    print(f"items {len(items)}", flush=True)
    if mode == "workbook":
        rows = list(load_cache().values())
        if len(rows) != len(items):
            raise SystemExit(f"expected {len(items)} cached rows, found {len(rows)}")
        keyed = {(row["clip_id"], row["level"]): row for row in rows}
        build_workbook([keyed[(item["clip_id"], item["level"])] for item in items])
        return
    results = scan(items)
    if len(results) != len(items):
        raise SystemExit(f"expected {len(items)} results, found {len(results)}")
    if mode != "score":
        build_workbook(results)


if __name__ == "__main__":
    main()
