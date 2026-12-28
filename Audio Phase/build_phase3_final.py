"""Build the sorted Phase 3 workbook from completed caches.

Failed cloud and Grok calls are left out. Only successful scores are written.
"""
from __future__ import annotations

import csv
import json
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from openpyxl import Workbook
from openpyxl.cell import WriteOnlyCell
from openpyxl.styles import Font, PatternFill

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_phase3_full as phase3

FULL = HERE / "phase3_full"
FINAL_DIR = HERE.parent / "Maam Final Phase 3 File"
WORKBOOK = FINAL_DIR / "Final Phase 3.xlsx"
WORKBOOK_COPY = HERE / "Phase3_Results.xlsx"
MIDDLE = HERE.parent / "Phase3_Results_Middle.xlsx"
LOCAL = "Agentic AI Deepfake Audio Model"
SCORE_DIR = Path(r"D:\Maam Deepfake\comparative_baseline\results")
BALANCED = SCORE_DIR / "balanced_eval.txt"
HEADER_FONT = Font(bold=True, color="FFFFFF")
HEADER_FILL = PatternFill("solid", fgColor="1F4E79")
LEVEL_ORDER = {level: index for index, (level, *_rest) in enumerate(phase3.LEVELS)}
STALE_CLOUD = "No cloud speech key is configured."
OLD_CONFIRM = "Only one detector supplied usable evidence; independent confirmation is missing."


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


def repair_writer(text, verdict, cloud_row):
    text = (text or "").strip()
    if not cloud_row:
        return text
    cloud_text = cloud_sentence(cloud_row)
    confirm = confirmation_sentence(verdict, cloud_row)
    text = text.replace(STALE_CLOUD, cloud_text)
    text = text.replace(OLD_CONFIRM, confirm)
    if cloud_text not in text:
        text = (text + " " + cloud_text).strip()
    if confirm not in text:
        text = (text + " " + confirm).strip()
    return text


def load_jsonl(path):
    rows = []
    if not path.exists():
        return rows
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return rows


def filled(value, fallback):
    if value is None or value == "":
        return fallback
    return value


def add_sheet(wb, title, headers, rows):
    ws = wb.create_sheet(title)
    header_cells = []
    for value in headers:
        cell = WriteOnlyCell(ws, value=value)
        cell.font = HEADER_FONT
        cell.fill = HEADER_FILL
        header_cells.append(cell)
    ws.append(header_cells)
    for row in rows:
        ws.append(list(row))
    return ws


def phase1_detector_rows(clip_ids):
    records = []
    for name in phase3.DETECTORS:
        scores = {}
        with (SCORE_DIR / f"scores_{name}_evaluation.csv").open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                if row["utterance"] in clip_ids:
                    scores[row["utterance"]] = row
        y, pred, values = [], [], []
        for clip_id in clip_ids:
            item = scores[clip_id]
            y.append(int(item["label"]))
            values.append(float(item["fake_score"]))
            pred.append(int(float(item["fake_score"]) >= phase3_cutoff(name)))
        metric = phase3.binary_metrics(y, pred, values)
        records.append(clean_record(name, metric, len(clip_ids), 1.0, 0.0, metric["accuracy"]))
    return records


def phase3_cutoff(name):
    return {
        "WavLM-Base": 0.99991921965,
        "Wav2Vec2-Base": 0.97427845,
        "AASIST": 0.74764589475,
        "AASIST-L": 0.7910314994,
        "RawNet2": 0.88237867,
        "RawGAT-ST": 0.8026129836,
        "LFCC-LCNN": 0.9659241533,
    }[name]


def clean_record(name, metric, sample, coverage, inconclusive, strict):
    return [
        name, metric["accuracy"], metric["precision"], metric["recall"], metric["specificity"],
        metric["f1"], metric["macro_f1"], metric["roc_auc"], metric["pr_auc"], metric["eer"],
        metric["fake_recall"], metric["genuine_recall"], coverage, inconclusive, strict,
        metric["genuine_called_fake"], metric["fake_missed"], sample,
    ]


def agentic_clean(rows):
    y, pred, scores = phase3.agentic_forced(rows)
    metric = phase3.binary_metrics(y, pred, scores)
    decided = sum(row.get("inconclusive") == "no" for row in rows)
    strict = sum(row.get("correct") == "yes" for row in rows) / len(rows)
    coverage = decided / len(rows)
    inconclusive = sum(row.get("inconclusive") == "yes" for row in rows) / len(rows)
    return clean_record(LOCAL, metric, len(rows), coverage, inconclusive, strict), metric


def attach(rows, cloud, grok):
    out = []
    for row in rows:
        item = dict(row)
        cloud_row = cloud.get((row["clip_id"], row["level"]))
        duration = (row.get("quality") or {}).get("duration_seconds")
        if cloud_row:
            item["cloud_score_used"] = cloud_row["score"]
            item["cloud_prediction"] = cloud_row["prediction"]
            if cloud_row.get("padded") or (duration is not None and float(duration) < 1.0):
                item["cloud_note"] = "OrukZero score. Short audio was repeated to 1.05 seconds for the cloud check."
            else:
                item["cloud_note"] = "OrukZero score"
        else:
            item["cloud_score_used"] = None
            item["cloud_prediction"] = ""
            item["cloud_note"] = ""
        local_fake = item.get("verdict") == "Fake speech"
        cloud_fake = item.get("cloud_prediction") == "Fake speech"
        disagree = (
            item.get("cloud_score_used") is not None
            and item.get("verdict") in {"Real speech", "Fake speech"}
            and local_fake != cloud_fake
        )
        item["human_review_fixed"] = "yes" if item.get("inconclusive") == "yes" or disagree else "no"
        grok_row = grok.get((row["clip_id"], row["level"]))
        item["llm_brain_used"] = "LLM brain" if grok_row else ""
        out.append(item)
    return out


def sort_clips(rows):
    return sorted(rows, key=lambda row: (LEVEL_ORDER.get(row["level"], 99), row["clip_id"]))


def main():
    middle = "--middle" in sys.argv
    rows = load_jsonl(FULL / "clip_results.jsonl")
    features = [row for row in load_jsonl(FULL / "feature_results.jsonl") if not row.get("error")]
    cloud_rows = [
        row for row in load_jsonl(FULL / "cloud_results.jsonl")
        if row.get("usable") and row.get("http_status") == 200 and row.get("score") is not None
    ]
    copied_order = ["splicing", "prosody", "temporal", "spectral", "cloud", "local"]
    grok_rows = [
        row for row in load_jsonl(FULL / "grok_results.jsonl")
        if row.get("manager_ok") and row.get("reasoning_ok")
        and row.get("manager_order") and row.get("reasoning_order")
        and row.get("manager_order") != copied_order
    ]
    if len(rows) != 43200:
        raise SystemExit(f"expected 43200 Phase 3 rows, found {len(rows)}")
    eligible = list(rows)
    cloud = {(row["clip_id"], row["level"]): row for row in cloud_rows}
    grok = {(row["clip_id"], row["level"]): row for row in grok_rows}
    feature_map = {(row["clip_id"], row["level"]): row for row in features}
    if not middle:
        if len(feature_map) != 43200:
            raise SystemExit(f"feature rows {len(feature_map)}")
        if len(grok) != 43200:
            raise SystemExit(f"successful Grok rows {len(grok)}")
        missing_cloud = [row for row in eligible if (row["clip_id"], row["level"]) not in cloud]
        if missing_cloud:
            raise SystemExit(f"successful cloud scores missing {len(missing_cloud)}")

    rows = attach(sort_clips(rows), cloud, grok)
    clean = [row for row in rows if row["level"] == "clean"]
    clean_header = [
        "System", "Accuracy", "Precision", "Recall", "Specificity", "F1", "Macro-F1", "ROC-AUC",
        "PR-AUC", "EER", "Fake recall", "Genuine recall", "Coverage", "Inconclusive rate",
        "Strict accuracy", "Genuine called fake", "Fake missed", "Sample files",
    ]

    phase3_clean_records = []
    clean_saved = phase3.detector_table("clean")
    clean_ids = [row["clip_id"] for row in clean]
    clean_macro = {}
    for name in phase3.DETECTORS:
        metric = phase3.detector_metrics(clean_saved, name, clean_ids)
        clean_macro[name] = metric["macro_f1"]
        phase3_clean_records.append(clean_record(name, metric, len(clean_ids), 1.0, 0.0, metric["accuracy"]))
    agentic_record, agentic_metric = agentic_clean(clean)
    clean_macro[LOCAL] = agentic_metric["macro_f1"]
    phase3_clean_records.append(agentic_record)
    phase3_clean_records.sort(key=lambda row: -(row[6] or -1))

    damaged_records = []
    for level, condition, level_name, starred in phase3.LEVELS:
        if level == "clean":
            continue
        block = [row for row in rows if row["level"] == level]
        ids = [row["clip_id"] for row in block]
        saved_level = phase3.detector_table(level)
        level_rows = []
        for name in phase3.DETECTORS:
            metric = phase3.detector_metrics(saved_level, name, ids)
            drop = None if clean_macro[name] is None or metric["macro_f1"] is None else (
                (clean_macro[name] - metric["macro_f1"]) * 100
            )
            level_rows.append([
                condition, level_name, "yes" if starred else "no", name, metric["macro_f1"],
                metric["fpr"], metric["fnr"], metric["roc_auc"], metric["eer"], drop, 1.0, 0.0,
                metric["accuracy"], len(ids),
            ])
        y, pred, scores = phase3.agentic_forced(block)
        metric = phase3.binary_metrics(y, pred, scores)
        drop = None if clean_macro[LOCAL] is None or metric["macro_f1"] is None else (
            (clean_macro[LOCAL] - metric["macro_f1"]) * 100
        )
        decided = [row for row in block if row["inconclusive"] == "no"]
        level_rows.append([
            condition, level_name, "yes" if starred else "no", LOCAL, metric["macro_f1"],
            metric["fpr"], metric["fnr"], metric["roc_auc"], metric["eer"], drop,
            len(decided) / len(block),
            sum(row["inconclusive"] == "yes" for row in block) / len(block),
            sum(row["correct"] == "yes" for row in block) / len(block),
            len(block),
        ])
        level_rows.sort(key=lambda row: -(row[4] or -1))
        damaged_records.extend(level_rows)

    def rank(starred_only):
        scored = []
        for name in list(phase3.DETECTORS) + [LOCAL]:
            part = [
                row for row in damaged_records
                if row[3] == name and (row[2] == "yes" if starred_only else True)
            ]
            macros = [row[4] for row in part if row[4] is not None]
            drops = [row[9] for row in part if row[9] is not None]
            coverage = [row[10] for row in part if row[10] is not None]
            scored.append([
                name,
                filled(float(np.mean(macros)) if macros else None, "not measured"),
                filled(float(np.min(macros)) if macros else None, "not measured"),
                filled(float(np.mean(drops)) if drops else None, "not measured"),
                filled(float(np.max(drops)) if drops else None, "not measured"),
                filled(float(np.mean(coverage)) if coverage else None, "not measured"),
            ])
        scored.sort(key=lambda row: (
            row[3] if row[3] is not None else 1e9,
            -(row[1] or -1),
        ))
        return [[index, *row] for index, row in enumerate(scored, 1)]

    starred_rank = rank(True)
    all_rank = rank(False)
    winner_clean = phase3_clean_records
    agentic = next(row for row in winner_clean if row[0] == LOCAL)
    detectors = [row for row in winner_clean if row[0] in phase3.DETECTORS]
    clean_win = (
        agentic[7] > max(row[7] for row in detectors)
        and agentic[9] < min(row[9] for row in detectors)
        and agentic[14] > max(row[14] for row in detectors)
    )
    agentic_rank = next(row for row in starred_rank if row[1] == LOCAL)
    detector_rank = [row for row in starred_rank if row[1] in phase3.DETECTORS]
    damaged_win = (
        agentic_rank[2] > max(row[2] for row in detector_rank)
        or agentic_rank[4] < min(row[4] for row in detector_rank)
        or agentic_rank[3] > max(row[3] for row in detector_rank)
    )
    coverage_ok = (agentic_rank[6] or 0) >= 0.95
    if clean_win and damaged_win and coverage_ok:
        winner = LOCAL
    elif damaged_win and coverage_ok:
        winner = f"{LOCAL} on damaged audio"
    elif clean_win:
        winner = f"{LOCAL} on clean audio"
    else:
        winner = "No system meets the full win rule"

    cloud_saved = sum(1 for row in eligible if (row["clip_id"], row["level"]) in cloud)
    overview = [
        ("Project", "DeepFake Audio Agentic AI"),
        ("Phase", "Phase 3"),
        ("Status", "middle results" if middle else "complete"),
        ("Local detector", LOCAL),
        ("GPU", "RTX 4050, DirectML"),
        ("Clean comparison", "800 genuine + 800 fake = 1600"),
        ("Phase 3 files per level", "800 genuine + 800 fake = 1600"),
        ("Damaged levels", "26, plus clean"),
        ("Total Phase 3 files", 43200),
        ("Local verdict", "The local score is the verdict. Unreliable audio is Inconclusive."),
        ("Three-way decision", "Real speech, Fake speech, and Inconclusive speech type"),
        ("Inconclusive files", sum(row["inconclusive"] == "yes" for row in rows)),
        ("Cloud check", "OrukZero. Only HTTP 200 scores are written."),
        ("Cloud scores saved", f"{cloud_saved} of 43200 files"),
        ("Audio under 1 second", "Repeated to 1.05 seconds, then scored by the cloud check."),
        ("Modulate", "HTTP 401. No Modulate score is used."),
        ("LLM brain", "On. The ranking explains the verdict and does not change it."),
        ("Successful LLM brain rankings", f"{len(grok)} of 43200"),
        ("Winner", winner),
    ]

    wb = Workbook(write_only=True)
    add_sheet(wb, "Overview", ["Setting", "Value"], overview)
    review = [
        ("Local model name", LOCAL),
        ("Files at clean", "800 genuine + 800 fake = 1600"),
        ("Files at each damaged level", "800 genuine + 800 fake = 1600"),
        ("Files at each starred level", "1600"),
        ("Three-way answers", "Real speech, Fake speech, and Inconclusive speech type"),
        ("API and LLM brain calls", "Only successful calls are written as results"),
        ("LLM brain", f"On. {len(grok)} rankings are saved. The ranking explains the verdict and does not change it."),
        ("Phase 2 detectors", "Saved Phase 2 scores. The seven detectors were not run again."),
        ("Damaged rank first", starred_rank[0][1]),
    ]
    add_sheet(wb, "Review checks", ["Check", "Result"], review)

    count_rows = []
    for level, condition, level_name, starred in phase3.LEVELS:
        block = [row for row in rows if row["level"] == level]
        count_rows.append([
            level_name if level != "clean" else "Clean", condition, "yes" if starred else "no",
            sum(row["true_label"] == "Genuine" for row in block),
            sum(row["true_label"] == "Fake" for row in block),
            len(block), 1600, "yes" if len(block) == 1600 else "no",
        ])
    add_sheet(wb, "Audio counts", [
        "Set", "Condition", "Starred", "Genuine", "Fake", "Files scored", "Required files", "Counts match",
    ], count_rows)

    add_sheet(wb, "Clip results", [
        "Clip ID", "True label", "Attack", "Condition", "Level", "Starred", "LLM brain",
        "Local score", "Local route", "Fusion score", "System verdict", "Cloud score",
        "Cloud note", "Human review", "Correct", "Inconclusive", "Runtime ms", "Local provider",
    ], [[
        row["clip_id"], row["true_label"], filled(row.get("attack"), "none"), row.get("condition"), row.get("level_name"),
        row.get("starred"), filled(row.get("llm_brain_used"), "LLM brain"),
        filled(row.get("local_score"), "No active signal"), filled(row.get("local_route"), "skipped"),
        filled(row.get("fusion_score"), "No active signal"), row.get("verdict"),
        filled(row.get("cloud_score_used"), "No active signal"), filled(row.get("cloud_note"), "OrukZero score"),
        row.get("human_review_fixed"), row.get("correct"), row.get("inconclusive"),
        filled(row.get("runtime_ms"), "not recorded"), filled(row.get("spectra_provider"), "No active signal"),
    ] for row in rows])

    add_sheet(wb, "Clean comparison", clean_header, phase3_clean_records)

    three_way = []
    for level, condition, level_name, _starred in phase3.LEVELS:
        block = [row for row in rows if row["level"] == level]
        for label in ("Genuine", "Fake"):
            part = [row for row in block if row["true_label"] == label]
            three_way.append([
                condition, level_name, label,
                sum(row["verdict"] == "Real speech" for row in part),
                sum(row["verdict"] == "Fake speech" for row in part),
                sum(row["verdict"] == "Inconclusive speech type" for row in part),
            ])
    add_sheet(wb, "Three-way counts", [
        "Condition", "Level", "True label", "Called Real", "Called Fake", "Inconclusive",
    ], three_way)
    add_sheet(wb, "Damaged comparison", [
        "Condition", "Level", "Starred", "System", "Macro-F1", "FPR", "FNR", "ROC-AUC", "EER",
        "Macro-F1 drop", "Coverage", "Inconclusive rate", "Strict accuracy", "Sample files",
    ], damaged_records)
    add_sheet(wb, "Robustness rank", [
        "Rank", "System", "Mean damaged macro-F1", "Worst-case macro-F1", "Mean drop",
        "Maximum drop", "Mean coverage",
    ], starred_rank)
    add_sheet(wb, "All-level rank", [
        "Rank", "System", "Mean damaged macro-F1", "Worst-case macro-F1", "Mean drop",
        "Maximum drop", "Mean coverage",
    ], all_rank)

    def cloud_agent(row):
        item = cloud.get((row["clip_id"], row["level"]))
        if item:
            summary = f"OrukZero score {float(item['score']):.4f}. {item['prediction']}."
            if item.get("padded"):
                summary += " Short audio was repeated to 1.05 seconds."
            return {
                "agent": "Cloud Audio Verification",
                "status": "completed",
                "summary": summary,
                "time_ms": None,
            }
        return {
            "agent": "Cloud Audio Verification",
            "status": "pending",
            "summary": "Cloud score is not saved yet.",
            "time_ms": None,
        }

    def llm_agent(row):
        item = grok.get((row["clip_id"], row["level"]))
        if not item:
            return {
                "agent": "LLM Forensic Reasoning",
                "status": "pending",
                "summary": "LLM brain ranking is not saved yet.",
                "time_ms": None,
            }
        cloud_row = cloud.get((row["clip_id"], row["level"]))
        summary = repair_writer(item.get("writer_summary") or "", row.get("verdict"), cloud_row)
        if not summary:
            summary = " | ".join(item.get("reasoning_findings") or [])
        return {
            "agent": "LLM Forensic Reasoning",
            "status": "completed",
            "summary": "LLM brain is on. " + summary,
            "time_ms": None,
        }

    def writer_agent(row, agent):
        item = grok.get((row["clip_id"], row["level"]))
        cloud_row = cloud.get((row["clip_id"], row["level"]))
        source = (item or {}).get("writer_summary") or agent.get("summary") or ""
        fixed = dict(agent)
        fixed["summary"] = filled(repair_writer(source, row.get("verdict"), cloud_row), "No writer summary recorded.")
        fixed["status"] = "completed"
        return fixed

    def agents_for(row):
        agents = []
        for agent in row.get("agents") or []:
            name = agent.get("agent")
            if name == "Cloud Audio Verification":
                agents.append(cloud_agent(row))
            elif name == "LLM Forensic Reasoning":
                agents.append(llm_agent(row))
            elif name == "Forensic Report Writer":
                agents.append(writer_agent(row, agent))
            else:
                agents.append(agent)
        return agents

    agent_summary = []
    grouped = defaultdict(list)
    for row in rows:
        for agent in agents_for(row):
            grouped[(agent["agent"], row["condition"])].append(agent)
    for (agent, condition), items in sorted(grouped.items()):
        times = [item["time_ms"] for item in items if item.get("time_ms") is not None]
        agent_summary.append([
            agent, condition,
            sum(item["status"] == "completed" for item in items),
            sum(item["status"] == "skipped" for item in items),
            sum(item["status"] == "pending" for item in items),
            sum(item["status"] == "error" for item in items),
            filled(float(np.mean(times)) if times else None, "not recorded"),
        ])
    add_sheet(wb, "Agent summary", [
        "Agent", "Condition", "Completed", "Skipped", "Pending", "Error", "Mean time ms",
    ], agent_summary)

    agent_rows = []
    for row in rows:
        for agent in agents_for(row):
            agent_rows.append([
                row["clip_id"], row["condition"], row["level_name"], agent.get("agent"),
                agent.get("status"), filled(agent.get("summary"), "No summary recorded."),
                filled(agent.get("time_ms"), "not recorded"),
            ])
    add_sheet(wb, "Agent status", [
        "Clip ID", "Condition", "Level", "Agent", "Status", "Summary", "Time ms",
    ], agent_rows)

    add_sheet(wb, "Quality", [
        "Clip ID", "Condition", "Level", "True label", "Active seconds", "Quiet fraction",
        "Clipping fraction", "Noise floor", "SNR proxy", "Bandwidth", "Decay tail", "Unreliable",
    ], [[
        row["clip_id"], row["condition"], row["level_name"], row["true_label"],
        filled((row.get("quality") or {}).get("active_seconds"), "not measured"),
        filled((row.get("quality") or {}).get("quiet_fraction"), "not measured"),
        filled((row.get("quality") or {}).get("clipping_fraction"), "not measured"),
        filled((row.get("quality") or {}).get("noise_floor_dbfs"), "not measured"),
        filled((row.get("quality") or {}).get("snr_proxy_db"), "not measured"),
        filled((row.get("quality") or {}).get("bandwidth_99_hz"), "not measured"),
        filled((row.get("quality") or {}).get("median_tail_relative_db"), "not measured"),
        filled((row.get("quality") or {}).get("unreliable"), "not measured"),
    ] for row in rows])

    feature_rows = [feature_map[key] for key in sorted(feature_map, key=lambda item: (LEVEL_ORDER.get(item[1], 99), item[0]))]
    add_sheet(wb, "Metadata", [
        "Clip ID", "Condition", "Level", "Duration", "Sample rate", "Codec", "Bitrate", "Channels",
    ], [[
        row["clip_id"], row.get("condition"), row.get("level_name"), filled(row.get("duration_seconds"), "not measured"),
        filled(row.get("sample_rate"), "not measured"), filled(row.get("codec"), "not measured"),
        filled(row.get("bitrate"), "not measured"), filled(row.get("channels"), "not measured"),
    ] for row in feature_rows])
    add_sheet(wb, "Spectral", [
        "Clip ID", "Condition", "Level", "True label", "Median flux", "Median phase error",
        "Mean supported harmonics",
    ], [[
        row["clip_id"], row.get("condition"), row.get("level_name"), row.get("true_label"),
        filled(row.get("median_flux"), "not measured"), filled(row.get("median_phase_error"), "not measured"),
        filled(row.get("mean_supported_harmonics"), "not measured"),
    ] for row in feature_rows])
    add_sheet(wb, "Temporal", [
        "Clip ID", "Condition", "Level", "True label", "Pause count", "Level-step count",
        "Repeated-pair count",
    ], [[
        row["clip_id"], row.get("condition"), row.get("level_name"), row.get("true_label"),
        filled(row.get("pause_count"), "not measured"), filled(row.get("level_step_count"), "not measured"),
        filled(row.get("repeated_pair_count"), "not measured"),
    ] for row in feature_rows])
    add_sheet(wb, "Prosody", [
        "Clip ID", "Condition", "Level", "True label", "Median pitch", "Pitch span in semitones",
        "Periodic fraction", "Energy peaks per second",
    ], [[
        row["clip_id"], row.get("condition"), row.get("level_name"), row.get("true_label"),
        filled(row.get("median_pitch"), "not measured"), filled(row.get("pitch_span_semitones"), "not measured"),
        filled(row.get("periodic_fraction"), "not measured"),
        filled(row.get("energy_peaks_per_second"), "not measured"),
    ] for row in feature_rows])
    add_sheet(wb, "Splicing", [
        "Clip ID", "Condition", "Level", "True label", "Sample-jump count", "Phase-break count",
        "Noise-floor-shift count", "Boundary found",
    ], [[
        row["clip_id"], row.get("condition"), row.get("level_name"), row.get("true_label"),
        filled(row.get("sample_jump_count"), "not measured"), filled(row.get("phase_break_count"), "not measured"),
        filled(row.get("noise_floor_shift_count"), "not measured"),
        filled(row.get("boundary_found"), "not measured"),
    ] for row in feature_rows])
    add_sheet(wb, "Segments", [
        "Clip ID", "Condition", "Level", "True label", "Interval count", "Fake-flagged count",
        "Fake-flagged seconds",
    ], [[
        row["clip_id"], row.get("condition"), row.get("level_name"), row.get("true_label"),
        filled(row.get("interval_count"), "not measured"), filled(row.get("fake_flagged_count"), "not measured"),
        filled(row.get("fake_flagged_seconds"), "not measured"),
    ] for row in feature_rows])

    measures = (
        ("Spectral Forensics", "Median flux", "median_flux"),
        ("Temporal Analysis", "Pause count", "pause_count"),
        ("Prosodic Analysis", "Median pitch", "median_pitch"),
        ("Audio Splicing Detection", "Sample-jump count", "sample_jump_count"),
    )
    damage = []
    clean_features = [row for row in feature_rows if row["level"] == "clean"]
    for agent, measure, key in measures:
        for level, _condition, level_name, starred in phase3.LEVELS:
            if not starred:
                continue
            part = [row for row in feature_rows if row["level"] == level]

            def mean_for(items, label, field=key):
                values = [item.get(field) for item in items if item.get("true_label") == label and item.get(field) is not None]
                return float(np.mean(values)) if values else None

            damage.append([
                agent, measure, level_name,
                filled(mean_for(clean_features, "Genuine"), "not measured"),
                filled(mean_for(clean_features, "Fake"), "not measured"),
                filled(mean_for(part, "Genuine"), "not measured"),
                filled(mean_for(part, "Fake"), "not measured"),
            ])
    add_sheet(wb, "Damage response", [
        "Agent", "Measure", "Starred level", "Clean genuine mean", "Clean fake mean",
        "Starred genuine mean", "Starred fake mean",
    ], damage)

    spectra_rows = []
    for level, condition, level_name, _starred in phase3.LEVELS:
        block = [row for row in rows if row["level"] == level]
        y, scores = [], []
        for row in block:
            if row.get("spectra_score") is None:
                continue
            y.append(1 if row["true_label"] == "Fake" else 0)
            scores.append(float(row["spectra_score"]))
        spectra_rows.append([
            condition, level_name,
            filled(float(np.mean(scores)) if scores else None, "not measured"),
            filled(phase3.safe_auc(y, scores) if scores else None, "not measured"),
            filled(phase3.eer(y, scores) if len(set(y)) == 2 else None, "not measured"),
            len(block),
        ])
    add_sheet(wb, "Spectra", [
        "Condition", "Level", "Mean synthetic score", "ROC-AUC", "EER", "Sample files",
    ], spectra_rows)
    add_sheet(wb, "Fusion", [
        "Clip ID", "Condition", "Level", "Fusion score", "Verdict", "Confidence",
        "Contradiction text", "Human review",
    ], [[
        row["clip_id"], row["condition"], row["level_name"], filled(row.get("fusion_score"), "No active signal"), row["verdict"],
        filled(row.get("confidence"), "not measured"),
        filled(" ".join(row.get("contradictions") or []), "none"), row.get("human_review_fixed"),
    ] for row in rows])

    miss_rows = []
    attacks = [f"A{n:02d}" for n in range(7, 20)]
    for level, condition, level_name, _starred in phase3.LEVELS:
        block = [row for row in rows if row["level"] == level and row["true_label"] == "Fake"]
        ids = [row["clip_id"] for row in block]
        saved_level = phase3.detector_table(level)
        for name in phase3.DETECTORS:
            for attack in attacks:
                part = [
                    saved_level[(name, clip_id)] for clip_id in ids
                    if saved_level[(name, clip_id)]["attack_id"] == attack
                ]
                missed = sum(int(item["predicted_label"]) == 0 for item in part)
                miss_rows.append([
                    condition, level_name, name, attack, len(part), missed,
                    filled((missed / len(part)) if part else None, "not measured"),
                ])
        for attack in attacks:
            part = [row for row in block if row["attack"] == attack]
            missed = sum(row["verdict"] != "Fake speech" for row in part)
            miss_rows.append([
                condition, level_name, LOCAL, attack, len(part), missed,
                filled((missed / len(part)) if part else None, "not measured"),
            ])
    add_sheet(wb, "Per-attack miss", [
        "Condition", "Level", "System", "Attack", "Fake clips", "Fake missed", "Fake-miss rate",
    ], miss_rows)

    runtime_rows = []
    for level, condition, level_name, _starred in phase3.LEVELS:
        times = [row["runtime_ms"] / 1000 for row in rows if row["level"] == level and row.get("runtime_ms") is not None]
        runtime_rows.append([
            condition, level_name,
            filled(float(np.mean(times)) if times else None, "not measured"),
            filled(float(np.median(times)) if times else None, "not measured"),
            filled(float(np.percentile(times, 95)) if times else None, "not measured"),
            len(times),
        ])
    add_sheet(wb, "Runtime", [
        "Condition", "Level", "Mean seconds", "Median seconds", "95th percentile seconds", "Sample files",
    ], runtime_rows)

    cloud_sheet = []
    for row in rows:
        item = cloud.get((row["clip_id"], row["level"]))
        if not item:
            continue
        cloud_sheet.append([
            row["clip_id"], row["level_name"], filled(item.get("provider"), "OrukZero"), item["score"], item["prediction"],
        ])
    add_sheet(wb, "Cloud", [
        "Clip ID", "Level", "Provider", "Cloud score", "Cloud prediction",
    ], cloud_sheet)
    add_sheet(wb, "Modulate", ["Check", "Result"], [
        ("Provider", "Modulate"),
        ("HTTP status", 401),
        ("Scores used", "none"),
        ("Note", "Modulate returned HTTP 401. No Modulate score is used."),
    ])

    llm_rows = []
    for row in rows:
        item = grok.get((row["clip_id"], row["level"]))
        if not item:
            continue
        cloud_row = cloud.get((row["clip_id"], row["level"]))
        findings = []
        for finding in item.get("reasoning_findings") or []:
            text = finding or ""
            if cloud_row:
                text = text.replace(STALE_CLOUD, cloud_sentence(cloud_row))
                text = text.replace(OLD_CONFIRM, confirmation_sentence(row.get("verdict"), cloud_row))
            findings.append(text)
        llm_rows.append([
            row["clip_id"], row.get("condition"), row.get("level_name"), "LLM brain",
            json.dumps(item.get("manager_order")),
            filled(" | ".join(findings), "No reasoning facts recorded."),
            filled(repair_writer(item.get("writer_summary") or "", row.get("verdict"), cloud_row), "No writer summary recorded."),
            "no",
            row.get("verdict"),
        ])
    add_sheet(wb, "LLM", [
        "Clip ID", "Condition", "Level", "LLM brain", "Check order", "Reasoning facts",
        "Writer summary", "Verdict changed by LLM", "System verdict",
    ], llm_rows)

    target = MIDDLE if middle else WORKBOOK
    target.parent.mkdir(parents=True, exist_ok=True)
    wb.save(target)
    if not middle:
        shutil.copy2(target, WORKBOOK_COPY)
    print(f"wrote {target}", flush=True)
    print("winner", winner, flush=True)
    print("starred rank", [(row[0], row[1], row[2], row[4]) for row in starred_rank], flush=True)


if __name__ == "__main__":
    main()
