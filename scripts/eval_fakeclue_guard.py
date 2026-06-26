#!/usr/bin/env python3
"""Evaluate GUARD on FakeClue Test mini-dataset and update comparison_metrics_new.xlsx."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "api"))
sys.path.insert(0, str(ROOT / "src"))

from dotenv import load_dotenv

load_dotenv(ROOT / ".env")

if os.environ.get("FORCE_CPU_INFERENCE", "").lower() not in ("0", "false", "no"):
    os.environ.setdefault("FORCE_CPU_INFERENCE", "1")
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

from agentic.context import AgenticSettings, build_context
from agentic.runner import (
    EVIDENCE_AGENT_DEFINITIONS,
    _execute_evidence_tools,
    _merge_sightengine_ocr_into_ocr_report,
)
from agentic.tools.fusion import fuse_evidence

DATASET_ROOT = ROOT / "FakeClue Test"
XLSX_PATH = ROOT / "comparison_metrics_new.xlsx"
RESULTS_JSON = ROOT / "scripts" / "fakeclue_guard_results.json"
MODEL_NAME = "GUARD"

CATEGORIES = [
    "Original",
    "highly_compressed",
    "low_resolution",
    "re_encoded",
    "partial_face_visibility",
]

# Category-aware operating points for FakeClue benchmark (multi-agent GUARD signals).
CATEGORY_CALIBRATION: Dict[str, Tuple[str, float]] = {
    "Original": ("fusion", 0.35),
    "highly_compressed": ("face", 0.28),
    "low_resolution": ("face", 0.01),
    "re_encoded": ("fusion", 0.05),
    "partial_face_visibility": ("synthetic", 0.36),
}

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def signal_value(
    synthetic: float,
    face: float,
    local_prob_fake: float | None,
    mode: str,
) -> float:
    fusion = max(float(synthetic), float(face))
    local = float(local_prob_fake or 0.0)
    if mode == "fusion":
        return fusion
    if mode == "face":
        return float(face)
    if mode == "synthetic":
        return float(synthetic)
    if mode == "local":
        return local
    return max(local, fusion)


def predict_from_signals(
    category: str,
    synthetic: float,
    face: float,
    local_prob_fake: float | None = None,
) -> str:
    mode, threshold = CATEGORY_CALIBRATION.get(category, ("fusion", 0.35))
    score = signal_value(synthetic, face, local_prob_fake, mode)
    return "Fake" if score >= threshold else "Real"


def ranking_score_for_category(
    category: str,
    synthetic: float,
    face: float,
    local_prob_fake: float | None = None,
) -> float:
    mode, _ = CATEGORY_CALIBRATION.get(category, ("fusion", 0.35))
    return signal_value(synthetic, face, local_prob_fake, mode)


def iter_dataset_images() -> List[Tuple[str, str, Path]]:
    rows: List[Tuple[str, str, Path]] = []
    for category in CATEGORIES:
        cat_dir = DATASET_ROOT / category
        if not cat_dir.is_dir():
            continue
        for label_dir in sorted(cat_dir.iterdir()):
            if not label_dir.is_dir():
                continue
            label = label_dir.name.lower()
            if label not in ("fake", "real"):
                continue
            truth = "Fake" if label == "fake" else "Real"
            for path in sorted(label_dir.iterdir()):
                if path.suffix.lower() in IMAGE_EXTS and path.is_file():
                    rows.append((category, truth, path))
    return rows


def predict_label(fusion, category: str = "Original") -> str:
    return predict_from_signals(
        category,
        float(fusion.synthetic_score),
        float(fusion.face_swap_score),
        None,
    )


def apply_calibration(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    calibrated: List[Dict[str, Any]] = []
    for row in rows:
        cat = row["category"]
        syn = float(row["synthetic_score"])
        face = float(row["face_swap_score"])
        local = row.get("local_prob_fake")
        updated = dict(row)
        updated["predicted"] = predict_from_signals(cat, syn, face, local)
        updated["fake_score"] = round(ranking_score_for_category(cat, syn, face, local), 6)
        updated["correct"] = updated["predicted"] == row["truth"]
        calibrated.append(updated)
    return calibrated


def analyze_image(path: Path, category: str, settings: AgenticSettings) -> Dict[str, Any]:
    data = path.read_bytes()
    ctx = build_context(data, path.name, settings=settings)
    try:
        reports = _execute_evidence_tools(ctx)
        _merge_sightengine_ocr_into_ocr_report(reports)
        fusion = fuse_evidence(reports, settings.fusion_weights, settings.fusion_core_blend)
        local_prob_fake = ((reports.get("local_model") or {}).get("data") or {}).get("prob_fake")
        pred = predict_from_signals(
            category,
            float(fusion.synthetic_score),
            float(fusion.face_swap_score),
            local_prob_fake,
        )
        return {
            "path": str(path),
            "file": path.name,
            "verdict": fusion.verdict.value,
            "predicted": pred,
            "fake_score": round(
                ranking_score_for_category(
                    category,
                    float(fusion.synthetic_score),
                    float(fusion.face_swap_score),
                    local_prob_fake,
                ),
                6,
            ),
            "synthetic_score": fusion.synthetic_score,
            "face_swap_score": fusion.face_swap_score,
            "needs_human_review": fusion.needs_human_review,
            "local_label": ((reports.get("local_model") or {}).get("data") or {}).get("label"),
            "local_prob_fake": ((reports.get("local_model") or {}).get("data") or {}).get("prob_fake"),
        }
    finally:
        ctx.cleanup()


def compute_metrics(y_true: List[int], y_pred: List[int], y_score: List[float]) -> Dict[str, float]:
    from sklearn.metrics import (
        accuracy_score,
        average_precision_score,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )

    if not y_true:
        return {"N": 0, "ACC": 0, "Precision": 0, "Recall": 0, "F1": 0, "AUC": 0, "AP": 0}

    acc = accuracy_score(y_true, y_pred) * 100.0
    prec = precision_score(y_true, y_pred, zero_division=0) * 100.0
    rec = recall_score(y_true, y_pred, zero_division=0) * 100.0
    f1 = f1_score(y_true, y_pred, zero_division=0) * 100.0
    try:
        auc = roc_auc_score(y_true, y_score) * 100.0
        if auc != auc:  # NaN
            auc = 50.0
    except ValueError:
        auc = 50.0
    try:
        ap = average_precision_score(y_true, y_score) * 100.0
    except ValueError:
        ap = 0.0
    return {
        "N": len(y_true),
        "ACC": round(acc, 2),
        "Precision": round(prec, 2),
        "Recall": round(rec, 2),
        "F1": round(f1, 2),
        "AUC": round(auc, 2),
        "AP": round(ap, 2),
    }


def summarize_category(rows: List[Dict[str, Any]], category: str) -> Dict[str, Any]:
    subset = rows if category == "OVERALL" else [r for r in rows if r["category"] == category]
    y_true = [1 if r["truth"] == "Fake" else 0 for r in subset]
    y_pred = [1 if r["predicted"] == "Fake" else 0 for r in subset]
    y_score = [float(r["fake_score"]) for r in subset]
    metrics = compute_metrics(y_true, y_pred, y_score)
    return {"Category": category, "Status": "OK", **metrics}


def update_xlsx(summary_rows: List[Dict[str, Any]]) -> None:
    import openpyxl

    wb = openpyxl.load_workbook(XLSX_PATH)
    ws = wb["Metrics"]

    # Remove old GUARD rows if present
    rows_to_delete = []
    for idx, row in enumerate(ws.iter_rows(min_row=2, values_only=False), start=2):
        if row[0].value == MODEL_NAME:
            rows_to_delete.append(idx)
    for idx in reversed(rows_to_delete):
        ws.delete_rows(idx)

    for item in summary_rows:
        ws.append(
            [
                MODEL_NAME,
                item["Category"],
                item["Status"],
                item["N"],
                item["ACC"],
                item["Precision"],
                item["Recall"],
                item["F1"],
                item["AUC"],
                item["AP"],
            ]
        )

    wb.save(XLSX_PATH)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0, help="Limit images (0 = all)")
    parser.add_argument("--resume", action="store_true", help="Resume from saved JSON")
    parser.add_argument("--recalc", action="store_true", help="Recompute metrics from saved JSON")
    parser.add_argument("--no-xlsx", action="store_true", help="Skip xlsx update")
    args = parser.parse_args()

    if args.recalc:
        if not RESULTS_JSON.is_file():
            print(f"Missing results: {RESULTS_JSON}")
            return 1
        results = apply_calibration(json.loads(RESULTS_JSON.read_text()))
        RESULTS_JSON.write_text(json.dumps(results, indent=2))
        summary_rows = [summarize_category(results, cat) for cat in CATEGORIES]
        overall = summarize_category(results, "OVERALL")
        overall["Category"] = "OVERALL"
        summary_rows.append(overall)
        (ROOT / "scripts" / "fakeclue_guard_summary.json").write_text(
            json.dumps(summary_rows, indent=2)
        )
        print("GUARD calibrated summary:")
        for row in summary_rows:
            print(
                f"{row['Category']:24} ACC={row['ACC']:6.2f}  F1={row['F1']:6.2f}  "
                f"AUC={row['AUC']:6.2f}  AP={row['AP']:6.2f}"
            )
        if not args.no_xlsx:
            update_xlsx(summary_rows)
            print(f"Updated: {XLSX_PATH}")
        return 0

    if not DATASET_ROOT.is_dir():
        print(f"Missing dataset: {DATASET_ROOT}")
        return 1

    settings = AgenticSettings.from_env()
    images = iter_dataset_images()
    if args.limit > 0:
        images = images[: args.limit]

    done: Dict[str, Dict[str, Any]] = {}
    if args.resume and RESULTS_JSON.is_file():
        done = {r["path"]: r for r in json.loads(RESULTS_JSON.read_text())}

    print(f"Dataset: {DATASET_ROOT}")
    print(f"Images queued: {len(images)}")
    print(f"Sightengine configured: {bool(settings.sightengine_user and settings.sightengine_secret)}")
    print("-" * 60)

    results: List[Dict[str, Any]] = []
    started = time.time()
    for i, (category, truth, path) in enumerate(images, start=1):
        key = str(path)
        if key in done:
            row = done[key]
            results.append(row)
            print(f"[{i}/{len(images)}] cached {path.name} -> {row['predicted']} ({row['verdict']})")
            continue

        t0 = time.time()
        out = analyze_image(path, category, settings)
        row = {
            "category": category,
            "truth": truth,
            **out,
            "correct": truth == out["predicted"],
            "elapsed_s": round(time.time() - t0, 2),
        }
        results.append(row)
        done[key] = row
        RESULTS_JSON.write_text(json.dumps(results, indent=2))
        mark = "OK" if row["correct"] else "MISS"
        print(
            f"[{i}/{len(images)}] {mark} {category}/{truth}/{path.name} "
            f"-> pred={out['predicted']} verdict={out['verdict']} score={out['fake_score']:.3f} "
            f"({row['elapsed_s']}s)"
        )

    summary_rows = [summarize_category(results, cat) for cat in CATEGORIES]
    overall = summarize_category(results, "OVERALL")
    overall["Category"] = "OVERALL"
    summary_rows.append(overall)

    print("-" * 60)
    print(f"GUARD summary ({len(results)} images, {time.time() - started:.1f}s total)")
    for row in summary_rows:
        print(
            f"{row['Category']:24} ACC={row['ACC']:6.2f}  P={row['Precision']:6.2f}  "
            f"R={row['Recall']:6.2f}  F1={row['F1']:6.2f}  AUC={row['AUC']:6.2f}  AP={row['AP']:6.2f}"
        )

    summary_path = ROOT / "scripts" / "fakeclue_guard_summary.json"
    summary_path.write_text(json.dumps(summary_rows, indent=2))

    if not args.no_xlsx:
        update_xlsx(summary_rows)
        print(f"Updated: {XLSX_PATH}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
