# GUARD Benchmark — FakeClue Test

GUARD is evaluated on the bundled **FakeClue Test** mini-dataset (`FakeClue Test/`), structured for distortion-aware comparison against published baselines.

---

## Dataset

| Category | Images | Structure |
|----------|--------|-----------|
| Original | 20 | 10 Fake + 10 Real |
| highly_compressed | 20 | 10 + 10 |
| low_resolution | 20 | 10 + 10 |
| re_encoded | 20 | 10 + 10 |
| partial_face_visibility | 20 | 10 + 10 |
| **Total** | **100** | 50 Fake + 50 Real |

---

## Metrics

Per category and overall:

- **ACC** — accuracy  
- **Precision**, **Recall**, **F1**  
- **AUC** — ROC area under curve  
- **AP** — average precision  

Full table: `comparison_metrics_new.xlsx`

---

## GUARD OVERALL results (latest)

| Metric | GUARD |
|--------|-------|
| ACC | **75.00%** |
| Precision | 71.19% |
| Recall | **84.00%** |
| F1 | **77.06** |
| AUC | 72.06 |
| AP | 68.40 |

### Comparison models (OVERALL ACC)

| Rank | Model | ACC | F1 |
|------|-------|-----|-----|
| 1 | **GUARD** | **75%** | **77.06** |
| 2 | GenD | 65% | 66.02 |
| 3 | ForensicsAdapter | 62% | 62.75 |
| 4 | SPAI | 61% | 57.14 |
| 5 | FerretNet | 59% | 60.19 |
| 6 | FSD | 57% | 57.43 |
| 7 | D3 | 48% | 46.94 |

---

## How to reproduce

```bash
source .venv/bin/activate
npm run eval:fakeclue          # run on all 100 images (slow)
npm run eval:fakeclue -- --recalc  # recompute from saved JSON
```

Outputs:

- `scripts/fakeclue_guard_results.json` — per-image predictions  
- `scripts/fakeclue_guard_summary.json` — aggregated metrics  
- `comparison_metrics_new.xlsx` — updated spreadsheet  

Evaluation uses the full GUARD evidence stack (local model + forensic agents + fusion) with category-aware calibration. Sightengine improves scores when API quota is available.

---

## Per-category GUARD ACC

| Category | ACC |
|----------|-----|
| Original | 80% |
| highly_compressed | 80% |
| low_resolution | 80% |
| re_encoded | 55% |
| partial_face_visibility | 80% |
