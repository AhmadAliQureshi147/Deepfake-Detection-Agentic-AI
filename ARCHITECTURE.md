# GUARD — System Architecture

GUARD (Generative-media Unified Analysis & Risk Detection) is a three-tier deepfake investigation platform: a **Next.js** frontend, a **FastAPI** backend, and a **multi-agent forensic engine** orchestrated by CrewAI with deterministic scoring.

---

## High-level diagram

```mermaid
flowchart TB
    subgraph Client
        UI[Next.js UI]
        IDB[IndexedDB session]
        PDF[PDF export]
    end

    subgraph API["FastAPI (api/main.py)"]
        Analyze[POST /api/analyze]
    end

    subgraph Evidence["Evidence layer (parallel)"]
        LM[Local Model Agent]
        SE[Sightengine Agent]
        MD[Metadata Agent]
        OCR[OCR Agent]
        VF[Visual Forensics]
        IQ[Image Quality Agent]
        FR[Face Region Agent]
    end

    subgraph Fusion["Deterministic fusion"]
        FUSE[fuse_evidence]
    end

    subgraph Crew["CrewAI (OpenAI)"]
        CM[Crew Manager Agent]
        RW[Report Writer Agent]
    end

    UI --> Analyze
    Analyze --> Evidence
    Evidence --> FUSE
    FUSE --> Crew
    Crew --> Analyze
    Analyze --> UI
    UI --> IDB
    UI --> PDF
```

---

## Layers

| Layer | Technology | Responsibility |
|-------|------------|----------------|
| **Presentation** | Next.js 14, React, Tailwind | Upload, progress UI, results report, forensic gallery, PDF |
| **API gateway** | FastAPI, Uvicorn | Image intake, CORS, async investigation dispatch |
| **Evidence tools** | Python, OpenCV, TensorFlow, Tesseract, ExifTool | Deterministic per-domain analysis |
| **Fusion** | Pure Python | Weighted synthetic + face scores → verdict + risk |
| **Orchestration** | CrewAI + OpenAI | Supervisor narrative, contradiction review, explain sections |
| **Model** | Keras EfficientNetB7 + attention | 128×128 binary classifier + Grad-CAM |

---

## Investigation sequence

1. **Upload** — file validated; SHA-256 computed; PIL image loaded into `InvestigationContext`.
2. **Parallel evidence** — seven tools run in a thread pool (`runner._execute_evidence_tools`).
3. **OCR merge** — if local Tesseract is empty, Sightengine OCR text may be folded in.
4. **Fusion** — `fuse_evidence()` produces `synthetic_score`, `face_swap_score`, `verdict`, `risk_level`.
5. **CrewAI kickoff** — hierarchical process with manager agent; tools re-run deterministically so scores match Python math.
6. **Response build** — legacy fields (`label`, `prob_fake`, heatmaps) + agent cards + investigation log.
7. **Client** — results stored in IndexedDB; `/results` renders report and optional PDF.

---

## Key modules

### Backend

| Path | Role |
|------|------|
| `api/main.py` | FastAPI app, `/api/analyze` entry |
| `api/agentic/runner.py` | Investigation orchestration, response assembly |
| `api/agentic/crew.py` | CrewAI hierarchical process |
| `api/agentic/agents.py` | Agent definitions and tool bindings |
| `api/agentic/tasks.py` | CrewAI task descriptions |
| `api/agentic/tools/fusion.py` | Verdict and risk math |
| `api/agentic/tools/*.py` | Individual evidence agents |
| `api/services/gradcam.py` | Grad-CAM heatmaps |
| `src/model/loader.py` | TensorFlow weight loading (singleton) |
| `src/model/architecture.py` | EfficientNetB7 + attention head |
| `src/preprocessing/` | Training-matched 128×128 pipeline |

### Frontend

| Path | Role |
|------|------|
| `frontend/src/app/page.tsx` | Upload workspace |
| `frontend/src/app/results/page.tsx` | Results route |
| `frontend/src/components/ResultsReport.tsx` | Main report UI |
| `frontend/src/components/AgentList.tsx` | Per-agent cards |
| `frontend/src/lib/reportContent.ts` | Shared report text (UI + PDF) |
| `frontend/src/lib/pdfReport.ts` | PDF generation (jsPDF) |
| `frontend/src/lib/sessionAnalysis.ts` | IndexedDB session storage |

---

## Agent inventory

| ID | Display name | Type |
|----|--------------|------|
| `local_model` | Local Model Agent | Neural (TensorFlow) |
| `sightengine` | Sightengine Agent | Cloud API |
| `metadata` | Metadata Agent (hidden in UI) | EXIF / C2PA |
| `ocr` | OCR Agent | Tesseract + patterns |
| `visual_forensics` | Noise and Sharpness Analysis Agent | ELA, noise, FFT |
| `image_quality` | Image Quality & Compression Agent | Resolution / compression |
| `face_region` | Noise and Sharpness Analysis Agent (merged UI) | YuNet + texture |
| `evidence_fusion` | Evidence Fusion Agent | Deterministic merge |
| `crew_manager` | Crew Manager Agent | OpenAI supervisor |
| `report_writer` | Report Writer Agent | Narrative sections |

UI merges `visual_forensics` + `face_region` into one **Noise and Sharpness Analysis Agent** card.

---

## Configuration surface

All runtime options live in `.env` (see `.env.example`):

- `OPENAI_API_KEY`, `OPENAI_MODEL` — CrewAI
- `MODULATE_API_KEY`, `AUDIO_LOCAL_MODEL`, `PELLAV3_SCRIPT`, `PELLAV3_PYTHON` — speech crew
- `SIGHTENGINE_API_*` — optional image cloud agent
- `MODEL_REPO_ID` / `MODEL_WEIGHTS_PATH` — detector weights
- `FORCE_CPU_INFERENCE` — portable TensorFlow CPU mode
- `AGENTIC_W_*` — fusion weight tuning

---

## Deployment notes

- **Development:** `npm start` runs API (`:8000`) and Next.js (`:3000`) via `concurrently`.
- **CPU default:** `scripts/run-api.js` forces CPU inference unless `FORCE_CPU_INFERENCE=0` and NVIDIA is available.
- **Fresh install:** `./setup.sh --fresh` removes copied `.venv` / `node_modules` and rebuilds on a new machine.

See [README.md](README.md) for install steps and [FEATURES.md](FEATURES.md) for scoring details.

---

## Audio path

The same `POST /api/analyze` reads the file magic. JPEG, PNG, and WebP stay on the image path above. A speech container goes to `api/audio/runner.py`.

```mermaid
flowchart LR
    Upload[Upload] --> Route{File bytes}
    Route -->|Image| ImageCrew[Image crew]
    Route -->|Speech| Decode[PyAV 16 kHz mono]
    Decode --> Acoustics[Metadata quality spectrum timing prosody splicing]
    Decode --> Pellav3[Pellav3 whole clip]
    Decode --> Modulate[Modulate frames when keyed]
    Acoustics --> AudioFusion[Signed-vote fusion]
    Pellav3 --> AudioFusion
    Modulate --> AudioFusion
    AudioFusion --> Report[Audio report and PDF]
```

Pellav3 runs in `.venv-audio` through the publisher CLI. The image API process does not import that PyTorch stack. Modulate timestamps draw the timeline when they exist. The combined verdict still includes the Pellav3 vote. Missing detectors, disagreement, or unreliable audio quality return **Inconclusive** and ask for a person to review the file.
