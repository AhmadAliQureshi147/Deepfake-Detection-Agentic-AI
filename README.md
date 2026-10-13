# GUARD — Deepfake Detection with Agentic AI

**GUARD** (Generative-media Unified Analysis & Risk Detection) is a full-stack image deepfake detection system that combines an on-device neural detector, deterministic forensic agents, optional cloud APIs, and a CrewAI supervisor into one auditable investigation report.

**Repository:** [github.com/AhmadAliQureshi147/Deepfake-Detection-Agentic-AI](https://github.com/AhmadAliQureshi147/Deepfake-Detection-Agentic-AI)

---

## Table of contents

1. [Highlights](#highlights)
2. [Architecture](#architecture)
3. [Project structure](#project-structure)
4. [Requirements](#requirements)
5. [Setup — Linux (Ubuntu)](#setup--linux-ubuntu)
6. [Setup — Windows](#setup--windows)
7. [Configure API keys](#configure-api-keys)
8. [Run the project](#run-the-project)
9. [Model weights](#model-weights)
10. [API endpoints](#api-endpoints)
11. [Benchmark](#benchmark)
12. [Documentation](#documentation)

---

## Highlights

- **Multi-agent pipeline** — local TensorFlow model, metadata, OCR, visual forensics, face analysis, image quality, Sightengine, and deterministic evidence fusion
- **Crew Manager Agent** — OpenAI-powered supervisor coordinates specialists and produces a final narrative verdict
- **Rich forensic report** — verdict, confidence, agent cards, heatmaps, ELA/noise maps, face overlays, and PDF export
- **Portable deployment** — Linux + Windows setup scripts; CPU inference by default
- **Benchmarked** — FakeClue mini-dataset results in `comparison_metrics_new.xlsx` (see [BENCHMARK.md](BENCHMARK.md))

---

## Architecture

```
┌─────────────────┐     ┌──────────────────┐     ┌─────────────────────────────┐
│  Next.js UI     │────▶│  FastAPI         │────▶│  Evidence agents (parallel) │
│  :3000          │     │  :8000           │     │  local / Sightengine / EXIF │
│  upload/report  │◀────│  POST /api/analyze│     │  OCR / visual / face / quality│
│  PDF export     │     │                  │     └──────────────┬──────────────┘
└─────────────────┘     └──────────────────┘                    │
                                                          ┌─────▼─────┐
                                                          │  Fusion   │
                                                          │ (verdict) │
                                                          └─────┬─────┘
                                                          ┌─────▼─────┐
                                                          │  CrewAI   │
                                                          │  manager  │
                                                          └───────────┘
```

| Layer | Technology | Role |
|-------|------------|------|
| Frontend | Next.js 14, React, Tailwind | Upload UI, results report, forensic gallery, PDF |
| API | FastAPI, Uvicorn | Image intake, async investigation |
| Evidence | Python, TensorFlow, OpenCV, Tesseract, ExifTool | Deterministic forensic checks |
| Fusion | Pure Python | Weighted scores → verdict + risk |
| Orchestration | CrewAI + OpenAI | Supervisor narrative + explain sections |
| Model | EfficientNetB7 + attention | 128×128 Fake/Real classifier + Grad-CAM |

**Investigation flow**

1. Upload image → SHA-256 + working copy  
2. Seven evidence tools run in parallel  
3. `fuse_evidence()` computes synthetic + face scores and verdict  
4. CrewAI manager writes supervision narrative (OpenAI)  
5. UI shows report; optional PDF download  

Full design: **[ARCHITECTURE.md](ARCHITECTURE.md)**  
Agent scoring details: **[FEATURES.md](FEATURES.md)**

---

## Project structure

```text
Deepfake-Detection-Agentic-AI/
├── README.md                 # This file — setup & overview
├── ARCHITECTURE.md           # System design & module map
├── FEATURES.md               # Agents, fusion math, config
├── BENCHMARK.md              # FakeClue evaluation results
├── .env / .env.example       # API keys & runtime settings
├── setup.sh                  # Linux one-shot installer
├── setup.bat                 # Windows one-shot installer
├── start.sh                  # Linux start helper
├── package.json              # npm start → API + frontend
├── requirements.txt          # Points to api/requirements.txt
│
├── api/                      # FastAPI backend
│   ├── main.py               # POST /api/analyze, health, meta
│   ├── requirements.txt      # Python dependencies
│   ├── services/             # Grad-CAM, calibration
│   └── agentic/
│       ├── runner.py         # Investigation orchestration
│       ├── crew.py           # CrewAI hierarchical process
│       ├── agents.py         # Agent definitions
│       ├── tasks.py          # CrewAI tasks
│       ├── context.py        # Settings & fusion weights
│       ├── schemas.py        # Response models
│       └── tools/            # Evidence agents + fusion
│           ├── local_model.py
│           ├── sightengine.py
│           ├── metadata.py
│           ├── ocr_string.py
│           ├── visual_forensics.py
│           ├── image_quality.py
│           ├── face_region.py
│           └── fusion.py
│
├── frontend/                 # Next.js web UI
│   ├── src/app/              # Pages (/, /results)
│   ├── src/components/       # Upload, report, agent cards
│   └── src/lib/              # PDF, session, shared report text
│
├── src/                      # Shared ML / preprocessing
│   ├── model/                # EfficientNetB7 architecture + loader
│   └── preprocessing/        # 128×128 training-matched pipeline
│
├── models/
│   ├── best_model_effatt.h5  # Detector weights (~744 MB, Git LFS)
│   └── face_detection_yunet_2023mar.onnx
│
├── scripts/                  # Install, verify, benchmark
│   ├── install-analysis-deps-ubuntu.sh
│   ├── install-node-ubuntu.sh
│   ├── verify-local-model.py
│   ├── eval_fakeclue_guard.py
│   └── make-portable-zip.py
│
├── FakeClue Test/            # Mini benchmark (100 images)
└── comparison_metrics_new.xlsx
```

---

## Requirements

| | Linux (Ubuntu 22.04+) | Windows 10/11 |
|--|----------------------|---------------|
| Python | 3.10 – 3.12 | 3.10 – 3.12 (64-bit from [python.org](https://www.python.org)) |
| Node.js | 18+ | 18+ from [nodejs.org](https://nodejs.org) |
| Git + Git LFS | `apt install git git-lfs` | [Git for Windows](https://git-scm.com) + [Git LFS](https://git-lfs.com) |
| System tools | exiftool, tesseract, ImageMagick (via `setup.sh`) | Optional: install ExifTool / Tesseract for full metadata+OCR |
| OpenAI API key | Required for full agentic analyze | Same |
| Sightengine | Optional | Optional |
| Disk | ~5–8 GB free (deps + model) | Same |

---

## Setup — Linux (Ubuntu)

```bash
# 1) Install Git LFS (one time)
sudo apt-get update
sudo apt-get install -y git-lfs
git lfs install

# 2) Clone (pulls code + model weights)
git clone https://github.com/AhmadAliQureshi147/Deepfake-Detection-Agentic-AI.git
cd Deepfake-Detection-Agentic-AI

# If model is missing (cloned without LFS):
# git lfs pull

# 3) Fix scripts & install everything
sed -i 's/\r$//' setup.sh start.sh scripts/*.sh
chmod +x setup.sh start.sh scripts/*.sh
./setup.sh --fresh
```

`setup.sh` installs system packages (exiftool, tesseract, ImageMagick, Node if needed), creates `.venv`, and installs npm + Python packages.

Then [configure API keys](#configure-api-keys) and [run](#run-the-project).

---

## Setup — Windows

### 1) Install prerequisites

1. **Python 3.10 or 3.11 (64-bit)** — https://www.python.org/downloads/  
   - Check **“Add python.exe to PATH”** during install  
2. **Node.js 18+ LTS** — https://nodejs.org  
3. **Git for Windows** — https://git-scm.com/download/win  
4. **Git LFS** — https://git-lfs.com (or `git lfs install` after Git is installed)

Optional (for full forensic agents):

- [ExifTool](https://exiftool.org/)  
- [Tesseract OCR](https://github.com/UB-Mannheim/tesseract/wiki)  
- Add their install folders to PATH  

### 2) Clone the repo

Open **Command Prompt** or **PowerShell**:

```bat
git lfs install
git clone https://github.com/AhmadAliQureshi147/Deepfake-Detection-Agentic-AI.git
cd Deepfake-Detection-Agentic-AI
git lfs pull
```

### 3) Run Windows setup

```bat
setup.bat
```

This will:

- install root + frontend npm packages  
- create `.venv` and install Python deps from `api\requirements.txt`  
- create `.env` from `.env.example` if missing  

Then [configure API keys](#configure-api-keys) and [run](#run-the-project).

> **Note:** On Windows, TensorFlow runs on **CPU** by default (`FORCE_CPU_INFERENCE=1`). First `pip install` can take several minutes.

---

## Configure API keys

Edit the `.env` file in the project root (already present in this private repo, or created from `.env.example`):

```env
OPENAI_API_KEY=your_openai_key_here
FORCE_CPU_INFERENCE=1
OPENAI_MODEL=gpt-4o-mini

# Optional
SIGHTENGINE_API_USER=your_user
SIGHTENGINE_API_SECRET=your_secret

# Model (usually already in models/)
MODEL_REPO_ID=CemRoot/deepfake-detection-model
MODEL_FILENAME=best_model_effatt.h5
```

| Variable | Required | Purpose |
|----------|----------|---------|
| `OPENAI_API_KEY` | Yes | CrewAI manager + report writer |
| `FORCE_CPU_INFERENCE` | Recommended | Avoids CUDA errors on most PCs |
| `SIGHTENGINE_*` | No | Online AI / deepfake second opinion |
| `MODEL_REPO_ID` | Fallback | Auto-download weights if `.h5` missing |

---

## Run the project

**Linux / Windows (same command):**

```bash
npm start
```

This starts:

- API → http://127.0.0.1:8000  
- Web UI → http://127.0.0.1:3000  

Open the UI, upload a **JPG or PNG**, click **Analyze**.

Typical full run: **4–7 minutes** on CPU.

### Stop

Press `Ctrl+C` in the terminal.

### Quick model check (optional)

```bash
# Linux
source .venv/bin/activate
python scripts/verify-local-model.py path/to/test.jpg

# Windows
.venv\Scripts\activate
python scripts\verify-local-model.py path\to\test.jpg
```

---

## Model weights

| File | Size | Purpose |
|------|------|---------|
| `models/best_model_effatt.h5` | ~744 MB (Git LFS) | Main deepfake detector |
| `models/face_detection_yunet_2023mar.onnx` | ~228 KB | Face region analysis |

If the `.h5` is missing after clone:

```bash
git lfs pull
```

Or let `setup.sh` download it via Hugging Face (`MODEL_REPO_ID` in `.env`).

---

## API endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | API + model load status |
| `/api/meta` | GET | Model metadata |
| `/api/analyze` | POST | Full agentic investigation (multipart image) |

---

## Benchmark

Evaluate GUARD on the bundled FakeClue Test set:

```bash
# Linux
source .venv/bin/activate
npm run eval:fakeclue

# Windows
.venv\Scripts\activate
npm run eval:fakeclue
```

Results: `comparison_metrics_new.xlsx` and [BENCHMARK.md](BENCHMARK.md).

---

## Documentation

| File | Contents |
|------|----------|
| [ARCHITECTURE.md](ARCHITECTURE.md) | Layers, data flow, key modules |
| [FEATURES.md](FEATURES.md) | Agents, fusion weights, verdict rules |
| [BENCHMARK.md](BENCHMARK.md) | FakeClue metrics & ranking |
| [.env.example](.env.example) | Full config reference |

---

## License

Private research / academic use. Keep the repository private. Contact the owner for redistribution terms.

---

## Author

**Ahmad Ali Qureshi** — [AhmadAliQureshi147](https://github.com/AhmadAliQureshi147)
