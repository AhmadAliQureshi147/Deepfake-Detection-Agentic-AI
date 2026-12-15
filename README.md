# GUARD — Deepfake Detection with Agentic AI

**GUARD** (Generative-media Unified Analysis & Risk Detection) screens a photograph or a speech recording from one upload page. The file bytes choose the image crew or the audio crew. Video is rejected.

## Image and audio together

One upload page accepts a JPG/PNG or a speech recording. `POST /api/analyze` checks the file bytes and runs the image crew or the 13-role audio crew. Video is rejected.

Audio accepts WAV, MP3, FLAC, Ogg/Opus, M4A, AAC, and audio-only WebM, up to 15 MiB and 0.1–300 seconds. The report has an audio player, clickable timestamps, waveform, spectrogram, pitch and energy charts, and a PDF. The browser keeps that run in IndexedDB until you start another one.

| Check | What it uses | Required key |
|---|---|---|
| Image local detector | `models/best_model_effatt.h5` | None |
| Image cloud check | Sightengine | `SIGHTENGINE_API_USER` and `SIGHTENGINE_API_SECRET` |
| Image and audio explanations | CrewAI with OpenAI `gpt-4o-mini` | `OPENAI_API_KEY` |
| Audio local detector | Pellav3, separate `.venv-audio` | Hugging Face access token while downloading |
| Audio cloud check | [Modulate Velma batch API](https://docs.modulate.ai/get-started/synthetic-voice-detection) | `MODULATE_API_KEY` |

Pellav3 is the local audio model for this project: 1.54B parameters, 16 kHz, published results include 0.55% EER on ASVspoof 2021 DF and 1.00% EER on In-the-Wild. Those figures are the publisher's benchmark, not a measurement from this repository. Modulate is the cloud audio check because its published Speech Deepfake Arena result is 1.1% average EER, and it returns timestamped synthetic / non-synthetic frames. Neither number is a guarantee on a new recording.

The tested development target is a Windows laptop with a Ryzen 5, 16 GB RAM, and an RTX 4050 6 GB. `run.bat` installs the CUDA 12.4 PyTorch build for that GPU. Pellav3 is about 6.2 GB in FP32, so the 4050 should be treated as a trial: if it runs out of VRAM, the separate audio environment can still run it on the CPU, more slowly. Keep at least 20 GB free before the first Windows run. The image API stays on CPU unless you set `FORCE_CPU_INFERENCE=0` and NVIDIA drivers are installed.

Put secrets only in the gitignored `.env`:

```env
OPENAI_API_KEY=your_openai_key
OPENAI_MODEL=gpt-4o-mini
MODULATE_API_KEY=your_modulate_key
HF_TOKEN=your_huggingface_token
AUDIO_LOCAL_MODEL=pellav3
```

Accept the Pellav3 terms at https://huggingface.co/Sadanie/pellav3-audio-deepfake-detector before the token can download it. `run.bat` writes `PELLAV3_SCRIPT` and `PELLAV3_PYTHON`. Do not commit `.env`.

## Recorded speech on Linux

Review the publisher's terms and request access. Allow space for 6.2 GB of weights plus PyTorch. Install `ffmpeg` on PATH. Use a separate Python environment:

```bash
python3 -m venv "$HOME/pella-venv"
source "$HOME/pella-venv/bin/activate"
python -m pip install torch torchaudio
python -m pip install -r api/audio/requirements-local.txt
huggingface-cli login
huggingface-cli download Sadanie/pellav3-audio-deepfake-detector pellav3_infer.py --local-dir "$HOME/guard-models"
# Review the downloaded script before running it. Prime its model cache once:
python "$HOME/guard-models/pellav3_infer.py" /path/to/test-speech.wav
deactivate
```

Set `PELLAV3_SCRIPT` and `PELLAV3_PYTHON` in `.env` to the absolute paths of the trusted script
and its Python executable. Restart the API under the same user. GUARD runs the CLI once per
recording in Hugging Face offline mode and expects one `p_fake=...` or `p_fake: ...` score.
Missing or ambiguous scores fail closed. The local result covers the entire clip. When available,
the cloud detector supplies the timestamped timeline, separate from the combined verdict.
For the previous detector, select `AUDIO_LOCAL_MODEL=spectra`, install `onnxruntime` in the API
environment and point `SPECTRA_ONNX_PATH` to [spectra-aasist3.onnx](https://huggingface.co/lab260/Spectra-AASIST3).
Setting `MODULATE_API_KEY` enables sending original recordings to the external verification provider.
Only enable it for recordings you have permission to share. `OPENAI_API_KEY` enables optional
CrewAI prioritization of checks and explanations using derived findings, not the raw recording.
Without these keys, local analysis and deterministic reporting still run.

The screening policy averages overlapping signed votes within each detector, then gives cloud
votes 1.25 times the local weight. A margin below 0.7 in magnitude, disagreement, mixed speech
labels, unreliable quality or missing usable detections give **Inconclusive**. Single-detector
results require review. These are unvalidated policy defaults; scores are not calibrated probabilities.
The acoustic checks provide review cues, not proof of edits, identity or speech synthesis.
Use speech recordings, not music. The image benchmark does not measure audio accuracy.

Offline tests (with `httpx` installed): `python -m unittest api.audio.test_runner api.audio.test_detectors test_acoustics`.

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

- **One upload** — JPG or PNG runs the image crew; WAV, MP3, FLAC, Ogg/Opus, M4A, AAC, or audio-only WebM runs the 13-role audio crew
- **Image crew** — EfficientNetB7, metadata, OCR, visual forensics, face analysis, image quality, optional Sightengine, then deterministic fusion
- **Audio crew** — Pellav3, optional Modulate timestamps, metadata, acoustic quality, spectrum, timing, prosody, segments, and splicing cues, then deterministic fusion
- **Written report** — CrewAI with `gpt-4o-mini` explains the checks. Fusion owns the verdict. Each report exports to PDF
- **Windows** — `run.bat` installs both environments and both detectors
- **Image benchmark** — FakeClue mini-dataset results in `comparison_metrics_new.xlsx` (see [BENCHMARK.md](BENCHMARK.md)). That set does not measure audio accuracy

---

## Architecture

```
┌─────────────────┐     ┌──────────────────┐
│  Next.js UI     │────▶│  FastAPI :8000   │
│  :3000          │     │  POST /api/analyze│
│  image or audio │◀────│  route by bytes  │
└─────────────────┘     └────────┬─────────┘
                                 │
              ┌──────────────────┴──────────────────┐
              ▼                                     ▼
   Image crew (7 checks)                 Audio crew (13 roles)
   EfficientNetB7 + forensics            Pellav3 + Modulate + acoustics
              │                                     │
              ▼                                     ▼
        fuse_evidence()                    signed-vote fusion
              └──────────────────┬──────────────────┘
                                 ▼
                    CrewAI narrative when OpenAI is set
                                 ▼
                         report + PDF
```

| Layer | Technology | Role |
|-------|------------|------|
| Frontend | Next.js 14, React, Tailwind | One upload, image report or audio report, PDF |
| API | FastAPI, Uvicorn | Routes JPEG/PNG to the image crew and speech files to the audio crew |
| Image evidence | TensorFlow, OpenCV, Tesseract, ExifTool | Seven deterministic checks |
| Audio evidence | PyAV, Pellav3 CLI, Modulate, NumPy | Thirteen roles; acoustics never decide authenticity alone |
| Fusion | Pure Python | Each crew has its own verdict math |
| Narrative | CrewAI + OpenAI | Explains findings. It does not replace fusion |
| Image model | EfficientNetB7 + attention | 128×128 Fake/Real classifier + Grad-CAM |
| Audio model | Pellav3 in `.venv-audio` | Whole-clip `p_fake`; cloud frames supply the timeline |

**Image flow:** SHA-256, seven tools in parallel, `fuse_evidence()`, then the CrewAI narrative.

**Audio flow:** decode to 16 kHz mono, acoustic and detector checks, signed-vote fusion, then an optional CrewAI explanation. Pellav3 covers the whole clip. When Modulate returns frames, the timeline uses those frames.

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
├── run.bat                   # Windows setup and start for image + audio
├── start.sh                  # Linux start helper
├── package.json              # npm start → API + frontend
├── requirements.txt          # Points to api/requirements.txt
│
├── api/                      # FastAPI backend
│   ├── main.py               # POST /api/analyze routes image or audio
│   ├── requirements.txt      # Image API dependencies, including PyAV
│   ├── audio/                # Speech intake, 13 roles, fusion, Pellav3 CLI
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
│   ├── src/components/       # Upload, image report, AudioReport
│   └── src/lib/              # PDF, session, image and audio report text
│
├── src/                      # Shared ML / preprocessing
│   ├── model/                # EfficientNetB7 architecture + loader
│   └── preprocessing/        # 128×128 training-matched pipeline
│
├── models/
│   ├── best_model_effatt.h5  # Image detector (~744 MB, Git LFS)
│   ├── face_detection_yunet_2023mar.onnx
│   └── audio/                # Pellav3 files from run.bat (not committed)
│
├── scripts/                  # Install, verify, benchmark, Windows model download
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
| Disk | ~8 GB for the image stack | ~20 GB when Pellav3 and both environments are included |
| Audio extras | `ffmpeg` | `ffmpeg` on PATH, plus an NVIDIA driver for the RTX 4050 |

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

`setup.sh` installs the image stack: system packages, `.venv`, and npm packages. Speech screening also needs `ffmpeg` and the separate Pellav3 environment in [Recorded speech on Linux](#recorded-speech-on-linux).

Then [configure API keys](#configure-api-keys) and [run](#run-the-project).

---

## Setup — Windows

Double-click **`run.bat`**. It is the only Windows setup-and-start file. It installs Node packages, the image API environment, the CUDA audio environment, the image weights, and Pellav3 when `HF_TOKEN` is already in `.env`. It then opens http://127.0.0.1:3000.

Install these once before the first double-click:

1. **Python 3.10 or 3.11 (64-bit)** — https://www.python.org/downloads/  
   - Check **“Add python.exe to PATH”** during install  
2. **Node.js 18+ LTS** — https://nodejs.org  
3. **Git for Windows** — https://git-scm.com/download/win  
4. **ffmpeg** — https://www.gyan.dev/ffmpeg/builds/ and add its `bin` folder to PATH
5. **NVIDIA driver** for the RTX 4050

On the first run, `run.bat` creates `.env` and opens it. Save the keys from the table above, set `HF_TOKEN` in that same file or in the command prompt, and run `run.bat` again.

Optional for the image metadata and OCR agents:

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

### 3) Start

```bat
run.bat
```

`run.bat` installs both environments, downloads the image detector, downloads Pellav3 when `HF_TOKEN` is set, and starts the API and the page. Later double-clicks reuse what is already installed and start the servers again.

The image TensorFlow model stays on CPU unless `.env` contains `FORCE_CPU_INFERENCE=0`. Pellav3 uses the CUDA PyTorch environment when the RTX 4050 is available.

---

## Configure API keys

Edit the `.env` file in the project root (already present in this private repo, or created from `.env.example`):

```env
OPENAI_API_KEY=your_openai_key_here
OPENAI_MODEL=gpt-4o-mini
FORCE_CPU_INFERENCE=0
HF_TOKEN=your_huggingface_token
MODULATE_API_KEY=your_modulate_key
AUDIO_LOCAL_MODEL=pellav3

# Optional
SIGHTENGINE_API_USER=your_user
SIGHTENGINE_API_SECRET=your_secret

# Model (usually already in models/)
MODEL_REPO_ID=CemRoot/deepfake-detection-model
MODEL_FILENAME=best_model_effatt.h5
```

| Variable | Required | Purpose |
|----------|----------|---------|
| `OPENAI_API_KEY` | Required for an image report; optional for audio wording | CrewAI narrative. Audio fusion still runs without it |
| `FORCE_CPU_INFERENCE` | Recommended | Avoids CUDA errors on most PCs |
| `SIGHTENGINE_*` | No | Online image AI / deepfake second opinion |
| `HF_TOKEN` | For the Pellav3 download | Hugging Face access after you accept the model terms |
| `MODULATE_API_KEY` | No | Cloud audio synthetic-speech check; the original recording is uploaded |
| `PELLAV3_SCRIPT` / `PELLAV3_PYTHON` | Written by `run.bat` | Official Pellav3 CLI and its virtualenv |
| `MODEL_REPO_ID` | Fallback | Auto-download weights if `.h5` missing |

---

## Run the project

**Windows:** double-click `run.bat`. It starts the API and the page after install.

**Linux:**

```bash
npm start
```

Both open:

- API → http://127.0.0.1:8000  
- Web UI → http://127.0.0.1:3000  

Upload a JPG, PNG, or speech file and click **Analyze**. An image run is often **4–7 minutes** on CPU. A Pellav3 speech run depends on whether the RTX 4050 can hold the 6.2 GB weights.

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
| `models/best_model_effatt.h5` | ~744 MB (Git LFS) | Image detector |
| `models/face_detection_yunet_2023mar.onnx` | ~228 KB | Face region analysis |
| `models/audio/pellav3_detector.pt` | ~6.2 GB, downloaded by `run.bat` | Local speech detector. Not stored in git |

If the image `.h5` is missing after clone:

```bash
git lfs pull
```

On Windows, `run.bat` downloads the image file and, when `HF_TOKEN` is set, the Pellav3 script and weights.

---

## API endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | API + model load status |
| `/api/meta` | GET | Model metadata |
| `/api/analyze` | POST | Image or audio investigation. Field name: `file` |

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
