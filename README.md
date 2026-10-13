# GUARD — Deepfake Detection with Agentic AI

**GUARD** (Generative-media Unified Analysis & Risk Detection) is a full-stack image deepfake detection system that combines an on-device neural detector, deterministic forensic agents, optional cloud APIs, and a CrewAI supervisor into one auditable investigation report.

Repository: [github.com/AhmadAliQureshi147/Deepfake-Detection-Agentic-AI](https://github.com/AhmadAliQureshi147/Deepfake-Detection-Agentic-AI)

---

## Highlights

- **Multi-agent pipeline** — local TensorFlow model, metadata, OCR, visual forensics, face analysis, image quality, Sightengine, and deterministic evidence fusion
- **Crew Manager Agent** — OpenAI-powered supervisor coordinates specialists and produces a final narrative verdict
- **Rich forensic report** — verdict, confidence, agent cards, heatmaps, ELA/noise maps, face overlays, and PDF export
- **Portable deployment** — one-command Ubuntu setup; CPU inference by default for cross-machine reliability
- **Benchmarked** — evaluated on the FakeClue mini-dataset; see `comparison_metrics_new.xlsx` and [BENCHMARK.md](BENCHMARK.md)

---

## Architecture (summary)

```
Browser (Next.js)  →  FastAPI  →  Evidence agents (parallel)
                              →  Evidence Fusion (deterministic)
                              →  CrewAI manager + report writer (OpenAI)
                              →  JSON report + forensic images
```

Full diagram and module map: [ARCHITECTURE.md](ARCHITECTURE.md)  
Agent math, scores, and configuration: [FEATURES.md](FEATURES.md)

---

## Quick start (Ubuntu 22.04+)

Model weights (`.h5`) are stored with **Git LFS**. Install Git LFS once, then clone:

```bash
# One-time on the new VM
sudo apt-get update
sudo apt-get install -y git-lfs
git lfs install

# Clone (pulls code + models)
git clone https://github.com/AhmadAliQureshi147/Deepfake-Detection-Agentic-AI.git
cd Deepfake-Detection-Agentic-AI

# If you already cloned without LFS:
# git lfs pull

sed -i 's/\r$//' setup.sh start.sh scripts/*.sh
chmod +x setup.sh start.sh scripts/*.sh
./setup.sh --fresh
```

Edit `.env` (created from `.env.example` by setup):

```env
OPENAI_API_KEY=your_key_here
FORCE_CPU_INFERENCE=1
```

Optional cloud checks:

```env
SIGHTENGINE_API_USER=your_user
SIGHTENGINE_API_SECRET=your_secret
```

Start the app:

```bash
npm start
```

Open **http://127.0.0.1:3000**, upload a JPG or PNG, and click **Analyze**.

Typical full run: **4–7 minutes** (all agents + CrewAI on CPU).

---

## Model weights

The repo includes:

| File | Purpose |
|------|---------|
| `models/best_model_effatt.h5` | EfficientNetB7 detector (~744 MB, Git LFS) |
| `models/face_detection_yunet_2023mar.onnx` | Face detector |

If the `.h5` is missing after clone (forgot Git LFS), `setup.sh` will download it from Hugging Face when `MODEL_REPO_ID` is set in `.env`:

```env
MODEL_REPO_ID=CemRoot/deepfake-detection-model
MODEL_FILENAME=best_model_effatt.h5
```

Verify the local detector:

```bash
source .venv/bin/activate
python scripts/verify-local-model.py /path/to/test.jpg
```

---

## Project layout

```text
├── api/                    FastAPI + agentic investigation layer
│   ├── main.py             POST /api/analyze
│   └── agentic/            CrewAI, fusion, evidence tools
├── frontend/               Next.js UI, PDF export, session storage
├── src/model/              EfficientNetB7 + attention (TensorFlow)
├── scripts/                Setup, verification, benchmark eval
├── models/                 Detector weights + YuNet ONNX
├── FakeClue Test/          Mini benchmark dataset (100 images)
├── FEATURES.md             Agent details and fusion math
├── ARCHITECTURE.md         System design
└── BENCHMARK.md            GUARD vs baseline comparison
```

---

## Benchmark evaluation

Run GUARD on the bundled FakeClue Test set and refresh the comparison table:

```bash
source .venv/bin/activate
npm run eval:fakeclue
npm run eval:fakeclue -- --recalc   # recompute metrics from saved JSON
```

Results are written to `comparison_metrics_new.xlsx`.

---

## Portable zip (share to another PC)

```bash
npm run zip:portable
```

Creates a clean archive excluding `.venv`, `node_modules`, `.env`, and build artifacts. On the target machine run `./setup.sh --fresh` again — do **not** copy `.venv` from another computer.

---

## API

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | API and model load status |
| `/api/meta` | GET | Model metadata |
| `/api/analyze` | POST | Full agentic investigation (multipart image upload) |

---

## Requirements

- Ubuntu 22.04+ (or similar Linux)
- Python 3.10+, Node.js 18+
- System tools: exiftool, tesseract, ImageMagick, file (installed by `setup.sh`)
- **OpenAI API key** (required for full agentic flow)
- Sightengine credentials (optional)

---

## Documentation

| Document | Contents |
|----------|----------|
| [FEATURES.md](FEATURES.md) | Agents, fusion weights, verdict rules, API fields |
| [ARCHITECTURE.md](ARCHITECTURE.md) | Layers, data flow, key modules |
| [BENCHMARK.md](BENCHMARK.md) | FakeClue evaluation and comparison metrics |
| [.env.example](.env.example) | All configuration options |

---

## License

Private research / academic use. Contact the repository owner for redistribution terms.

---

## Author

**Ahmad Ali Qureshi** — [AhmadAliQureshi147](https://github.com/AhmadAliQureshi147)
