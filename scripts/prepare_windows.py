"""Download the image detector and the local speech model, then record paths in .env.

Spectra-AASIST3 is the default speech model: it is public and needs no token.
Pellav3 is downloaded only when AUDIO_LOCAL_MODEL=pellav3 and HF_TOKEN is set.
"""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENV_PATH = ROOT / ".env"


def load_env() -> None:
    if not ENV_PATH.is_file():
        return
    for line in ENV_PATH.read_text(encoding="utf-8").splitlines():
        if not line or line.lstrip().startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


IMAGE = ROOT / "models" / "best_model_effatt.h5"
AUDIO_DIR = ROOT / "models" / "audio"
SCRIPT = AUDIO_DIR / "pellav3_infer.py"
WEIGHTS = AUDIO_DIR / "pellav3_detector.pt"
ONNX = AUDIO_DIR / "spectra-aasist3.onnx"
PYTHON = ROOT / ".venv-audio" / "Scripts" / "python.exe"
SPECTRA_REPO = "lab260/Spectra-AASIST3"
SPECTRA_FILE = "spectra-aasist3.onnx"


def upsert(key: str, value: str) -> None:
    lines = ENV_PATH.read_text(encoding="utf-8").splitlines() if ENV_PATH.is_file() else []
    prefix = key + "="
    updated = False
    for index, line in enumerate(lines):
        if line.startswith(prefix) or line.startswith("# " + prefix):
            lines[index] = prefix + value
            updated = True
            break
    if not updated:
        lines.extend(["", prefix + value])
    ENV_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    load_env()
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        print("huggingface_hub is missing from .venv. Re-run run.bat.")
        return 1

    if not IMAGE.is_file() or IMAGE.stat().st_size < 1_000_000:
        print("Downloading image detector (~744 MB)...")
        hf_hub_download(
            repo_id=os.environ.get("MODEL_REPO_ID", "CemRoot/deepfake-detection-model"),
            filename=os.environ.get("MODEL_FILENAME", "best_model_effatt.h5"),
            local_dir=ROOT / "models",
        )
    else:
        print(f"Image detector already present: {IMAGE}")

    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    choice = os.environ.get("AUDIO_LOCAL_MODEL", "spectra").strip().lower() or "spectra"
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")

    if choice == "pellav3":
        ready = SCRIPT.is_file() and WEIGHTS.is_file() and WEIGHTS.stat().st_size > 1_000_000_000
        if ready:
            print(f"Pellav3 already present: {WEIGHTS}")
        elif not token:
            print("HF_TOKEN is not set, so Pellav3 cannot be downloaded.")
            print("Using public Spectra-AASIST3 instead.")
            choice = "spectra"
        else:
            print("Downloading Pellav3 script and 6.2 GB weights. This needs about 15 GB free...")
            for name in ("pellav3_infer.py", "pellav3_detector.pt", "config.json"):
                hf_hub_download(
                    repo_id="Sadanie/pellav3-audio-deepfake-detector",
                    filename=name,
                    local_dir=AUDIO_DIR,
                    token=token,
                )

    if choice != "pellav3":
        if ONNX.is_file() and ONNX.stat().st_size > 500_000_000:
            print(f"Spectra-AASIST3 already present: {ONNX}")
            onnx_path = ONNX
        else:
            print("Downloading Spectra-AASIST3 (~1.2 GB). No Hugging Face token is required...")
            downloaded = hf_hub_download(
                repo_id=SPECTRA_REPO,
                filename=SPECTRA_FILE,
                local_dir=AUDIO_DIR,
            )
            onnx_path = Path(downloaded)
        upsert("AUDIO_LOCAL_MODEL", "spectra")
        upsert("SPECTRA_ONNX_PATH", str(onnx_path))
    else:
        upsert("AUDIO_LOCAL_MODEL", "pellav3")
        upsert("PELLAV3_SCRIPT", str(SCRIPT))
        upsert("PELLAV3_PYTHON", str(PYTHON))

    print("Recorded local audio model paths in .env")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
