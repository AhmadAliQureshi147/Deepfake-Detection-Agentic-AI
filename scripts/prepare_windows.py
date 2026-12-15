"""Download image and Pellav3 files, then record their Windows paths in .env."""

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
PYTHON = ROOT / ".venv-audio" / "Scripts" / "python.exe"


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

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    if SCRIPT.is_file() and WEIGHTS.is_file() and WEIGHTS.stat().st_size > 1_000_000_000:
        print(f"Pellav3 already present: {WEIGHTS}")
    elif not token:
        print("HF_TOKEN is not set, so Pellav3 was not downloaded.")
        print("Accept the model terms, create a Hugging Face token, then run:")
        print("  set HF_TOKEN=your_token")
        print("  run.bat")
    else:
        print("Downloading Pellav3 script and 6.2 GB weights. This needs about 15 GB free...")
        for name in ("pellav3_infer.py", "pellav3_detector.pt", "config.json"):
            hf_hub_download(
                repo_id="Sadanie/pellav3-audio-deepfake-detector",
                filename=name,
                local_dir=AUDIO_DIR,
                token=token,
            )

    upsert("PELLAV3_SCRIPT", str(SCRIPT))
    upsert("PELLAV3_PYTHON", str(PYTHON))
    upsert("AUDIO_LOCAL_MODEL", "pellav3")
    print("Recorded Pellav3 paths in .env")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
