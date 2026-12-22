"""Optional synthetic speech detectors. Local inference never downloads weights."""

from functools import lru_cache
import math
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Lock
import wave

import numpy as np
import requests


_URL = "https://platform.modulate.ai/api/velma-2-synthetic-voice-detection-batch"
_WINDOW = 64_600
_HOP = _WINDOW // 2
_THRESHOLD = -1.0625009  # spectra_aasist3_net.py: SpectraAASIST3.classify
_LOCK = Lock()
_VERDICTS = ("synthetic", "non-synthetic", "no-content")


def _unavailable(status, reason):
    return dict(status=status, summary=reason, findings=[], limitations=[reason],
                evidence={}, frames=[])


def _completed(name, frames, evidence, limitations):
    counts = {v: sum(f["verdict"] == v for f in frames) for v in _VERDICTS}
    usable = len(frames) - counts["no-content"]
    summary = (f"{name}: {counts['synthetic']} of {usable} usable windows flagged as fake speech."
               if usable else f"{name}: no usable audio windows.")
    return dict(status="completed", summary=summary, findings=[summary],
                limitations=limitations, evidence={**evidence, "counts": counts}, frames=frames)


@lru_cache(maxsize=1)
def _session(path):
    import onnxruntime

    return onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])


def _windows(samples, session):
    # Match the publisher's preemphasis before cropping, including at window boundaries.
    signal = samples.copy()
    signal[1:] -= 0.97 * samples[:-1]
    last = max(0, len(signal) - _WINDOW)
    frames, scores = [], []
    for start in [*range(0, last, _HOP), last]:
        end = min(start + _WINDOW, len(signal))
        verdict, confidence = "no-content", 1.0
        if np.max(np.abs(samples[start:end])) > 1e-5:
            chunk = signal[start:end]
            if len(chunk) < _WINDOW:
                chunk = np.resize(chunk, _WINDOW)  # tile short clips, not zero padding
            logits, = session.run(["logits"], {"wav": chunk[None, :]})
            genuine = float(logits.reshape(1, 2)[0, 1])
            if not math.isfinite(genuine):
                raise ValueError("Non-finite model output")
            # Preserve the published decision boundary. The sigmoid is a heuristic,
            # not a calibrated probability or a softmax over the two logits.
            margin = genuine - _THRESHOLD
            confidence = 1 / (1 + math.exp(-abs(margin)))
            verdict = "non-synthetic" if margin > 0 else "synthetic"
            scores.append(confidence if margin > 0 else 1 - confidence)
        frames.append(dict(start_ms=start // 16, end_ms=(end + 15) // 16,
                           verdict=verdict, confidence=confidence))
    return frames, scores


def local(samples, metadata):
    """Analyze decoded 16 kHz mono samples; metadata describes the original source."""
    if os.getenv("AUDIO_LOCAL_MODEL", "pellav3").strip().lower() == "pellav3":
        return _pellav3(samples)
    if os.getenv("AUDIO_LOCAL_MODEL", "").strip().lower() != "spectra":
        return _unavailable("error", "Unknown AUDIO_LOCAL_MODEL.")
    return _spectra(samples)


def _pellav3(samples):
    """Use the publisher's single-clip CLI. Never infer timestamps from its clip average."""
    script = Path(os.getenv("PELLAV3_SCRIPT", "")).expanduser().resolve()
    if not script.is_file():
        return _unavailable("skipped", "Configure PELLAV3_SCRIPT and cache the model weights first.")
    python = os.getenv("PELLAV3_PYTHON") or sys.executable
    try:
        with _LOCK, TemporaryDirectory(prefix="guard-voice-") as directory:
            clip = Path(directory) / "speech.wav"
            with wave.open(str(clip), "wb") as out:
                out.setparams((1, 2, 16000, 0, "NONE", "NONE"))
                out.writeframes(np.rint(np.clip(samples, -1, 1)*32767).astype("<i2").tobytes())
            env = {k: v for k, v in os.environ.items() if k in {
                "PATH", "HOME", "USERPROFILE", "SYSTEMROOT", "SystemRoot", "TEMP", "TMP",
                "HF_HOME", "HF_HUB_CACHE", "XDG_CACHE_HOME", "CUDA_VISIBLE_DEVICES", "LD_LIBRARY_PATH",
            }}
            env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
            run = subprocess.run([python, str(script), str(clip)], cwd=script.parent,
                                 capture_output=True, text=True, check=True, timeout=600, env=env)
        matches = re.findall(r"""(?i)\bp_fake\b["']?\s*[:=]\s*([0-9.eE+-]+)(?=$|[\s,;)}\]])""", run.stdout)
        if len(matches) != 1 or not 0 <= (p := float(matches[0])) <= 1:
            raise ValueError("Invalid clip score")
    except subprocess.TimeoutExpired:
        return _unavailable("error", "Pellav3 exceeded its ten-minute inference budget.")
    except (OSError, subprocess.CalledProcessError):
        return _unavailable("error", "Pellav3 failed. Check Python dependencies, ffmpeg, memory and cached weights.")
    except ValueError:
        return _unavailable("error", "Expected one p_fake score between 0 and 1 from Pellav3.")
    frame = dict(start_ms=0, end_ms=round(len(samples)/16),
                 verdict="synthetic" if p >= .5 else "non-synthetic", confidence=max(p, 1-p))
    return _completed("Pellav3", [frame], dict(model="Pellav3", synthetic_score=p,
                      genuine_score=1-p, scope="clip"),
                      ["Whole-recording score only. It does not identify individual edited intervals.",
                       "Scores have not been calibrated on your recordings."])


def _spectra(samples):
    configured = os.getenv("SPECTRA_ONNX_PATH", "").strip()
    if not configured:
        return _unavailable("skipped", "Set SPECTRA_ONNX_PATH to spectra-aasist3.onnx.")
    try:
        path = Path(configured).expanduser()
        if not path.is_file():
            return _unavailable("skipped", "Spectra-AASIST3 weights not found.")
        samples = np.asarray(samples, dtype=np.float32)
        if (samples.ndim != 1 or not 0 < samples.size <= 300 * 16000
                or not np.isfinite(samples).all()):
            return _unavailable("error", "Expected up to 300 seconds of finite mono audio.")
        # Serialize cold starts and inference to bound memory on CPU workers.
        with _LOCK:
            frames, scores = _windows(samples, _session(path))
    except ImportError:
        return _unavailable("skipped", "Install onnxruntime for the optional Spectra model.")
    except Exception:
        return _unavailable("error", "Spectra-AASIST3 inference failed. Check the ONNX file and runtime.")

    mean = sum(scores) / len(scores) if scores else None
    evidence = dict(model="lab260/Spectra-AASIST3", genuine_score=mean,
                    synthetic_score=1 - mean if scores else None,
                    genuine_logit_threshold=_THRESHOLD, window_samples=_WINDOW, hop_samples=_HOP)
    limitations = [
        "Scores are uncalibrated sigmoid margins averaged across overlapping, non-silent windows.",
        "Only near-silence is excluded; noise or music may be scored as speech.",
    ]
    if len(samples) < _WINDOW:
        limitations.append("Short audio was repeated to fill the model window.")
    return _completed("Spectra-AASIST3", frames, evidence, limitations)


def _parse_modulate(payload):
    duration = payload["duration_ms"]
    release = payload.get("release_id", "unspecified")
    source = payload["frames"]
    if (type(duration) is not int or duration <= 0 or not isinstance(release, str)
            or not isinstance(source, list) or not source):
        raise ValueError("Invalid batch metadata")
    frames = []
    previous_start = -1
    for item in source:
        start, end = item["start_time_ms"], item["end_time_ms"]
        verdict, confidence = item["verdict"], item["confidence"]
        if (type(start) is not int or type(end) is not int
                or not previous_start < start < end <= duration
                or verdict not in _VERDICTS or type(confidence) not in (float, int)
                or not 0 <= confidence <= 1):
            raise ValueError("Invalid batch frame")
        frames.append(dict(start_ms=start, end_ms=end, verdict=verdict,
                           confidence=float(confidence)))
        previous_start = start
    return _completed("Modulate", frames, dict(duration_ms=duration, release_id=release),
                      ["Designed for single-speaker speech; does not verify identity or liveness."])


def cloud(raw, filename):
    """Upload original audio to Modulate only when configured and explicitly invoked."""
    key = os.getenv("MODULATE_API_KEY", "").strip()
    if not key:
        return _unavailable("skipped", "MODULATE_API_KEY is not configured.")
    if not raw or len(raw) > 100_000_000:
        return _unavailable("error", "Modulate requires nonempty audio up to 100 MB.")
    try:
        response = requests.post(
            _URL, headers={"X-API-Key": key},
            files={"upload_file": (Path(filename.replace("\\", "/")).name, raw)},
            timeout=(10, 120), allow_redirects=False,
        )
        if response.status_code != 200:
            return _unavailable("error", f"Modulate returned HTTP {response.status_code}.")
        return _parse_modulate(response.json())
    except requests.Timeout:
        return _unavailable("error", "Modulate request timed out.")
    except (KeyError, TypeError, ValueError):
        return _unavailable("error", "Invalid Modulate response.")
    except requests.RequestException:
        return _unavailable("error", "Modulate request failed.")
