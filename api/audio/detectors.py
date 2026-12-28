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
_ORUK_URL = "https://speech-api.oruk.ai/v1/audio/synthetic-speech"
_WINDOW = 64_600
_HOP = _WINDOW // 2
_THRESHOLD = -1.0625009  # spectra_aasist3_net.py: SpectraAASIST3.classify
_LOCK = Lock()
_VERDICTS = ("synthetic", "non-synthetic", "no-content")
_CUDA_DLLS_READY = False
_WAVLM_LEN = 64_000
_WAVLM_HOP = 32_000
# Chosen on ASVspoof 2019 development audio. WavLM share among blends that
# matched the best development macro-F1.
_WAVLM_WEIGHT = 0.4
_LOCAL_CUTOFF = 0.534526258197
_SHORT_MAX_SECONDS = 1.25
_SHORT_CUTOFF = 0.692040471715
_REVERB_CEP_MIN = 0.052239
_REVERB_KURT_MAX = 23.846224
_REVERB_CUTOFF = 0.957618808299
_LFCC_LEN = 64_600
_LFCC_ROOT = Path(r"D:\Maam Deepfake\comparative_baseline")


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


def _prepare_cuda_dlls():
    """Windows ONNX Runtime needs the CUDA 12 and cuDNN 9 DLLs on the search path."""
    global _CUDA_DLLS_READY
    if _CUDA_DLLS_READY or os.name != "nt":
        _CUDA_DLLS_READY = True
        return
    folders = []
    try:
        import torch
        folders.append(Path(torch.__file__).resolve().parent / "lib")
    except Exception:
        pass
    for folder in folders:
        if folder.is_dir():
            os.add_dll_directory(str(folder))
            os.environ["PATH"] = str(folder) + os.pathsep + os.environ.get("PATH", "")
    _CUDA_DLLS_READY = True


def _audio_providers():
    import onnxruntime

    if os.getenv("FORCE_CPU_AUDIO", "").strip().lower() in {"1", "true", "yes"}:
        return ["CPUExecutionProvider"]
    available = onnxruntime.get_available_providers()
    providers = []
    if "CUDAExecutionProvider" in available:
        providers.append("CUDAExecutionProvider")
    if "DmlExecutionProvider" in available:
        providers.append("DmlExecutionProvider")
    providers.append("CPUExecutionProvider")
    return providers


def _ort_session(path):
    import onnxruntime

    _prepare_cuda_dlls()
    options = onnxruntime.SessionOptions()
    options.enable_mem_pattern = False
    options.execution_mode = onnxruntime.ExecutionMode.ORT_SEQUENTIAL
    return onnxruntime.InferenceSession(str(path), sess_options=options, providers=_audio_providers())


@lru_cache(maxsize=1)
def _session(path):
    return _ort_session(path)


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
    choice = os.getenv("AUDIO_LOCAL_MODEL", "pellav3").strip().lower()
    if choice == "pellav3":
        return _pellav3(samples)
    if choice == "spectra":
        return _spectra(samples)
    if choice in {"spectra_wavlm", "wavlm"}:
        return _routed_local(samples)
    return _unavailable("error", "Unknown AUDIO_LOCAL_MODEL.")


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
    provider = "CPUExecutionProvider"
    try:
        provider = _session(path).get_providers()[0]
    except Exception:
        pass
    evidence = dict(model="lab260/Spectra-AASIST3", genuine_score=mean,
                    synthetic_score=1 - mean if scores else None,
                    genuine_logit_threshold=_THRESHOLD, window_samples=_WINDOW, hop_samples=_HOP,
                    execution_provider=provider)
    limitations = [
        "Scores are uncalibrated sigmoid margins averaged across overlapping, non-silent windows.",
        "Only near-silence is excluded; noise or music may be scored as speech.",
    ]
    if len(samples) < _WINDOW:
        limitations.append("Short audio was repeated to fill the model window.")
    return _completed("Spectra-AASIST3", frames, evidence, limitations)


@lru_cache(maxsize=1)
def _wavlm_session(path):
    return _ort_session(path)


def _wavlm_chunk(samples, start, end):
    chunk = np.asarray(samples[start:end], dtype=np.float32)
    if chunk.size == 0:
        chunk = np.zeros(1, dtype=np.float32)
    if chunk.size >= _WAVLM_LEN:
        return chunk[:_WAVLM_LEN]
    reps = int(np.ceil(_WAVLM_LEN / chunk.size))
    return np.tile(chunk, reps)[:_WAVLM_LEN]


def _wavlm_score(samples, start, end, session):
    wav = _wavlm_chunk(samples, start, end)
    logits, = session.run(["logits"], {"wav": wav[None, :]})
    logits = np.asarray(logits, dtype=np.float64).reshape(1, 2)
    exp = np.exp(logits - logits.max())
    prob = exp / exp.sum()
    return float(prob[0, 1])


def _reverb_cues(samples):
    x = np.asarray(samples, dtype=np.float32)
    x = x - float(x.mean()) if x.size else x
    n = min(len(x), 16000 * 3)
    x = x[:n]
    nfft = 1 << int(np.ceil(np.log2(max(len(x), 2))))
    spec = np.fft.rfft(x, n=nfft)
    cep = np.fft.irfft(np.log(np.abs(spec) + 1e-8))
    cep_band = np.abs(cep[int(0.008 * 16000) : int(0.050 * 16000)])
    cep_peak = float(np.max(cep_band)) if len(cep_band) else 0.0
    residual = np.diff(np.asarray(samples, dtype=np.float32), prepend=samples[0] if len(samples) else 0)
    kurt = float(np.mean(residual ** 4) / max(float(np.mean(residual ** 2) ** 2), 1e-12))
    return cep_peak, kurt


@lru_cache(maxsize=1)
def _lfcc_bundle():
    import sys
    import torch

    if str(_LFCC_ROOT) not in sys.path:
        sys.path.insert(0, str(_LFCC_ROOT))
    import evaluate as ev

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ev.build("LFCC-LCNN").to(device)
    model.eval()
    return ev, model, torch, device


def _lfcc(samples):
    """Whole-clip LFCC-LCNN score. Used only when the frozen reverb cue fires."""
    try:
        ev, model, torch, device = _lfcc_bundle()
        audio = np.asarray(samples, dtype=np.float32)
        if audio.size == 0:
            audio = np.zeros(1, dtype=np.float32)
        if audio.size >= _LFCC_LEN:
            wav = audio[:_LFCC_LEN]
        else:
            wav = np.tile(audio, int(np.ceil(_LFCC_LEN / audio.size)))[:_LFCC_LEN]
        with _LOCK, torch.no_grad():
            batch = torch.from_numpy(wav[None, :]).to(device)
            score = float(ev.scores_from_batch("LFCC-LCNN", model, batch)[0])
    except Exception:
        return _unavailable("error", "LFCC-LCNN inference failed.")
    verdict = "synthetic" if score >= _REVERB_CUTOFF else "non-synthetic"
    confidence = score if verdict == "synthetic" else 1 - score
    frame = dict(start_ms=0, end_ms=round(len(samples) / 16), verdict=verdict, confidence=float(confidence))
    return _completed("Agentic AI Deepfake Audio Model", [frame], dict(
        model="Agentic AI Deepfake Audio Model", synthetic_score=score, genuine_score=1 - score,
        local_cutoff=_REVERB_CUTOFF, route="reverb", scope="clip",
    ), ["The reverb route chosen on development audio is used for this clip.",
        "Whole-recording score only."])


def _routed_local(samples):
    """Use the development-frozen short, reverb, or default local route."""
    samples = np.asarray(samples, dtype=np.float32)
    duration = len(samples) / 16000
    if duration <= _SHORT_MAX_SECONDS:
        result = _spectra_wavlm(samples, cutoff=_SHORT_CUTOFF, route="short")
        return result
    cep_peak, kurt = _reverb_cues(samples)
    if cep_peak >= _REVERB_CEP_MIN and kurt <= _REVERB_KURT_MAX:
        lfcc = _lfcc(samples)
        if lfcc["status"] == "completed":
            lfcc["evidence"]["reverb_cep_peak"] = cep_peak
            lfcc["evidence"]["reverb_kurtosis"] = kurt
            blend = _spectra_wavlm(samples, cutoff=_LOCAL_CUTOFF, route="reverb")
            if blend["status"] == "completed":
                blend_ev = blend.get("evidence") or {}
                lfcc["evidence"]["blend_score"] = blend_ev.get("synthetic_score")
                lfcc["evidence"]["spectra_synthetic_score"] = blend_ev.get("spectra_synthetic_score")
                lfcc["evidence"]["wavlm_score"] = blend_ev.get("wavlm_score")
                lfcc["evidence"]["wavlm_provider"] = blend_ev.get("wavlm_provider")
                lfcc["evidence"]["execution_provider"] = blend_ev.get("execution_provider")
            return lfcc
    return _spectra_wavlm(samples, cutoff=_LOCAL_CUTOFF, route="default")


def _spectra_wavlm(samples, cutoff=None, route="default"):
    """Score with Spectra and WavLM, then blend the two local scores."""
    cutoff = _LOCAL_CUTOFF if cutoff is None else cutoff
    spectra = _spectra(samples)
    if spectra["status"] != "completed":
        return spectra
    configured = os.getenv("WAVLM_ONNX_PATH", "").strip()
    if not configured:
        return _unavailable("skipped", "Set WAVLM_ONNX_PATH to wavlm.onnx.")
    path = Path(configured).expanduser()
    if not path.is_file():
        return _unavailable("skipped", "WavLM weights not found.")
    try:
        samples = np.asarray(samples, dtype=np.float32)
        session = _wavlm_session(path)
        frames = []
        blends = []
        wavlm_scores = []
        with _LOCK:
            for frame in spectra["frames"]:
                if frame["verdict"] == "no-content":
                    frames.append(dict(frame))
                    continue
                start = max(0, int(frame["start_ms"]) * 16)
                end = min(len(samples), max(start + 1, int(frame["end_ms"]) * 16))
                wavlm = _wavlm_score(samples, start, end, session)
                spectra_fake = frame["confidence"] if frame["verdict"] == "synthetic" else 1 - frame["confidence"]
                blend = _WAVLM_WEIGHT * wavlm + (1 - _WAVLM_WEIGHT) * spectra_fake
                verdict = "synthetic" if blend >= cutoff else "non-synthetic"
                confidence = blend if verdict == "synthetic" else 1 - blend
                frames.append(dict(start_ms=frame["start_ms"], end_ms=frame["end_ms"],
                                   verdict=verdict, confidence=float(confidence)))
                blends.append(blend)
                wavlm_scores.append(wavlm)
    except ImportError:
        return _unavailable("skipped", "Install onnxruntime for the WavLM model.")
    except Exception:
        return _unavailable("error", "WavLM inference failed. Check the ONNX file and runtime.")

    mean = sum(blends) / len(blends) if blends else None
    wavlm_mean = sum(wavlm_scores) / len(wavlm_scores) if wavlm_scores else None
    evidence = dict(spectra.get("evidence") or {})
    evidence.update(
        model="Agentic AI Deepfake Audio Model",
        spectra_synthetic_score=evidence.get("synthetic_score"),
        wavlm_score=wavlm_mean,
        wavlm_weight=_WAVLM_WEIGHT,
        local_cutoff=cutoff,
        route=route,
        synthetic_score=mean,
        genuine_score=None if mean is None else 1 - mean,
        wavlm_provider=session.get_providers()[0],
    )
    limitations = [
        "The local score blends Spectra and WavLM. The blend and cutoff were chosen on development audio.",
        "WavLM reads up to 4 seconds of each scored window.",
    ]
    return _completed("Agentic AI Deepfake Audio Model", frames, evidence, limitations)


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


def _parse_oruk(payload):
    duration = payload["duration"]
    score = float(payload["synthetic_score"])
    prediction = payload["prediction"]
    revision = payload.get("model_revision", "unspecified")
    source = payload.get("segments") or [{
        "start": 0.0, "end": duration, "synthetic_score": score, "prediction": prediction,
    }]
    if (type(duration) not in (int, float) or duration <= 0 or prediction not in {"human", "synthetic"}
            or not 0 <= score <= 1 or not isinstance(revision, str)
            or not isinstance(source, list) or not source):
        raise ValueError("Invalid OrukZero metadata")
    frames = []
    previous_start = -1
    duration_ms = int(round(float(duration) * 1000))
    for item in source:
        start = int(round(float(item["start"]) * 1000))
        end = int(round(float(item["end"]) * 1000))
        seg_score = float(item.get("synthetic_score", score))
        pred = item.get("prediction") or ("synthetic" if seg_score >= 0.5 else "human")
        if (pred not in {"human", "synthetic"} or not 0 <= seg_score <= 1
                or not previous_start < start < end <= duration_ms + 20):
            raise ValueError("Invalid OrukZero segment")
        verdict = "synthetic" if pred == "synthetic" else "non-synthetic"
        confidence = seg_score if verdict == "synthetic" else 1 - seg_score
        frames.append(dict(start_ms=start, end_ms=min(end, duration_ms) if duration_ms else end,
                           verdict=verdict, confidence=float(confidence)))
        previous_start = start
    result = _completed("OrukZero", frames, dict(
        duration_ms=duration_ms, release_id=revision, provider="OrukZero",
        prediction=prediction, synthetic_score=score, threshold=payload.get("threshold", 0.5),
        http_status=200,
    ), ["English speech check. A human result does not prove the file is genuine.",
        "The score is uncalibrated."])
    return result


def _oruk(raw, filename):
    key = os.getenv("ORUK_API_KEY", "").strip()
    if not raw or len(raw) > 12 * 1024 * 1024:
        return _unavailable("error", "OrukZero requires nonempty audio up to 12 MiB.")
    name = Path(filename.replace("\\", "/")).name
    suffix = Path(name).suffix.lower()
    mime = {".wav": "audio/wav", ".flac": "audio/flac", ".ogg": "audio/ogg",
            ".mp3": "audio/mpeg"}.get(suffix, "application/octet-stream")
    try:
        response = requests.post(
            _ORUK_URL, headers={"Authorization": "Bearer " + key},
            files={"file": (name, raw, mime)}, data={"model": "orukzero"},
            timeout=(10, 120),
        )
        if response.status_code != 200:
            result = _unavailable("error", f"OrukZero returned HTTP {response.status_code}.")
            result["evidence"] = {"provider": "OrukZero", "http_status": response.status_code}
            return result
        parsed = _parse_oruk(response.json())
        return parsed
    except requests.Timeout:
        result = _unavailable("error", "OrukZero request timed out.")
        result["evidence"] = {"provider": "OrukZero", "http_status": None}
        return result
    except (KeyError, TypeError, ValueError):
        result = _unavailable("error", "Invalid OrukZero response.")
        result["evidence"] = {"provider": "OrukZero", "http_status": 200}
        return result
    except requests.RequestException:
        result = _unavailable("error", "OrukZero request failed.")
        result["evidence"] = {"provider": "OrukZero", "http_status": None}
        return result


def cloud(raw, filename):
    """Upload original audio to the configured cloud speech check."""
    if os.getenv("ORUK_API_KEY", "").strip():
        return _oruk(raw, filename)
    key = os.getenv("MODULATE_API_KEY", "").strip()
    if not key:
        return _unavailable("skipped", "No cloud speech key is configured.")
    if not raw or len(raw) > 100_000_000:
        return _unavailable("error", "Modulate requires nonempty audio up to 100 MB.")
    try:
        response = requests.post(
            _URL, headers={"X-API-Key": key},
            files={"upload_file": (Path(filename.replace("\\", "/")).name, raw)},
            timeout=(10, 120), allow_redirects=False,
        )
        if response.status_code != 200:
            result = _unavailable("error", f"Modulate returned HTTP {response.status_code}.")
            result["evidence"] = {"provider": "Modulate", "http_status": response.status_code}
            return result
        parsed = _parse_modulate(response.json())
        parsed["evidence"]["provider"] = "Modulate"
        parsed["evidence"]["http_status"] = 200
        return parsed
    except requests.Timeout:
        return _unavailable("error", "Modulate request timed out.")
    except (KeyError, TypeError, ValueError):
        return _unavailable("error", "Invalid Modulate response.")
    except requests.RequestException:
        return _unavailable("error", "Modulate request failed.")
