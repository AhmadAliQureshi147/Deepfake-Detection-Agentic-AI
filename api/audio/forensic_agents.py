"""Eight specialist agents for Phase 3 forensic examination.

Agents receive decoded audio and stream properties only. They are not given
the true label, the original file name, the attack ID, or the degradation name.
"""

from __future__ import annotations

import numpy as np
from scipy import signal

SR = 16000
HOP = 160
FRAME = 400

AGENT_ORDER = (
    "metadata",
    "quality",
    "detection",
    "spectral",
    "temporal",
    "voice",
    "segments",
    "embedded",
)
AGENT_NAMES = {
    "metadata": "Audio Integrity and Metadata",
    "quality": "Acoustic Quality and Enhancement",
    "detection": "Deepfake Detection",
    "spectral": "Spectral Forensics",
    "temporal": "Temporal, Prosodic and Phonetic",
    "voice": "Voice Quality and Breath Analysis",
    "segments": "Segment Localisation",
    "embedded": "Embedded Audio Forensics",
}

# Signal rules used only to judge whether the recording is too weak.
# They were set from acoustic behaviour, not from genuine/fake labels.
SHORT_SECONDS = 1.25
NOISE_FLATNESS = 0.40
NOISE_QUIET = 0.05
REVERB_CEPSTRUM = 0.050
REVERB_KURTOSIS = 18.0
NARROW_BANDWIDTH_HZ = 3000


def _db(amplitude):
    return 20.0 * np.log10(np.maximum(amplitude, 1e-8))


def frame_features(samples):
    x = np.asarray(samples, dtype=np.float32)
    if x.size < FRAME:
        x = np.pad(x, (0, FRAME - x.size))
    n = 1 + (len(x) - FRAME) // HOP
    index = np.arange(FRAME)[None, :] + HOP * np.arange(n)[:, None]
    frames = x[index]
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    db = _db(rms)
    window = np.hanning(FRAME).astype(np.float32)
    spec = np.abs(np.fft.rfft(frames * window, axis=1)) + 1e-12
    flat = np.exp(np.mean(np.log(spec), axis=1)) / np.mean(spec, axis=1)
    freqs = np.fft.rfftfreq(FRAME, 1.0 / SR)
    power = spec * spec
    cumulative = np.cumsum(power.sum(axis=0))
    bandwidth = int(freqs[min(len(freqs) - 1, int(np.searchsorted(cumulative, 0.99 * cumulative[-1])))])
    peak = float(np.percentile(db, 95))
    quiet = float(np.mean(db < (peak - 25.0)))
    floor = float(np.percentile(db, 10))
    loud = float(np.percentile(db, 90))
    snr = loud - floor if loud > -55 and floor > -100 else None
    # Reverberation cues: a cepstral peak in the early-reflection range,
    # together with a less peaky residual after a one-sample difference.
    centred = x - float(np.mean(x))
    nfft = 1 << int(np.ceil(np.log2(max(len(centred), 2))))
    spectrum = np.fft.rfft(centred, n=nfft)
    cepstrum = np.abs(np.fft.irfft(np.log(np.abs(spectrum) + 1e-8)))
    cep_band = cepstrum[int(0.008 * SR) : int(0.050 * SR)]
    cep_peak = float(np.max(cep_band)) if len(cep_band) else 0.0
    residual = np.diff(centred, prepend=centred[0] if len(centred) else 0.0)
    kurtosis = float(np.mean(residual ** 4) / max(float(np.mean(residual ** 2)) ** 2, 1e-12))
    return {
        "frames": frames,
        "db": db,
        "rms": rms,
        "spec": spec,
        "flatness": float(np.median(flat)),
        "bandwidth_hz": bandwidth,
        "quiet_fraction": quiet,
        "snr_proxy_db": None if snr is None else float(snr),
        "cepstrum_peak": cep_peak,
        "residual_kurtosis": kurtosis,
        "duration_seconds": float(len(samples) / SR),
    }


def metadata_agent(samples, stream):
    duration = len(samples) / SR
    findings = [
        f"Format {stream.get('format')}.",
        f"Sample rate {stream.get('sample_rate')} Hz.",
        f"Bit depth {stream.get('bit_depth')}.",
        f"Duration {duration:.2f} s.",
        f"Channels after decode: mono working copy.",
    ]
    software = stream.get("software") or ""
    if software:
        findings.append("Encoder or software tag is present.")
    return {
        "agent": "metadata",
        "summary": f"{stream.get('format')} audio, {duration:.2f} s, {stream.get('sample_rate')} Hz.",
        "findings": findings,
        "evidence": {
            "format": stream.get("format"),
            "sample_rate": stream.get("sample_rate"),
            "bit_depth": stream.get("bit_depth"),
            "duration_seconds": round(duration, 4),
            "software_tag_present": bool(software),
        },
        "vote": "none",
    }


def quality_agent(samples, stream, feats=None):
    feats = feats or frame_features(samples)
    duration = feats["duration_seconds"]
    reasons = []
    if duration <= SHORT_SECONDS:
        reasons.append("short duration")
    if feats["flatness"] >= NOISE_FLATNESS and feats["quiet_fraction"] <= NOISE_QUIET:
        reasons.append("background noise filling pauses")
    if feats["cepstrum_peak"] >= REVERB_CEPSTRUM and feats["residual_kurtosis"] <= REVERB_KURTOSIS:
        reasons.append("cepstral smearing consistent with reverberation")
    narrow = feats["bandwidth_hz"] < NARROW_BANDWIDTH_HZ
    weak = bool(reasons)
    findings = [
        f"Duration {duration:.2f} s.",
        f"Spectral flatness {feats['flatness']:.3f}.",
        f"Quiet fraction {feats['quiet_fraction']:.3f}.",
        f"Cepstrum peak {feats['cepstrum_peak']:.3f}.",
        f"Residual kurtosis {feats['residual_kurtosis']:.2f}.",
        f"99% bandwidth {feats['bandwidth_hz']} Hz.",
    ]
    if feats["snr_proxy_db"] is not None:
        findings.append(f"Level contrast {feats['snr_proxy_db']:.1f} dB.")
    if narrow:
        findings.append("High-frequency content is limited.")
    if weak:
        findings.append("Evidence is too weak for a firm conclusion: " + "; ".join(reasons) + ".")
    else:
        findings.append("Recording quality is usable for a detector examination.")
    return {
        "agent": "quality",
        "summary": "Weak evidence." if weak else "Usable recording quality.",
        "findings": findings,
        "evidence": {
            "duration_seconds": round(duration, 4),
            "flatness": round(feats["flatness"], 4),
            "quiet_fraction": round(feats["quiet_fraction"], 4),
            "cepstrum_peak": round(feats["cepstrum_peak"], 4),
            "residual_kurtosis": round(feats["residual_kurtosis"], 3),
            "bandwidth_hz": feats["bandwidth_hz"],
            "snr_proxy_db": None if feats["snr_proxy_db"] is None else round(feats["snr_proxy_db"], 3),
            "narrow_bandwidth": narrow,
            "weak_evidence": weak,
            "weak_reasons": reasons,
        },
        "vote": "weak" if weak else "usable",
    }


def detection_agent(detector_rows):
    """detector_rows: list of dicts with detector, score, cutoff. No labels."""
    votes = []
    findings = []
    scores = []
    for row in detector_rows:
        score = float(row["score"])
        cutoff = float(row["cutoff"])
        vote = "synthetic" if score >= cutoff else "genuine"
        votes.append(vote)
        scores.append(score)
        findings.append(f"{row['detector']}: P(fake) {score:.4f}, laboratory cutoff {cutoff:.4f}, vote {vote}.")
    fake_votes = sum(v == "synthetic" for v in votes)
    genuine_votes = sum(v == "genuine" for v in votes)
    if fake_votes >= 5:
        majority = "synthetic"
    elif genuine_votes >= 5:
        majority = "genuine"
    else:
        majority = "split"
    confidence = float(np.mean(scores)) if scores else None
    return {
        "agent": "detection",
        "summary": f"{fake_votes} of {len(votes)} detectors voted synthetic; majority {majority}.",
        "findings": findings,
        "evidence": {
            "fake_votes": fake_votes,
            "genuine_votes": genuine_votes,
            "n_detectors": len(votes),
            "majority": majority,
            "mean_p_fake": None if confidence is None else round(confidence, 6),
            "score_std": None if not scores else round(float(np.std(scores)), 6),
        },
        "vote": majority,
    }


def spectral_agent(samples, feats=None):
    feats = feats or frame_features(samples)
    spec = feats["spec"]
    mag = spec.mean(axis=0)
    # Harmonic support: energy near integer multiples of a low peak.
    low = mag[2:20]
    peak = int(np.argmax(low)) + 2
    harmonic = 0
    for k in range(2, 6):
        centre = peak * k
        if centre + 1 < len(mag) and mag[centre] > 0.15 * mag[peak]:
            harmonic += 1
    flux = float(np.median(np.linalg.norm(np.diff(spec / np.maximum(np.linalg.norm(spec, axis=1, keepdims=True), 1e-8), axis=0), axis=1)))
    anomaly = harmonic <= 1 or feats["flatness"] >= 0.45
    findings = [
        f"Supported overtone count {harmonic} of 4.",
        f"Median spectral flux {flux:.3f}.",
        f"Median spectral flatness {feats['flatness']:.3f}.",
    ]
    if anomaly:
        findings.append("Spectrum is unusually flat or weakly harmonic.")
    return {
        "agent": "spectral",
        "summary": "Spectral anomaly noted." if anomaly else "Spectrum is consistent with ordinary speech.",
        "findings": findings,
        "evidence": {
            "harmonic_support": harmonic,
            "median_flux": round(flux, 4),
            "flatness": round(feats["flatness"], 4),
            "anomaly": anomaly,
        },
        "vote": "anomaly" if anomaly else "ordinary",
    }


def _pitch_track(frames, active):
    pitch = np.full(len(frames), np.nan)
    lags = np.arange(32, 200)
    for i, frame in enumerate(frames):
        if not active[i]:
            continue
        x = frame - frame.mean()
        corr = np.correlate(x, x, mode="full")[len(x) - 1 :]
        if corr[0] <= 1e-8:
            continue
        region = corr[lags]
        lag = int(lags[int(np.argmax(region))])
        if corr[lag] / corr[0] >= 0.45:
            pitch[i] = SR / lag
    return pitch


def temporal_agent(samples, feats=None):
    feats = feats or frame_features(samples)
    db = feats["db"]
    active = db > (np.percentile(db, 95) - 25.0)
    pitch = _pitch_track(feats["frames"], active)
    voiced = pitch[np.isfinite(pitch)]
    pauses = 0
    run = 0
    for flag in active:
        if not flag:
            run += 1
        elif run:
            if run >= 8:
                pauses += 1
            run = 0
    span = None
    if len(voiced) >= 8:
        low, high = np.percentile(voiced, [10, 90])
        if low > 0:
            span = float(12.0 * np.log2(high / low))
    flat_prosody = span is not None and span < 2.0 and len(voiced) > 20
    findings = [
        f"Internal pauses {pauses}.",
        f"Voiced frames {int(np.isfinite(pitch).sum())}.",
    ]
    if span is not None:
        findings.append(f"Pitch span {span:.2f} semitones.")
    if flat_prosody:
        findings.append("Pitch movement is unusually narrow.")
    findings.append("Phonetic content was not transcribed; timing and pitch are used as phonetic proxies.")
    return {
        "agent": "temporal",
        "summary": "Prosody is unusually flat." if flat_prosody else "Timing and pitch were measured.",
        "findings": findings,
        "evidence": {
            "pause_count": pauses,
            "voiced_frames": int(np.isfinite(pitch).sum()),
            "pitch_span_semitones": None if span is None else round(span, 3),
            "flat_prosody": flat_prosody,
        },
        "vote": "anomaly" if flat_prosody else "ordinary",
    }


def voice_agent(samples, feats=None):
    feats = feats or frame_features(samples)
    db = feats["db"]
    active = db > (np.percentile(db, 95) - 25.0)
    pitch = _pitch_track(feats["frames"], active)
    voiced_idx = np.flatnonzero(np.isfinite(pitch))
    jitter = None
    shimmer = None
    hnr = None
    if len(voiced_idx) >= 6:
        p = pitch[voiced_idx]
        jitter = float(np.mean(np.abs(np.diff(p))) / max(np.mean(p), 1e-6))
        amp = feats["rms"][voiced_idx]
        shimmer = float(np.mean(np.abs(np.diff(amp))) / max(np.mean(amp), 1e-6))
        # Autocorrelation peak as a harmonic-to-noise proxy.
        peaks = []
        for i in voiced_idx[:80]:
            frame = feats["frames"][i]
            x = frame - frame.mean()
            corr = np.correlate(x, x, mode="full")[len(x) - 1 :]
            lag = int(np.clip(round(SR / pitch[i]), 32, 200))
            if corr[0] > 1e-8:
                peaks.append(float(corr[lag] / corr[0]))
        if peaks:
            hnr = float(np.median(peaks))
    # Breath-like events: short unvoiced active regions between voiced regions.
    breaths = 0
    voiced_mask = np.isfinite(pitch)
    i = 0
    while i < len(voiced_mask):
        if active[i] and not voiced_mask[i]:
            j = i
            while j < len(voiced_mask) and active[j] and not voiced_mask[j]:
                j += 1
            if 3 <= (j - i) <= 25:
                breaths += 1
            i = j
        else:
            i += 1
    anomaly = (jitter is not None and jitter < 0.004 and shimmer is not None and shimmer < 0.02) or (
        hnr is not None and hnr > 0.95
    )
    findings = [f"Breath-like unvoiced bursts {breaths}."]
    if jitter is not None:
        findings.append(f"Pitch jitter proxy {jitter:.4f}.")
    if shimmer is not None:
        findings.append(f"Amplitude shimmer proxy {shimmer:.4f}.")
    if hnr is not None:
        findings.append(f"Periodicity peak {hnr:.3f}.")
    if anomaly:
        findings.append("Voice is unusually steady or periodic.")
    if breaths == 0 and feats["duration_seconds"] >= 2.0:
        findings.append("No breath-like burst was found in a recording long enough to contain one.")
    return {
        "agent": "voice",
        "summary": "Voice-quality anomaly noted." if anomaly else "Voice quality and breath cues were measured.",
        "findings": findings,
        "evidence": {
            "jitter": None if jitter is None else round(jitter, 5),
            "shimmer": None if shimmer is None else round(shimmer, 5),
            "periodicity": None if hnr is None else round(hnr, 4),
            "breath_bursts": breaths,
            "anomaly": anomaly,
        },
        "vote": "anomaly" if anomaly else "ordinary",
    }


def segments_agent(samples, feats=None):
    feats = feats or frame_features(samples)
    db = feats["db"]
    # One-second blocks. A large change in level or flatness is a candidate boundary.
    block = max(1, int(round(SR / HOP)))
    n = len(db) // block
    boundaries = []
    if n >= 2:
        levels = [float(np.median(db[i * block : (i + 1) * block])) for i in range(n)]
        for i in range(1, n):
            if abs(levels[i] - levels[i - 1]) >= 12.0:
                boundaries.append(round(i * block * HOP / SR, 3))
    findings = [f"{n} one-second blocks examined.", f"{len(boundaries)} level-change boundaries."]
    if boundaries:
        findings.append("Candidate boundaries at " + ", ".join(f"{t:.2f} s" for t in boundaries[:8]) + ".")
    findings.append("Clip-level detectors do not themselves mark edit times.")
    return {
        "agent": "segments",
        "summary": f"{len(boundaries)} candidate boundaries.",
        "findings": findings,
        "evidence": {"blocks": n, "boundary_seconds": boundaries, "disagree": len(boundaries) >= 3},
        "vote": "split" if len(boundaries) >= 3 else "stable",
    }


def embedded_agent(samples, stream):
    x = np.asarray(samples, dtype=np.float32)
    # Narrow-band tone: a watermark-like peak far above the local spectrum.
    spec = np.abs(np.fft.rfft(x[: min(len(x), SR * 4)] * np.hanning(min(len(x), SR * 4)))) + 1e-12
    peak = float(spec.max() / np.median(spec))
    tone = peak > 80.0
    # 16-bit least-significant-bit imbalance, only meaningful for integer PCM.
    pcm = np.clip(np.rint(x * 32767.0), -32768, 32767).astype(np.int32)
    lsb = float(np.mean(pcm & 1))
    lsb_bias = abs(lsb - 0.5) > 0.08
    software = (stream.get("software") or "").lower()
    signature = any(token in software for token in ("synth", "tts", "eleven", "watermark", "c2pa"))
    # A speech harmonic also makes a strong spectral peak, and decoded audio
    # does not preserve a reliable least-significant-bit watermark. Only a
    # generator or watermark tag is treated as an embedded mark.
    found = bool(signature)
    findings = [
        f"Strongest spectral peak ratio {peak:.1f}.",
        f"Least-significant-bit one-fraction {lsb:.3f}.",
    ]
    if signature:
        findings.append("A software tag contains a synthesis or watermark word.")
    if not found:
        findings.append("No watermark, signature tone, or generator tag was found.")
    return {
        "agent": "embedded",
        "summary": "Embedded mark found." if found else "No embedded mark found.",
        "findings": findings,
        "evidence": {
            "peak_ratio": round(peak, 3),
            "lsb_one_fraction": round(lsb, 4),
            "signature_tag": signature,
            "mark_found": found,
        },
        "vote": "mark" if found else "none",
    }


def run_acoustic_agents(samples, stream):
    """Run every specialist except detection. Detection needs the seven scores."""
    feats = frame_features(samples)
    return {
        "metadata": metadata_agent(samples, stream),
        "quality": quality_agent(samples, stream, feats),
        "spectral": spectral_agent(samples, feats),
        "temporal": temporal_agent(samples, feats),
        "voice": voice_agent(samples, feats),
        "segments": segments_agent(samples, feats),
        "embedded": embedded_agent(samples, stream),
        "_feats_weak": None,
    }
