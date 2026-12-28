"""Descriptive acoustic checks on original mono 16 kHz PCM, not authenticity tests."""

from __future__ import annotations

import base64
import io

import numpy as np
from PIL import Image, ImageDraw
from scipy import fft, signal

SR = 16000
HOP = 320
DT = HOP / SR
NFFT = 512
WINDOW = np.hanning(HOP).astype("f")
WIDTH, HEIGHT = 720, 192


def _result(summary, findings, limitations, evidence, charts=None):
    return dict(summary=summary, findings=findings, limitations=limitations,
                evidence=evidence, charts=charts or {})


def _db(amplitude):
    return 20 * np.log10(np.maximum(amplitude, 1e-6))


def _frames(samples):
    """Non-overlapping frames; include the final partial frame in activity counts."""
    x = np.asarray(samples, dtype=np.float32)
    frames = np.pad(x, (0, -len(x) % HOP)).reshape(-1, HOP)
    levels = _db(np.sqrt(np.einsum("ij,ij->i", frames, frames) / HOP))
    threshold = max(-55, float(np.percentile(levels, 95)) - 35)
    return frames, levels, levels > threshold


def _spectra(frames):
    for i in range(0, len(frames), 256):
        yield fft.rfft(frames[i:i + 256] * WINDOW, n=NFFT)


def _plot(data, seconds, low, high, units):
    """Render a series or frequency-by-time matrix with a common time axis."""
    image = Image.new("RGB", (WIDTH + 82, HEIGHT + 58), "#101925")
    draw = ImageDraw.Draw(image)
    left, top = 58, 24
    draw.text((left, 4), units, fill="white")
    for f in (0, .25, .5, .75, 1):
        y = top + round(f * HEIGHT)
        draw.line((left, y, left + WIDTH, y), fill="#344252")
        draw.text((4, y - 6), f"{high - f * (high - low):g}", fill="white")
        x = left + round(f * WIDTH)
        draw.text((x - 15, top + HEIGHT + 7), f"{seconds * f:.2f}s", fill="white")
    if data.ndim == 2:
        db = _db(data[::-1] / max(float(data.max()), 1e-9))
        colors = np.array([[15, 21, 44], [61, 50, 134], [188, 59, 109],
                           [246, 145, 58], [255, 249, 182]])
        rgb = np.stack([np.interp(db, np.linspace(-80, 0, 5), c) for c in colors.T], -1)
        image.paste(Image.fromarray(rgb.astype("uint8")).resize((WIDTH, HEIGHT)), (left, top))
    else:
        # Preserve short excursions even when many frames share a pixel.
        previous = None
        for i, values in enumerate(np.array_split(data, min(WIDTH, len(data)))):
            values = values[np.isfinite(values)]
            if not values.size:
                previous = None
                continue
            x = left + round((i + .5) * WIDTH / min(WIDTH, len(data)))
            ys = top + HEIGHT * np.clip((high - values) / (high - low), 0, 1)
            draw.line((x, float(ys.min()), x, float(ys.max())), fill="#62e6dc", width=2)
            point = (x, float(ys.mean()))
            if previous:
                draw.line([previous, point], fill="#62e6dc", width=2)
            previous = point
    out = io.BytesIO()
    image.save(out, format="PNG")
    return base64.b64encode(out.getvalue()).decode("ascii")


def _positive_int(value):
    try:
        return max(0, int(value))
    except (TypeError, ValueError, OverflowError):
        return 0


def quality(samples, metadata):
    """Set metadata['compare_highpass'] to True for a separate rumble-filter comparison."""
    frames, levels, active = _frames(samples)
    seconds = len(samples) / SR
    active_seconds = float(active.sum()) * DT - (len(frames) * DT - seconds if active[-1] else 0)
    clipped = float(np.count_nonzero(np.abs(frames) >= .999) / len(samples))
    floor, loud = map(float, np.percentile(levels, [10, 90]))
    snr = loud - floor if loud > -55 and floor > -100 else None
    power = sum((np.abs(z) ** 2).sum(axis=0, dtype="d") for z in _spectra(frames))
    cumulative = power.cumsum()
    bandwidth = int(np.searchsorted(cumulative, .99 * cumulative[-1]) * SR / NFFT)

    # Inspect the 60-200 ms tail after isolated >10 dB drops.
    drops = np.flatnonzero((np.diff(levels) < -10) & active[:-1])
    tails = [float(np.median(levels[i+3:i+11]) - levels[i]) for i in drops
             if i + 10 < len(levels) and levels[i+1:i+11].max() < levels[i] - 8]
    tail = float(np.median(tails)) if tails else None
    codec = str(metadata.get("codec") or "unknown").lower()
    rate = _positive_int(metadata.get("bit_rate"))
    source_sr = _positive_int(metadata.get("sample_rate"))
    lossy = codec in {"aac", "mp3", "mp2", "opus", "vorbis", "ac3", "amr_nb", "amr_wb", "wmav2"}
    findings = []
    if lossy:
        findings.append(f"{codec} indicates lossy coding; compression may alter fine detail.")
    if 0 < rate < 48000:
        findings.append("Low reported bitrate (<48 kb/s); coding artifacts are possible.")
    # 16 kHz speech often keeps 99% of its energy near 3 kHz. Only a hard low-pass is reported.
    if 0 < source_sr <= 8000 or 0 < bandwidth < 1800:
        findings.append("Limited high-frequency content; source, filtering or transcoding can explain this.")
    if clipped > .001:
        findings.append(f"{clipped:.2%} of samples approach full scale; check for clipping.")
    if active_seconds < 0.5:
        findings.append("Less than half a second of active signal.")
    if active_seconds < seconds / 2:
        findings.append("More than half the recording is quiet.")
    if snr is not None and snr < 8:
        findings.append("Little level contrast; steady sound and high background noise can both cause this.")
    if tail is not None and tail > -20:
        findings.append("Persistent sound after level drops could reflect reverberation or background audio.")
    evidence = dict(duration_seconds=seconds, active_seconds=round(active_seconds, 5),
                    unreliable=bool(active_seconds < 0.5 or clipped > .02 or loud < -45),
                    quiet_fraction=round(1 - active_seconds / seconds, 5),
                    clipping_fraction=clipped, noise_floor_dbfs=floor, snr_proxy_db=snr,
                    bandwidth_99_hz=bandwidth, median_tail_relative_db=tail,
                    tail_count=len(tails), lossy_codec_hint=lossy, bit_rate=rate or None)
    if metadata.get("compare_highpass") is True:
        sos = signal.butter(2, 80, "highpass", fs=SR, output="sos").astype("f")
        filtered = signal.sosfilt(sos, samples)
        _, comparison, _ = _frames(filtered)
        evidence["highpass_80hz_comparison"] = {
            "noise_floor_change_db": float(np.percentile(comparison, 10) - floor),
            "loud_level_change_db": float(np.percentile(comparison, 90) - loud),
        }
    band = f"99% energy at or below {bandwidth} Hz" if cumulative[-1] else "no measurable energy"
    return _result(f"{active_seconds:.2f} s active out of {seconds:.2f} s; {band}.",
                   findings, ["Activity is level-based, not speech detection. SNR uses the 90th–10th "
                              "percentile level gap; digital silence or no quiet baseline limits it.",
                              "Decay is not a room measurement. Codec and bandwidth cannot establish "
                              "re-encoding history. Only original decoded audio was measured."], evidence)


def _mel_filters():
    edges = 700 * np.expm1(np.linspace(0, np.log1p(SR / 1400), 65))
    f = fft.rfftfreq(NFFT, 1 / SR)
    slopes = (f - edges[:-1, None]) / np.diff(edges)[:, None]
    return np.maximum(0, np.minimum(slopes[:-1], 1 - slopes[1:])).astype("f")


def _phase_error(z):
    """Magnitude-weighted second phase difference, in radians, for stable bins."""
    a, b, c = z[:-2], z[1:-1], z[2:]
    weight = np.minimum(np.minimum(np.abs(a), np.abs(b)), np.abs(c))
    delta = np.abs(np.angle((c * b.conj()) * (a * b.conj())))
    return (delta * weight).sum(1) / np.maximum(weight.sum(1), 1e-9)


def spectral(samples, metadata):
    frames, _, active = _frames(samples)
    cols = min(WIDTH, len(frames))
    image = np.zeros((cols, NFFT // 2 + 1), dtype="f")
    flux, phase, harmonic = [], [], []
    offset = 0
    prev = np.empty((0, image.shape[1]), dtype="complex64")
    for block in _spectra(frames):
        z = np.concatenate((prev, block))
        mag = np.abs(z)
        indices = np.arange(offset, offset + len(block))
        np.maximum.at(image, indices * cols // len(frames), mag[len(prev):])
        unit = mag / np.maximum(np.linalg.norm(mag, axis=1, keepdims=True), 1e-8)
        mask = active[offset - len(prev):offset + len(block)]
        pairs = mask[1:] & mask[:-1]
        steps = np.linalg.norm(np.diff(unit, axis=0), axis=1)
        start = max(0, len(prev) - 1)
        flux.extend(steps[start:][pairs[start:]])
        phase.extend(_phase_error(z)[pairs[1:] & mask[:-2]])
        # Harmonic support above the strongest 94-500 Hz peak, excluding that peak.
        rows = mag[len(prev):][active[indices]]
        fundamental = rows[:, 3:17].argmax(1) + 3
        bins = fundamental[:, None, None] * np.arange(2, 7)[:, None] + np.arange(-1, 2)
        peaks = np.take_along_axis(rows[:, None, :], bins, axis=2).max(2)
        harmonic.extend((peaks > rows.max(1, keepdims=True) * .1).sum(1))
        prev = z[-2:]
        offset += len(block)
    seconds = len(samples) / SR
    mel = np.sqrt(_mel_filters() @ (image.T ** 2))
    charts = {"STFT spectrogram": _plot(image.T, seconds, 0, 8000, "Hz | relative magnitude -80 to 0 dB"),
              "Mel spectrogram": _plot(mel, seconds, 0, 63, "Mel band | relative magnitude -80 to 0 dB")}
    evidence = dict(median_flux=float(np.median(flux)) if flux else None,
                    median_phase_error_rad=float(np.median(phase)) if phase else None,
                    mean_supported_harmonics=float(np.mean(harmonic)) if harmonic else None)
    findings = [f"Mean {np.mean(harmonic):.2f} of five overtone regions above -20 dB relative to frame peak."] if harmonic else []
    return _result(f"Analyzed {len(frames)} 20 ms spectra; {int(active.sum())} active frames.",
                   findings, ["Harmonic support assumes a dominant low-frequency fundamental. Flux "
                              "and phase variation also respond to natural transients and codecs.",
                              "Plots pool spectral peaks over time for long clips."], evidence, charts)


def _times(indices, gap=5, limit=20):
    selected = []
    for i in indices:
        if not selected or i - selected[-1] >= gap:
            selected.append(int(i))
            if len(selected) == limit:
                break
    return [round(i * DT, 3) for i in selected]


def _repeats(samples):
    """Anchor at local peaks so copied intervals need not start on frame boundaries."""
    seen, matches = {}, []
    length = SR // 5
    last = -length
    for start in range(0, len(samples) - length, SR // 20):
        pos = start + int(np.abs(samples[start:start + SR // 20]).argmax())
        if pos - last < length or pos + length > len(samples) or abs(samples[pos]) < .01:
            continue
        key = hash(samples[pos:pos + length].tobytes())
        first = seen.setdefault(key, pos)
        if pos - first >= length and np.array_equal(samples[first:first + length], samples[pos:pos + length]):
            matches.append([first / SR, pos / SR])
            last = pos
            if len(matches) == 10:
                break
    return matches


def temporal(samples, metadata):
    _, levels, active = _frames(samples)
    edges = np.flatnonzero(np.diff(np.r_[False, ~active, False])).reshape(-1, 2)
    pauses = [[round(a * DT, 3), round(b * DT, 3)] for a, b in edges
              if a > 0 and b < len(active) and b - a >= 8]
    jumps = np.flatnonzero((np.abs(np.diff(levels)) > 18) & (active[:-1] | active[1:])) + 1
    repeats = _repeats(samples)
    evidence = dict(pause_count=len(pauses), pauses_seconds=pauses[:20],
                    level_step_count=int(len(jumps)), abrupt_seconds=_times(jumps),
                    repeated_pairs_seconds=repeats)
    findings = []
    if repeats:
        findings.append("Identical non-overlapping 200 ms waveform segments occur at the listed pairs.")
    return _result(f"{len(pauses)} internal pauses of at least 160 ms; {len(jumps)} level changes above 18 dB.",
                   findings, ["Pauses and steps can be natural. Peak-anchored repeats can miss altered "
                              "copies or match periodic audio. Lists show up to 20 events or 10 pairs."], evidence)


def prosody(samples, metadata):
    frames, levels, active = _frames(samples)
    pitch = np.full(len(frames), np.nan)
    # 40 ms autocorrelation, normalized for the energy of each overlapping pair.
    windows = np.lib.stride_tricks.sliding_window_view(frames.ravel(), 2 * HOP)[::HOP]
    lags = np.arange(32, 247)
    for i in range(0, len(windows), 256):
        block = windows[i:i + 256]
        x = block - block.mean(1, keepdims=True)
        corr = fft.irfft(np.abs(fft.rfft(x, n=1280)) ** 2)[:, lags]
        energy = np.pad(np.cumsum(x ** 2, axis=1, dtype="d"), ((0, 0), (1, 0)))
        norm = np.sqrt(energy[:, -lags - 1] * (energy[:, -1:] - energy[:, lags]))
        corr /= np.maximum(norm, 1e-8)
        peaks = (corr >= np.roll(corr, 1, 1)) & (corr >= np.roll(corr, -1, 1))
        valid = peaks & (corr >= np.maximum(.55, .9 * corr.max(1, keepdims=True)))
        voiced = valid.any(1) & active[i:i + len(block)]
        pitch[i + np.flatnonzero(voiced)] = SR / lags[valid.argmax(1)[voiced]]
    voiced_pitch = pitch[np.isfinite(pitch)]
    envelope = np.convolve(np.pad(np.maximum(levels, -70), 2, mode="edge"), np.ones(5) / 5, mode="valid")
    peaks, _ = signal.find_peaks(envelope, prominence=4, distance=6)
    peaks = peaks[active[peaks]]
    seconds = len(samples) / SR
    evidence = dict(pitch_median_hz=None, pitch_span_semitones=None,
                    periodic_fraction=float(len(voiced_pitch) / len(frames)),
                    energy_peaks_per_second=len(peaks) / seconds if seconds >= 1 else None,
                    median_peak_spacing_s=float(np.median(np.diff(peaks)) * DT) if len(peaks) > 1 else None)
    findings = []
    if len(voiced_pitch):
        low, median, high = np.percentile(voiced_pitch, [10, 50, 90])
        evidence.update(pitch_median_hz=float(median), pitch_span_semitones=float(12 * np.log2(high / low)))
        findings.append(f"Median periodic pitch {median:.0f} Hz; middle 80% ranges from {low:.0f} to {high:.0f} Hz.")
    charts = {"Pitch contour": _plot(pitch, seconds, 0, 500, "Estimated pitch (Hz)"),
              "Energy contour": _plot(levels, seconds, -120, 0, "RMS (dBFS)")}
    return _result(f"{len(voiced_pitch)} periodic frames and {len(peaks)} prominent energy peaks.",
                   findings, ["Pitch can track instruments, noise or octave errors. Energy peaks are a rhythm "
                              "proxy, not words or syllables. Gaps mean no reliable pitch estimate."], evidence, charts)


def splicing(samples, metadata):
    frames, levels, active = _frames(samples)
    # Compare the strongest sample jump to the frame's RMS change.
    diff = np.abs(np.diff(frames.ravel(), prepend=frames[0, 0])).reshape(frames.shape)
    diff.ravel()[len(samples):] = 0
    jumps = diff.max(1)
    baseline = np.sqrt(np.mean(diff ** 2, axis=1))
    suspicious = np.flatnonzero((jumps > .08) & (jumps > 10 * baseline))
    clicks = [float((i * HOP + diff[i].argmax()) / SR) for i in suspicious[:20]]

    phase, noise = [], []
    previous = None
    for block in _spectra(frames):
        z = block if previous is None else np.concatenate([previous, block])
        phase.extend(_phase_error(z))
        previous = block[-2:]
        noise.extend(np.median(np.abs(block[:, 8:]), axis=1))
    phase = np.asarray(phase)
    stable = active[:-2] & active[1:-1] & active[2:]
    phase_steps = np.flatnonzero(stable & (phase > 2.3)) + 1
    # Compare lower-quartile broadband textures in adjacent half-second windows.
    n = len(noise) // 25
    shifts = []
    if n >= 2:
        floor = np.percentile(_db(np.asarray(noise[:25*n])).reshape(n, 25), 25, axis=1)
        shifts = _times((np.flatnonzero(np.abs(np.diff(floor)) > 12) + 1) * 25)
    evidence = dict(sample_jump_seconds=clicks, phase_break_seconds=_times(phase_steps),
                    noise_floor_shift_seconds=shifts)
    # A broadband floor shift is usually a change in speech level, not an edit.
    findings = [f"{name} near {times[0]:.3f} s." for name, times in
                (("Sample discontinuity", clicks), ("Phase deviation", evidence["phase_break_seconds"])) if times]
    return _result("Possible edit boundaries for review." if findings else "No strong boundary cues found.",
                   findings, ["Transients, gating and changing rooms can cause these cues. A broadband floor "
                              "shift (>12 dB between 0.5 s windows) may reflect speech rather than room tone.",
                              "These candidates neither establish an edit nor distinguish synthesis from recording."],
                   evidence)
