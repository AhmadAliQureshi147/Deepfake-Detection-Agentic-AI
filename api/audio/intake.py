"""Inspect original stream properties before resampling a separate working copy."""

from hashlib import sha256
from io import BytesIO

import numpy as np

FORMATS = {"wav", "mp3", "flac", "ogg", "mov", "aac", "matroska"}


def decode(raw):
    import av

    try:
        with av.open(BytesIO(raw), options={"protocol_whitelist": "pipe"}) as source:
            container = source.format.name.split(",")[0]
            if container not in FORMATS or len(source.streams.audio) != 1:
                raise ValueError("Upload a supported recording with one audio track.")
            if any(not (int(v.disposition) & 0x400) for v in source.streams.video):
                raise ValueError("Video analysis is not supported. Upload the audio track alone.")
            stream = source.streams.audio[0]
            tags = {**source.metadata, **stream.metadata}
            metadata = dict(container=source.format.name, codec=stream.codec_context.name,
                            sample_rate=stream.rate, channels=stream.channels,
                            bit_rate=stream.bit_rate or source.bit_rate,
                            sha256=sha256(raw).hexdigest(),
                            software={k: v[:160] for k, v in tags.items()
                                      if k.lower() in {"encoder", "software", "encoded_by", "generator"}})
            converter = av.AudioResampler(format="flt", layout="mono", rate=16000)
            chunks, count = [], 0
            for frame in source.decode(stream):
                if frame.is_corrupt:
                    raise ValueError("Damaged audio frame.")
                for output in converter.resample(frame):
                    count += output.samples
                    if count > 300 * 16000:
                        raise ValueError("Audio must be at most five minutes.")
                    chunks.append(output.to_ndarray().ravel())
            chunks.extend(f.to_ndarray().ravel() for f in converter.resample(None))
    except av.error.FFmpegError as exc:
        raise ValueError("Cannot decode this file. Upload a supported image or audio recording.") from exc
    samples = np.concatenate(chunks) if chunks else np.empty(0)
    if not 1600 <= samples.size <= 300 * 16000 or not np.isfinite(samples).all():
        raise ValueError("Expected 0.1–300 seconds of valid audio.")
    metadata["duration_ms"] = round(samples.size / 16)
    return samples, metadata
