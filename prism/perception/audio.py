"""Phase 6 Audio Perception: deterministic WAV metadata & energy descriptors."""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np
from pydantic import BaseModel


class AudioMetrics(BaseModel):
    """Objective audio properties for music intelligence (Phase 6)."""

    duration_s: float
    sample_rate: int
    channels: int
    rms_energy: float
    zero_crossing_rate: float


def inspect_wav(path: Path | str) -> AudioMetrics:
    p = Path(path)
    with wave.open(str(p), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        n_frames = wf.getnframes()
        sw = wf.getsampwidth()
        raw = wf.readframes(n_frames)

    dtype = np.int16 if sw == 2 else np.uint8
    samples = np.frombuffer(raw, dtype=dtype).astype(np.float32)
    if sw == 2:
        samples /= 32768.0
    else:
        samples = (samples - 128.0) / 128.0
    if ch > 1:
        samples = samples.reshape(-1, ch).mean(axis=1)

    rms = float(np.sqrt(np.mean(samples ** 2))) if len(samples) else 0.0
    zcr = float(np.mean(np.abs(np.diff(np.signbit(samples))))) if len(samples) > 1 else 0.0
    return AudioMetrics(
        duration_s=round(n_frames / max(sr, 1), 3),
        sample_rate=sr,
        channels=ch,
        rms_energy=round(rms, 5),
        zero_crossing_rate=round(zcr, 5),
    )
