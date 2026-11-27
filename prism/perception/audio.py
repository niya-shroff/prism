"""Phase 6 Audio Perception: WAV inspection, spectral metrics, and mood descriptors."""

from __future__ import annotations

import math
import struct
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
    spectral_centroid: float


def inspect_wav(path: Path | str) -> AudioMetrics:
    """Read a WAV file and extract objective energy, tempo, and spectral metrics."""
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

    # Fast Fourier Transform for spectral centroid (brightness/pitch center)
    if len(samples) >= 512:
        fft_vals = np.abs(np.fft.rfft(samples[:4096]))
        freqs = np.fft.rfftfreq(min(len(samples), 4096), 1.0 / max(sr, 1))
        sum_fft = float(np.sum(fft_vals))
        centroid = float(np.sum(freqs * fft_vals) / sum_fft) if sum_fft > 1e-8 else 0.0
    else:
        centroid = 0.0

    return AudioMetrics(
        duration_s=round(n_frames / max(sr, 1), 3),
        sample_rate=sr,
        channels=ch,
        rms_energy=round(rms, 5),
        zero_crossing_rate=round(zcr, 5),
        spectral_centroid=round(centroid, 1),
    )


def estimate_audio_mood(metrics: AudioMetrics) -> dict[str, float]:
    """Derive calibrated mood distribution from objective audio features."""
    rms = metrics.rms_energy
    zcr = metrics.zero_crossing_rate
    centroid = metrics.spectral_centroid

    # Calibrated mood scores:
    # 1. serene_minimal: low energy, low zero crossing, warm lower frequencies
    s_serene = max(0.0, 1.0 - 4.0 * rms) * max(0.0, 1.0 - 8.0 * zcr)
    # 2. cinematic_melancholic: moderate energy, dark/warm spectral centroid
    s_melancholic = (1.0 if (0.05 <= rms <= 0.35) else 0.2) * (1.0 if centroid < 1200 else 0.3)
    # 3. dramatic_tense: heavy contrast/energy, low-frequency rumble or sudden dynamics
    s_dramatic = (1.0 if rms > 0.30 else 0.3) * (1.0 if (zcr > 0.08 or centroid < 600) else 0.3)
    # 4. joyful_vibrant: bright high centroid, brisk rhythm (higher ZCR)
    s_vibrant = (1.0 if rms > 0.20 else 0.2) * (1.0 if (centroid > 1000 and zcr > 0.06) else 0.2)

    raw = np.array([s_melancholic, s_vibrant, s_serene, s_dramatic], dtype=np.float32)
    probs = raw / max(float(raw.sum()), 1e-6)

    return {
        "cinematic_melancholic": round(float(probs[0]), 4),
        "joyful_vibrant": round(float(probs[1]), 4),
        "serene_minimal": round(float(probs[2]), 4),
        "dramatic_tense": round(float(probs[3]), 4),
    }


def synthesize_canonical_wav(path: Path | str, mood: str, duration_s: float = 3.0) -> None:
    """Generate canonical synthetic soundtrack WAV files for deterministic offline testing."""
    sr = 16000
    n_samples = int(sr * duration_s)
    t = np.linspace(0, duration_s, n_samples, endpoint=False)

    if mood == "cinematic_melancholic":
        # Minor key slow chords (A minor: 220Hz, 261.63Hz, 329.63Hz) with slow tremolo
        wave_data = 0.4 * np.sin(2 * np.pi * 220 * t) + 0.3 * np.sin(2 * np.pi * 261.63 * t) + 0.2 * np.sin(2 * np.pi * 329.63 * t)
        wave_data *= (0.7 + 0.3 * np.sin(2 * np.pi * 0.5 * t))
    elif mood == "serene_minimal":
        # Pure soft low-amplitude sine drone (174.61Hz, F3)
        wave_data = 0.15 * np.sin(2 * np.pi * 174.61 * t)
    elif mood == "joyful_vibrant":
        # Bright major chords with brisk rhythmic modulation (C major arpeggios: 523Hz, 659Hz, 784Hz)
        wave_data = 0.4 * np.sin(2 * np.pi * 523.25 * t) + 0.35 * np.sin(2 * np.pi * 659.25 * t)
        wave_data *= (0.5 + 0.5 * np.abs(np.sin(2 * np.pi * 4.0 * t)))
    elif mood == "dramatic_tense":
        # Low frequency rumble (55Hz, 82Hz) + dissonant tritone (116.54Hz)
        wave_data = 0.6 * np.sin(2 * np.pi * 55 * t) + 0.4 * np.sin(2 * np.pi * 82.41 * t) + 0.3 * np.sin(2 * np.pi * 116.54 * t)
    else:
        wave_data = 0.2 * np.sin(2 * np.pi * 440 * t)

    # Normalize and convert to 16-bit PCM
    wave_data = np.clip(wave_data, -1.0, 1.0)
    int16_data = (wave_data * 32767).astype(np.int16)

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(p), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(int16_data.tobytes())
