"""Phase 6 Audio Perception: WAV metrics, Hugging Face CLAP embeddings, and mood classification."""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np
import torch
from pydantic import BaseModel

def _default_clap_cache_path() -> Path:
    snapshots_dir = Path.home() / ".cache" / "huggingface" / "hub" / "models--laion--clap-htsat-fused" / "snapshots"
    if snapshots_dir.exists():
        for child in sorted(snapshots_dir.iterdir()):
            if child.is_dir():
                return child
    return snapshots_dir


CLAP_CACHE_PATH = _default_clap_cache_path()

AUDIO_MOOD_PROMPTS = {
    "cinematic_melancholic": "cinematic atmospheric melancholic slow strings orchestral score",
    "joyful_vibrant": "bright joyful vibrant upbeat rhythmic energetic music",
    "serene_minimal": "calm peaceful serene minimal ambient nature drone",
    "dramatic_tense": "dramatic intense dark tense cinematic percussion and low brass",
}
AUDIO_MOODS = list(AUDIO_MOOD_PROMPTS.keys())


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


def read_wav_samples(path: Path | str, target_sr: int = 48000) -> tuple[np.ndarray, int]:
    """Read raw float32 audio samples from a WAV file."""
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

    # Basic resample to 48kHz if required for CLAP
    if sr != target_sr and len(samples) > 0:
        indices = np.linspace(0, len(samples) - 1, int(len(samples) * target_sr / sr))
        samples = np.interp(indices, np.arange(len(samples)), samples).astype(np.float32)
        sr = target_sr

    return samples, sr


class ClapAudioEmbedder:
    """Extracts 512-d cross-modal semantic embeddings using local Hugging Face CLAP."""

    def __init__(self, model_path: Path | str = CLAP_CACHE_PATH):
        self.model_name = "laion-clap-htsat-fused"
        self.model_path = Path(model_path)
        self._model = None
        self._processor = None
        self.available = self.model_path.exists()

    def _ensure_loaded(self):
        if not self.available:
            return None, None
        if self._model is None:
            from transformers import ClapModel, ClapProcessor

            self._model = ClapModel.from_pretrained(str(self.model_path), local_files_only=True)
            self._processor = ClapProcessor.from_pretrained(str(self.model_path), local_files_only=True)
            self._model.eval()
        return self._model, self._processor

    def encode_audio(self, path: Path | str) -> np.ndarray:
        model, processor = self._ensure_loaded()
        if model is None:
            return np.zeros((512,), dtype=np.float32)

        samples, sr = read_wav_samples(path, target_sr=48000)
        inputs = processor(audio=samples, return_tensors="pt", sampling_rate=sr)
        with torch.no_grad():
            emb = model.get_audio_features(**inputs).pooler_output
            norm = emb.norm(dim=-1, keepdim=True).clamp(min=1e-8)
            vec = (emb / norm).cpu().numpy()[0]
        return vec.astype(np.float32)

    def encode_text(self, texts: list[str]) -> np.ndarray:
        model, processor = self._ensure_loaded()
        if model is None:
            return np.zeros((len(texts), 512), dtype=np.float32)

        inputs = processor(text=texts, return_tensors="pt", padding=True)
        with torch.no_grad():
            emb = model.get_text_features(**inputs).pooler_output
            norm = emb.norm(dim=-1, keepdim=True).clamp(min=1e-8)
            vec = (emb / norm).cpu().numpy()
        return vec.astype(np.float32)

    def predict_mood(self, path: Path | str) -> dict[str, float]:
        """Classify audio mood via trained residual CLAP decision head or zero-shot scoring."""
        if not self.available:
            metrics = inspect_wav(path)
            return estimate_audio_mood(metrics)

        audio_vec = self.encode_audio(path)
        weights_path = Path(__file__).resolve().parent.parent.parent / "data" / "audio_head_weights.npz"
        if weights_path.exists():
            data = np.load(weights_path)
            W = data["W"]
            b = data["b"]
            T = float(data.get("temperature", 1.0))
            raw_logits = (W @ audio_vec) + b
            scaled = raw_logits / max(T, 0.05)
            e = np.exp(scaled - scaled.max())
            probs = e / e.sum()
        else:
            prompts = [AUDIO_MOOD_PROMPTS[m] for m in AUDIO_MOODS]
            text_vecs = self.encode_text(prompts)
            sims = (text_vecs @ audio_vec) * 20.0
            e = np.exp(sims - sims.max())
            probs = e / e.sum()

        return {AUDIO_MOODS[i]: round(float(probs[i]), 4) for i in range(len(AUDIO_MOODS))}


def estimate_audio_mood(metrics: AudioMetrics) -> dict[str, float]:
    """Heuristic fallback for mood distribution from objective physical features."""
    rms = metrics.rms_energy
    zcr = metrics.zero_crossing_rate
    centroid = metrics.spectral_centroid

    s_serene = max(0.0, 1.0 - 4.0 * rms) * max(0.0, 1.0 - 8.0 * zcr)
    s_melancholic = (1.0 if (0.05 <= rms <= 0.35) else 0.2) * (1.0 if centroid < 1200 else 0.3)
    s_dramatic = (1.0 if rms > 0.30 else 0.3) * (1.0 if (zcr > 0.08 or centroid < 600) else 0.3)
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
        wave_data = 0.4 * np.sin(2 * np.pi * 220 * t) + 0.3 * np.sin(2 * np.pi * 261.63 * t) + 0.2 * np.sin(2 * np.pi * 329.63 * t)
        wave_data *= (0.7 + 0.3 * np.sin(2 * np.pi * 0.5 * t))
    elif mood == "serene_minimal":
        wave_data = 0.15 * np.sin(2 * np.pi * 174.61 * t)
    elif mood == "joyful_vibrant":
        wave_data = 0.4 * np.sin(2 * np.pi * 523.25 * t) + 0.35 * np.sin(2 * np.pi * 659.25 * t)
        wave_data *= (0.5 + 0.5 * np.abs(np.sin(2 * np.pi * 4.0 * t)))
    elif mood == "dramatic_tense":
        wave_data = 0.6 * np.sin(2 * np.pi * 55 * t) + 0.4 * np.sin(2 * np.pi * 82.41 * t) + 0.3 * np.sin(2 * np.pi * 116.54 * t)
    else:
        wave_data = 0.2 * np.sin(2 * np.pi * 440 * t)

    wave_data = np.clip(wave_data, -1.0, 1.0)
    int16_data = (wave_data * 32767).astype(np.int16)

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(p), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(int16_data.tobytes())
