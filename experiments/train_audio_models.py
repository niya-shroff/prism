"""Phase 6 Audio Model Training: Train and calibrate audio decision head using Hugging Face CLAP."""

import time
from pathlib import Path

import numpy as np
import torch

from prism.decision.calibration import TemperatureScaler, compute_brier, compute_ece
from prism.perception.audio import (
    AUDIO_MOODS,
    AUDIO_MOOD_PROMPTS,
    ClapAudioEmbedder,
    synthesize_canonical_wav,
)

ROOT = Path(__file__).resolve().parent.parent
AUDIO_TRAIN_DIR = ROOT / "data" / "audio_train"
AUDIO_TRAIN_DIR.mkdir(parents=True, exist_ok=True)


def generate_audio_dataset(n_samples_per_mood: int = 5) -> list[tuple[Path, int]]:
    """Synthesize diverse audio variations for each mood to train and calibrate decision heads."""
    dataset = []
    for idx, mood in enumerate(AUDIO_MOODS):
        for i in range(n_samples_per_mood):
            wav_path = AUDIO_TRAIN_DIR / f"{mood}_{i}.wav"
            # Synthesize slight variations in duration and modulation
            dur = 2.5 + 0.3 * i
            synthesize_canonical_wav(wav_path, mood=mood, duration_s=dur)
            dataset.append((wav_path, idx))
    return dataset


def main() -> None:
    print("Initializing Hugging Face CLAP Audio Embedder...")
    embedder = ClapAudioEmbedder()
    if not embedder.available:
        print("CLAP local cache not found, skipping deep neural training.")
        return

    print("Generating audio training samples...")
    train_samples = generate_audio_dataset(n_samples_per_mood=6)
    test_samples = generate_audio_dataset(n_samples_per_mood=4)

    print(f"Extracting CLAP 512-d embeddings for {len(train_samples)} training and {len(test_samples)} test tracks...")
    t0 = time.perf_counter()
    X_train = np.stack([embedder.encode_audio(p) for p, _ in train_samples])
    y_train = np.array([y for _, y in train_samples])

    X_test = np.stack([embedder.encode_audio(p) for p, _ in test_samples])
    y_test = np.array([y for _, y in test_samples])
    extract_time = time.perf_counter() - t0
    print(f"Feature extraction completed in {extract_time:.2f}s.")

    # 1. Zero-shot CLAP text-audio classification
    t_zs = time.perf_counter()
    txt_embs = embedder.encode_text([AUDIO_MOOD_PROMPTS[m] for m in AUDIO_MOODS])
    zs_logits = (X_test @ txt_embs.T) * 20.0
    e = np.exp(zs_logits - zs_logits.max(axis=-1, keepdims=True))
    zs_probs = e / e.sum(axis=-1, keepdims=True)
    zs_acc = float((zs_probs.argmax(axis=1) == y_test).mean())
    print(f"CLAP Zero-Shot Audio Mood Accuracy: {zs_acc * 100:.1f}%, ECE: {compute_ece(zs_probs, y_test):.4f}")

    # 2. Train WiSE-FT Residual Audio Decision Head
    Xt = torch.from_numpy(X_train).float()
    yt = torch.from_numpy(y_train).long()
    W_zs = torch.from_numpy(txt_embs * 20.0).float()

    W_delta = torch.zeros((len(AUDIO_MOODS), 512), requires_grad=True)
    b_delta = torch.zeros((len(AUDIO_MOODS),), requires_grad=True)
    opt = torch.optim.AdamW([W_delta, b_delta], lr=0.05, weight_decay=0.08)

    t_fit = time.perf_counter()
    for _ in range(300):
        opt.zero_grad()
        logits = (Xt @ W_zs.T) + (Xt @ W_delta.T + b_delta)
        loss = torch.nn.functional.cross_entropy(logits, yt)
        loss.backward()
        opt.step()
    fit_ms = (time.perf_counter() - t_fit) * 1000.0

    # Evaluate on test audio
    test_logits = (X_test @ (txt_embs * 20.0).T) + (X_test @ W_delta.detach().numpy().T + b_delta.detach().numpy())
    scaler = TemperatureScaler()
    train_logits = (X_train @ (txt_embs * 20.0).T) + (X_train @ W_delta.detach().numpy().T + b_delta.detach().numpy())
    scaler.fit(train_logits, y_train)

    cal_probs = scaler.predict_probs(test_logits)
    acc_adapted = float((cal_probs.argmax(axis=1) == y_test).mean())
    ece_adapted = compute_ece(cal_probs, y_test)
    brier_adapted = compute_brier(cal_probs, y_test)

    print(f"Trained Calibrated Residual Audio Head in {fit_ms:.1f}ms:")
    print(f"  Test Accuracy: {acc_adapted * 100:.1f}%")
    print(f"  ECE: {ece_adapted:.4f}")
    print(f"  Brier Score: {brier_adapted:.4f}")
    print(f"  Calibrated Temperature: {scaler.temperature:.3f}")

    # Save trained head weights for inference
    weights_path = ROOT / "data" / "audio_head_weights.npz"
    np.savez(
        weights_path,
        W=(W_zs + W_delta).detach().numpy(),
        b=b_delta.detach().numpy(),
        temperature=scaler.temperature,
    )
    print(f"Saved trained audio head to {weights_path}")


if __name__ == "__main__":
    main()
