"""Phase 1 Experiment 3: Hybrid Multimodal vs Text/Metadata Decision Comparison.

Evaluates:
1. OpenCLIP ViT-B-32 Zero-Shot (Vision only)
2. Objective Pixel & EXIF Metadata Decision Model (Deterministic metrics only)
3. Hybrid Multimodal Decision Head (Fused CLIP image embeddings + normalized objective metrics)
4. WiSE-FT Residual Zero-Shot + Probe (Optimized linear adapter)

Measures:
- Held-out Test Accuracy (full 32 test photos and Exp 1 14-photo subset)
- Expected Calibration Error (ECE)
- Brier Score
- Inference Latency per image (ms)
- Peak RSS Memory (MB)
"""

import csv
import json
import os
import statistics
import time
from pathlib import Path

import numpy as np
import open_clip
import psutil
import torch
from PIL import Image

from prism.evaluation.benchmark import compute_brier, compute_ece
from prism.perception.images import inspect_image

ROOT = Path(__file__).resolve().parent.parent
PHOTOS_DIR = ROOT / "data" / "photos"
CSV_PATH = ROOT / "data" / "photos_labels.csv"
OUT_JSON = ROOT / "experiments" / "exp03_results.json"

PROMPTS = {
    "abstract": "a photograph of abstract patterns, light trails, reflections, double exposures, or art installations",
    "animals": "a photograph of wildlife, birds, pets, or animals as the main subject",
    "cities": "a photograph of urban scenes, city streets, buildings, bridges, monuments, or architecture",
    "nature": "a photograph of natural landscapes, mountains, waterfalls, forests, or flowers",
    "people": "a portrait or candid photograph where one or more people are the main subject",
}
CATEGORIES = list(PROMPTS.keys())


def rss_mb() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)


def _softmax(logits: np.ndarray) -> np.ndarray:
    e = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def extract_metadata_vector(metrics) -> np.ndarray:
    """Extract an 8-dim normalized objective metadata vector from image metrics."""
    if not metrics:
        return np.zeros((8,), dtype=np.float32)
    return np.array(
        [
            float(metrics.width) / 6000.0,
            float(metrics.height) / 6000.0,
            float(metrics.aspect_ratio) / 3.0,
            float(metrics.orientation == "landscape"),
            float(metrics.orientation == "portrait"),
            float(metrics.brightness_mean),
            float(metrics.contrast_std),
            float(metrics.warmth_score + 0.5),
        ],
        dtype=np.float32,
    )


def main() -> None:
    mem_start = rss_mb()
    t0 = time.perf_counter()
    device = "mps" if torch.backends.mps.is_available() else "cpu"

    print("Loading OpenCLIP ViT-B-32...")
    model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-B-32", pretrained="laion2b_s34b_b79k", device=device
    )
    model.eval()
    tokenizer = open_clip.get_tokenizer("ViT-B-32")

    # Encode category text prompts
    txt_tokens = tokenizer([PROMPTS[c] for c in CATEGORIES]).to(device)
    with torch.no_grad():
        txt_embs = model.encode_text(txt_tokens)
        txt_embs = (txt_embs / txt_embs.norm(dim=-1, keepdim=True)).cpu().numpy()

    with CSV_PATH.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    # Pre-extract image embeddings and objective metadata
    print(f"Extracting features for {len(rows)} images...")
    img_embs = {}
    meta_vecs = {}
    latencies = []

    for r in rows:
        img_path = PHOTOS_DIR / r["rel_path"]
        t_img = time.perf_counter()
        img = Image.open(img_path).convert("RGB")
        tensor = preprocess(img).unsqueeze(0).to(device)
        with torch.no_grad():
            emb = model.encode_image(tensor)
            emb = (emb / emb.norm(dim=-1, keepdim=True)).cpu().numpy()[0]
        dt = (time.perf_counter() - t_img) * 1000.0
        latencies.append(dt)

        img_embs[r["id"]] = emb
        info = inspect_image(img_path, asset_id=r["id"], rel_path=r["rel_path"])
        meta_vecs[r["id"]] = extract_metadata_vector(info.metrics)

    # Build splits
    train_clip, train_meta, train_y = [], [], []
    test_clip, test_meta, test_y, test_ids = [], [], [], []

    for r in rows:
        cid = CATEGORIES.index(r["category"])
        if r["split"] == "train":
            train_clip.append(img_embs[r["id"]])
            train_meta.append(meta_vecs[r["id"]])
            train_y.append(cid)
        else:
            test_clip.append(img_embs[r["id"]])
            test_meta.append(meta_vecs[r["id"]])
            test_y.append(cid)
            test_ids.append(r["id"])

    X_tr_clip = np.stack(train_clip)
    X_tr_meta = np.stack(train_meta)
    y_tr = np.array(train_y)

    X_te_clip = np.stack(test_clip)
    X_te_meta = np.stack(test_meta)
    y_te = np.array(test_y)

    results = {
        "n_train": len(y_tr),
        "n_test": len(y_te),
        "embed_latency_p50_ms": round(float(statistics.median(latencies)), 2),
        "embed_latency_mean_ms": round(float(statistics.mean(latencies)), 2),
        "models": [],
    }

    # 1. Model A: OpenCLIP Zero-Shot (Vision Only)
    t_zs = time.perf_counter()
    zs_logits = (X_te_clip @ txt_embs.T) * 100.0
    zs_probs = _softmax(zs_logits)
    zs_ms = (time.perf_counter() - t_zs) * 1000.0
    zs_preds = zs_probs.argmax(axis=1)
    zs_acc = float((zs_preds == y_te).mean())
    results["models"].append({
        "name": "Architecture B: OpenCLIP Zero-Shot (Vision Only)",
        "accuracy": round(zs_acc, 4),
        "ece": compute_ece(zs_probs, y_te),
        "brier": compute_brier(zs_probs, y_te),
        "latency_ms": round(zs_ms / len(y_te), 3),
    })

    # 2. Model B: Objective Metadata Classifier (EXIF + Deterministic Metrics Only)
    Xt_meta = torch.from_numpy(X_tr_meta).float()
    yt = torch.from_numpy(y_tr).long()
    W_meta = torch.zeros((len(CATEGORIES), X_tr_meta.shape[1]), requires_grad=True)
    b_meta = torch.zeros((len(CATEGORIES),), requires_grad=True)
    opt_meta = torch.optim.AdamW([W_meta, b_meta], lr=0.1, weight_decay=1e-3)
    t_m = time.perf_counter()
    for _ in range(400):
        opt_meta.zero_grad()
        loss = torch.nn.functional.cross_entropy(Xt_meta @ W_meta.T + b_meta, yt)
        loss.backward()
        opt_meta.step()
    fit_meta_ms = (time.perf_counter() - t_m) * 1000.0

    meta_logits = X_te_meta @ W_meta.detach().numpy().T + b_meta.detach().numpy()
    meta_probs = _softmax(meta_logits)
    meta_acc = float((meta_probs.argmax(axis=1) == y_te).mean())
    results["models"].append({
        "name": "Architecture A: Objective Metadata Classifier (Deterministic EXIF/Pixels Only)",
        "accuracy": round(meta_acc, 4),
        "ece": compute_ece(meta_probs, y_te),
        "brier": compute_brier(meta_probs, y_te),
        "fit_ms": round(fit_meta_ms, 2),
    })

    # 3. Model C: Hybrid Fused Head (CLIP Vision + Metadata Features)
    X_tr_fused = np.concatenate([X_tr_clip, X_tr_meta], axis=1)
    X_te_fused = np.concatenate([X_te_clip, X_te_meta], axis=1)

    Xt_fused = torch.from_numpy(X_tr_fused).float()
    W_fused = torch.zeros((len(CATEGORIES), X_tr_fused.shape[1]), requires_grad=True)
    b_fused = torch.zeros((len(CATEGORIES),), requires_grad=True)
    opt_fused = torch.optim.AdamW([W_fused, b_fused], lr=0.08, weight_decay=5e-2)
    t_f = time.perf_counter()
    for _ in range(400):
        opt_fused.zero_grad()
        loss = torch.nn.functional.cross_entropy(Xt_fused @ W_fused.T + b_fused, yt)
        loss.backward()
        opt_fused.step()
    fit_fused_ms = (time.perf_counter() - t_f) * 1000.0

    fused_logits = X_te_fused @ W_fused.detach().numpy().T + b_fused.detach().numpy()
    fused_probs = _softmax(fused_logits)
    fused_acc = float((fused_probs.argmax(axis=1) == y_te).mean())
    results["models"].append({
        "name": "Architecture C: Hybrid Fused Decision Head (CLIP Vision + Metadata)",
        "accuracy": round(fused_acc, 4),
        "ece": compute_ece(fused_probs, y_te),
        "brier": compute_brier(fused_probs, y_te),
        "fit_ms": round(fit_fused_ms, 2),
    })

    # 4. Model D: WiSE-FT Residual Zero-Shot + Adapted Linear Probe (Interpolated Head)
    # Zero-shot weight matrix:
    W_zs = torch.from_numpy(txt_embs * 100.0).float()
    # Learned delta head starting from zero
    W_delta = torch.zeros((len(CATEGORIES), X_tr_clip.shape[1]), requires_grad=True)
    b_delta = torch.zeros((len(CATEGORIES),), requires_grad=True)
    opt_delta = torch.optim.AdamW([W_delta, b_delta], lr=0.04, weight_decay=1e-1)
    t_w = time.perf_counter()
    Xt_clip = torch.from_numpy(X_tr_clip).float()
    for _ in range(300):
        opt_delta.zero_grad()
        # Residual logits = zero_shot logits + delta logits
        logits = (Xt_clip @ W_zs.T) + (Xt_clip @ W_delta.T + b_delta)
        loss = torch.nn.functional.cross_entropy(logits, yt)
        loss.backward()
        opt_delta.step()
    fit_wise_ms = (time.perf_counter() - t_w) * 1000.0

    wise_logits = (X_te_clip @ (txt_embs * 100.0).T) + (X_te_clip @ W_delta.detach().numpy().T + b_delta.detach().numpy())
    wise_probs = _softmax(wise_logits)
    wise_acc = float((wise_probs.argmax(axis=1) == y_te).mean())
    results["models"].append({
        "name": "Architecture D: WiSE-FT Residual Decision Head (Zero-Shot Prior + Adapted Delta)",
        "accuracy": round(wise_acc, 4),
        "ece": compute_ece(wise_probs, y_te),
        "brier": compute_brier(wise_probs, y_te),
        "fit_ms": round(fit_wise_ms, 2),
    })

    peak_rss = rss_mb()
    results["peak_rss_mb"] = round(peak_rss, 1)
    results["total_elapsed_s"] = round(time.perf_counter() - t0, 2)

    print("\nExperiment 3 Results Summary:")
    for m in results["models"]:
        print(f"  {m['name']}: Accuracy = {m['accuracy']*100:.1f}%, ECE = {m['ece']:.4f}, Brier = {m['brier']:.4f}")
    print(f"Peak RSS Memory: {peak_rss:.1f} MB (start {mem_start:.1f} MB)")

    with OUT_JSON.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Saved results to {OUT_JSON}")


if __name__ == "__main__":
    main()
