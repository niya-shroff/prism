"""Phase 1 Experiment 2: OpenCLIP ViT-B-32 zero-shot and linear-probe baseline on all 79 photos."""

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

ROOT = Path(__file__).resolve().parent.parent
PHOTOS_DIR = ROOT / "data" / "photos"
CSV_PATH = ROOT / "data" / "photos_labels.csv"
OUT_JSON = ROOT / "experiments" / "exp02_openclip_results.json"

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


def fit_logistic_probe(X: np.ndarray, y: np.ndarray, num_classes: int, steps: int = 300, lr: float = 0.2) -> tuple[np.ndarray, np.ndarray]:
    """Simple L2-regularized multinomial logistic regression in PyTorch."""
    Xt = torch.from_numpy(X).float()
    yt = torch.from_numpy(y).long()
    W = torch.zeros((num_classes, X.shape[1]), requires_grad=True)
    b = torch.zeros((num_classes,), requires_grad=True)
    opt = torch.optim.AdamW([W, b], lr=lr, weight_decay=1e-2)
    for _ in range(steps):
        opt.zero_grad()
        logits = Xt @ W.T + b
        loss = torch.nn.functional.cross_entropy(logits, yt)
        loss.backward()
        opt.step()
    return W.detach().numpy(), b.detach().numpy()


def softmax(logits: np.ndarray) -> np.ndarray:
    e = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def main() -> None:
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    mem_start = rss_mb()
    t0 = time.perf_counter()

    model, _, preprocess = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k", device=device)
    tokenizer = open_clip.get_tokenizer("ViT-B-32")
    model.eval()
    load_s = time.perf_counter() - t0

    with CSV_PATH.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    # Encode text prompts once
    with torch.no_grad():
        tok = tokenizer([PROMPTS[c] for c in CATEGORIES]).to(device)
        txt_feat = model.encode_text(tok)
        txt_feat = txt_feat / txt_feat.norm(dim=-1, keepdim=True)
        txt_np = txt_feat.cpu().numpy()

    # Encode all 79 images and measure per-image latency
    embs = []
    latencies_ms = []
    for row in rows:
        img_path = PHOTOS_DIR / row["rel_path"]
        t1 = time.perf_counter()
        img = preprocess(Image.open(img_path).convert("RGB")).unsqueeze(0).to(device)
        with torch.no_grad():
            feat = model.encode_image(img)
            feat = feat / feat.norm(dim=-1, keepdim=True)
            if device == "mps":
                torch.mps.synchronize()
        ms = (time.perf_counter() - t1) * 1000.0
        latencies_ms.append(ms)
        embs.append(feat.cpu().numpy()[0])

    X = np.stack(embs)
    y = np.array([CATEGORIES.index(r["category"]) for r in rows])
    is_train = np.array([r["split"] == "train" for r in rows])
    is_test = ~is_train

    # 1. Zero-shot on test split (32 photos)
    zs_logits = (X[is_test] @ txt_np.T) * 100.0
    zs_probs = softmax(zs_logits)
    zs_pred = zs_probs.argmax(axis=1)
    zs_acc = float((zs_pred == y[is_test]).mean())

    # 2. Linear probe trained on 47 train photos, evaluated on 32 test photos
    t_fit = time.perf_counter()
    W, b = fit_logistic_probe(X[is_train], y[is_train], len(CATEGORIES))
    fit_ms = (time.perf_counter() - t_fit) * 1000.0
    lp_logits = X[is_test] @ W.T + b
    lp_probs = softmax(lp_logits)
    lp_pred = lp_probs.argmax(axis=1)
    lp_acc = float((lp_pred == y[is_test]).mean())

    # Per-category test accuracy
    per_cat = {}
    test_rows = [r for r, m in zip(rows, is_test) if m]
    for idx, cat in enumerate(CATEGORIES):
        mask = y[is_test] == idx
        per_cat[cat] = {
            "n_test": int(mask.sum()),
            "zero_shot_acc": round(float((zs_pred[mask] == idx).mean()), 4),
            "linear_probe_acc": round(float((lp_pred[mask] == idx).mean()), 4),
        }

    # Also check the exact 14 photos from exp01 if present
    exp01_path = ROOT / "experiments" / "exp01_results.json"
    exp01_14_acc = None
    if exp01_path.exists():
        e1 = json.loads(exp01_path.read_text(encoding="utf-8"))
        e1_ids = {r["id"] for r in e1["records"]}
        e1_mask = np.array([r["id"] in e1_ids for r in test_rows])
        exp01_14_acc = {
            "zero_shot_acc": round(float((zs_pred[e1_mask] == y[is_test][e1_mask]).mean()), 4),
            "linear_probe_acc": round(float((lp_pred[e1_mask] == y[is_test][e1_mask]).mean()), 4),
        }

    mem_peak = rss_mb()
    summary = {
        "model": "OpenCLIP ViT-B-32 (laion2b_s34b_b79k)",
        "device": device,
        "load_s": round(load_s, 2),
        "n_train": int(is_train.sum()),
        "n_test": int(is_test.sum()),
        "test_zero_shot_acc": round(zs_acc, 4),
        "test_linear_probe_acc": round(lp_acc, 4),
        "probe_fit_ms": round(fit_ms, 1),
        "embed_latency_p50_ms": round(statistics.median(latencies_ms[1:]), 1),
        "embed_latency_mean_ms": round(statistics.mean(latencies_ms[1:]), 1),
        "rss_start_mb": round(mem_start, 1),
        "rss_peak_mb": round(mem_peak, 1),
        "exp01_14_photo_subset": exp01_14_acc,
        "per_category": per_cat,
    }

    OUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
