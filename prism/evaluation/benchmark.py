"""Phase 3 Evaluation: ECE, Brier score, accuracy, and calibrated model benchmarks."""

from __future__ import annotations

import csv
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from prism.decision.calibration import TemperatureScaler, compute_brier, compute_ece
from prism.memory.store import PrismStore
from prism.perception.embeddings import ClipEmbedder

CATEGORIES = ["abstract", "animals", "cities", "nature", "people"]
PROMPTS = {
    "abstract": "a photograph of abstract patterns, light trails, reflections, double exposures, or art installations",
    "animals": "a photograph of wildlife, birds, pets, or animals as the main subject",
    "cities": "a photograph of urban scenes, city streets, buildings, bridges, monuments, or architecture",
    "nature": "a photograph of natural landscapes, mountains, waterfalls, forests, or flowers",
    "people": "a portrait or candid photograph where one or more people are the main subject",
}


def _softmax(logits: np.ndarray) -> np.ndarray:
    e = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def run_benchmark(store: PrismStore, embedder: ClipEmbedder, csv_path: Path) -> dict:
    with csv_path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    ids, vecs = store.load_embeddings(embedder.model_name)
    emb_map = {aid: vecs[i] for i, aid in enumerate(ids)}

    train_X, train_y, test_X, test_y = [], [], [], []
    for r in rows:
        if r["id"] not in emb_map or r["category"] not in CATEGORIES:
            continue
        idx = CATEGORIES.index(r["category"])
        if r["split"] == "train":
            train_X.append(emb_map[r["id"]])
            train_y.append(idx)
        else:
            test_X.append(emb_map[r["id"]])
            test_y.append(idx)

    X_tr = np.stack(train_X)
    y_tr = np.array(train_y)
    X_te = np.stack(test_X)
    y_te = np.array(test_y)

    models_out = []

    # 1. OpenCLIP Zero-Shot
    t0 = time.perf_counter()
    txt = embedder.encode_text([PROMPTS[c] for c in CATEGORIES])
    zs_logits = (X_te @ txt.T) * 100.0
    zs_probs = _softmax(zs_logits)
    zs_ms = (time.perf_counter() - t0) * 1000.0
    zs_acc = round(float((zs_probs.argmax(axis=1) == y_te).mean()), 4)
    models_out.append({
        "name": "OpenCLIP ViT-B-32 (Zero-Shot)",
        "accuracy": zs_acc,
        "ece": compute_ece(zs_probs, y_te),
        "brier": compute_brier(zs_probs, y_te),
        "eval_ms": round(zs_ms, 2),
    })

    # 2. Class-Balanced Linear Probe
    counts = Counter(y_tr.tolist())
    weights = torch.tensor([len(y_tr) / (len(CATEGORIES) * counts[c]) for c in range(len(CATEGORIES))], dtype=torch.float32)

    Xt = torch.from_numpy(X_tr).float()
    yt = torch.from_numpy(y_tr).long()
    W = torch.zeros((len(CATEGORIES), X_tr.shape[1]), requires_grad=True)
    b = torch.zeros((len(CATEGORIES),), requires_grad=True)
    opt = torch.optim.AdamW([W, b], lr=0.15, weight_decay=2e-2)

    t_fit = time.perf_counter()
    for _ in range(350):
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(Xt @ W.T + b, yt, weight=weights)
        loss.backward()
        opt.step()
    fit_ms = (time.perf_counter() - t_fit) * 1000.0

    lp_probs = _softmax(X_te @ W.detach().numpy().T + b.detach().numpy())
    lp_acc = round(float((lp_probs.argmax(axis=1) == y_te).mean()), 4)
    models_out.append({
        "name": "OpenCLIP ViT-B-32 (Balanced Linear Probe)",
        "accuracy": lp_acc,
        "ece": compute_ece(lp_probs, y_te),
        "brier": compute_brier(lp_probs, y_te),
        "fit_ms": round(fit_ms, 2),
    })

    # 3. WiSE-FT Residual Decision Head (Zero-Shot Prior + Adapted Delta)
    W_zs = torch.from_numpy(txt * 100.0).float()
    W_delta = torch.zeros((len(CATEGORIES), X_tr.shape[1]), requires_grad=True)
    b_delta = torch.zeros((len(CATEGORIES),), requires_grad=True)
    opt_wise = torch.optim.AdamW([W_delta, b_delta], lr=0.04, weight_decay=0.10)

    t_wise = time.perf_counter()
    for _ in range(300):
        opt_wise.zero_grad()
        logits = (Xt @ W_zs.T) + (Xt @ W_delta.T + b_delta)
        loss = torch.nn.functional.cross_entropy(logits, yt)
        loss.backward()
        opt_wise.step()
    fit_wise_ms = (time.perf_counter() - t_wise) * 1000.0

    wise_raw_te = (X_te @ (txt * 100.0).T) + (X_te @ W_delta.detach().numpy().T + b_delta.detach().numpy())
    wise_probs = _softmax(wise_raw_te)
    wise_acc = round(float((wise_probs.argmax(axis=1) == y_te).mean()), 4)
    models_out.append({
        "name": "WiSE-FT Residual Decision Head",
        "accuracy": wise_acc,
        "ece": compute_ece(wise_probs, y_te),
        "brier": compute_brier(wise_probs, y_te),
        "fit_ms": round(fit_wise_ms, 2),
    })

    # 4. Calibrated Temperature-Scaled Residual Head
    scaler = TemperatureScaler()
    wise_raw_tr = (X_tr @ (txt * 100.0).T) + (X_tr @ W_delta.detach().numpy().T + b_delta.detach().numpy())
    opt_temp = scaler.fit(wise_raw_tr, y_tr)
    cal_probs = scaler.predict_probs(wise_raw_te)
    cal_acc = round(float((cal_probs.argmax(axis=1) == y_te).mean()), 4)
    models_out.append({
        "name": f"Calibrated Residual Head (T={opt_temp:.2f})",
        "accuracy": cal_acc,
        "ece": compute_ece(cal_probs, y_te),
        "brier": compute_brier(cal_probs, y_te),
        "temperature": round(opt_temp, 3),
    })

    return {
        "n_train": int(len(y_tr)),
        "n_test": int(len(y_te)),
        "models": models_out,
    }
