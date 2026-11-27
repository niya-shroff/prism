"""Calibration utilities: Temperature scaling, conformal prediction sets, ECE, and Brier."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


def compute_ece(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error across confidence bins."""
    confs = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    accs = (preds == y_true).astype(np.float32)
    ece = 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (confs > lo) & (confs <= hi) if lo > 0 else (confs >= lo) & (confs <= hi)
        if mask.any():
            ece += float(mask.mean()) * abs(float(accs[mask].mean()) - float(confs[mask].mean()))
    return round(ece, 4)


def compute_brier(probs: np.ndarray, y_true: np.ndarray) -> float:
    """Multi-class Brier score: mean squared difference between probabilities and one-hot true targets."""
    one_hot = np.zeros_like(probs)
    one_hot[np.arange(len(y_true)), y_true] = 1.0
    return round(float(((probs - one_hot) ** 2).sum(axis=1).mean()), 4)


class TemperatureScaler:
    """Post-hoc temperature scaling (Platt scaling) on logits to calibrate prediction probabilities."""

    def __init__(self, initial_temp: float = 1.0):
        self.temperature = float(initial_temp)

    def fit(self, logits: np.ndarray, y_true: np.ndarray, lr: float = 0.02, max_iter: int = 150) -> float:
        """Find the optimal positive scalar T that minimizes NLL on validation logits."""
        logits_t = torch.from_numpy(logits).float()
        labels_t = torch.from_numpy(y_true).long()
        log_temp = nn.Parameter(torch.zeros(1, dtype=torch.float32))
        optimizer = optim.LBFGS([log_temp], lr=lr, max_iter=max_iter)

        def eval_loss():
            optimizer.zero_grad()
            temp = torch.exp(log_temp)
            scaled = logits_t / temp
            loss = nn.functional.cross_entropy(scaled, labels_t)
            loss.backward()
            return loss

        optimizer.step(eval_loss)
        self.temperature = float(torch.exp(log_temp).item())
        return self.temperature

    def scale_logits(self, logits: np.ndarray) -> np.ndarray:
        temp = max(self.temperature, 1e-4)
        return logits / temp

    def predict_probs(self, logits: np.ndarray) -> np.ndarray:
        scaled = self.scale_logits(logits)
        e = np.exp(scaled - scaled.max(axis=-1, keepdims=True))
        return e / e.sum(axis=-1, keepdims=True)


def conformal_prediction_set(
    probs: np.ndarray,
    cal_probs: np.ndarray,
    cal_y: np.ndarray,
    alpha: float = 0.10,
) -> list[list[int]]:
    """Split conformal prediction set guaranteeing 1 - alpha coverage on exchangeable test samples."""
    # Compute conformal non-conformity scores on calibration data: 1 - P(y_true)
    n_cal = len(cal_y)
    cal_scores = 1.0 - cal_probs[np.arange(n_cal), cal_y]
    # Quantile at level (1 - alpha) * (1 + 1 / n_cal)
    q_level = min(1.0, (1.0 - alpha) * (1.0 + 1.0 / max(n_cal, 1)))
    q_hat = float(np.quantile(cal_scores, q_level, method="higher"))

    # Form prediction sets: all classes with 1 - p <= q_hat (i.e., p >= 1 - q_hat)
    thresh = max(0.0, 1.0 - q_hat)
    prediction_sets = []
    for row in probs:
        pset = [int(idx) for idx, p in enumerate(row) if p >= thresh]
        if not pset:
            pset = [int(np.argmax(row))]
        prediction_sets.append(pset)
    return prediction_sets
