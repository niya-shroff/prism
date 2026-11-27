"""WiSE-FT Residual Decision Engine: Zero-shot anchor prior + adapted delta weights."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch

from prism.core.schemas import DecisionResult
from prism.decision.base import DecisionEngine
from prism.decision.calibration import TemperatureScaler
from prism.perception.embeddings import ClipEmbedder


class ResidualDecisionEngine(DecisionEngine):
    """Combines frozen OpenCLIP zero-shot projection with a learned residual delta head.

    Maintains zero-shot generalizability while adapting to domain-specific distributions
    without catastrophic forgetting (WiSE-FT style).
    """

    def __init__(
        self,
        embedder: ClipEmbedder | None = None,
        temperature: float = 1.0,
    ):
        self.name = "prism-residual-head"
        self.embedder = embedder or ClipEmbedder()
        self.scaler = TemperatureScaler(temperature)
        self.weights: dict[str, tuple[np.ndarray, np.ndarray, list[str]]] = {}

    def fit_question(
        self,
        qid: str,
        options: list[str],
        prompts: dict[str, str],
        X_train: np.ndarray,
        y_train: np.ndarray,
        lr: float = 0.04,
        weight_decay: float = 0.1,
        steps: int = 300,
    ) -> None:
        """Fit residual delta weights against the zero-shot anchor logits.

        Mathematical Formulation (WiSE-FT Residual Logits):
        ---------------------------------------------------
        1. Zero-shot anchor logits:   z_zs(x)    = x . W_zs^T
        2. Learned residual delta:    z_delta(x) = x . W_delta^T + b_delta
        3. Combined prediction logits: z_comb(x)  = (W_zs + W_delta) x + b_delta
        4. Cross-entropy objective:
           Loss(W_delta, b_delta) = - sum_i log( exp(z_{y_i}) / sum_j exp(z_j) )
                                    + weight_decay / 2 * ||W_delta||_F^2
        """
        # 1. Zero-shot anchor matrix
        txt_embs = self.embedder.encode_text([prompts[opt] for opt in options])
        W_zs = torch.from_numpy(txt_embs * 100.0).float()

        # 2. Trainable delta
        K = len(options)
        D = X_train.shape[1]
        W_delta = torch.zeros((K, D), requires_grad=True)
        b_delta = torch.zeros((K,), requires_grad=True)
        opt = torch.optim.AdamW([W_delta, b_delta], lr=lr, weight_decay=weight_decay)

        Xt = torch.from_numpy(X_train).float()
        yt = torch.from_numpy(y_train).long()

        for _ in range(steps):
            opt.zero_grad()
            logits = (Xt @ W_zs.T) + (Xt @ W_delta.T + b_delta)
            loss = torch.nn.functional.cross_entropy(logits, yt)
            loss.backward()
            opt.step()

        # Save weights (zero-shot + delta)
        W_combined = (W_zs + W_delta).detach().numpy()
        b_final = b_delta.detach().numpy()
        self.weights[qid] = (W_combined, b_final, options)

        # Calibrate temperature on training/held-out logits
        fitted_logits = (X_train @ W_combined.T) + b_final
        self.scaler.fit(fitted_logits, y_train)

    def decide_image(
        self,
        image_path: Path | str,
        questions: Mapping[str, Mapping[str, Any]],
        *,
        image_emb: np.ndarray | None = None,
    ) -> dict[str, DecisionResult]:
        if image_emb is None:
            image_emb = self.embedder.encode_image(image_path)

        results: dict[str, DecisionResult] = {}
        for qid, q in questions.items():
            t0 = time.perf_counter()
            if qid in self.weights:
                W, b, opts = self.weights[qid]
                raw_logits = (image_emb @ W.T) + b
                probs = self.scaler.predict_probs(raw_logits[np.newaxis, :])[0]
                prob_dict = {opts[i]: round(float(probs[i]), 4) for i in range(len(opts))}
                best_idx = int(np.argmax(probs))
                best_choice = opts[best_idx]
                conf = float(probs[best_idx])
            else:
                # Fallback to pure zero-shot on demand
                criteria = q.get("criteria", {})
                opts = list(criteria.keys())
                prompts = [criteria[k] for k in opts]
                txt = self.embedder.encode_text(prompts)
                sims = (txt @ image_emb) * 100.0
                scaled = sims / max(self.scaler.temperature, 0.1)
                e = np.exp(scaled - scaled.max())
                probs = e / e.sum()
                prob_dict = {opts[i]: round(float(probs[i]), 4) for i in range(len(opts))}
                best_idx = int(np.argmax(probs))
                best_choice = opts[best_idx]
                conf = float(probs[best_idx])

            total_ms = (time.perf_counter() - t0) * 1000.0
            margin = conf - (sorted(probs)[-2] if len(probs) > 1 else 0.0)
            abstain = margin < 0.12 or conf < 0.40

            results[qid] = DecisionResult(
                question_id=qid,
                qtype=q.get("type", "choice"),
                engine_name=self.name,
                choice=best_choice,
                probabilities=prob_dict,
                raw_confidence=round(conf, 4),
                abstain=abstain,
                route="review" if abstain else "auto",
                latency_ms=round(total_ms, 2),
            )
        return results
