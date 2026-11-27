"""OpenCLIP zero-shot DecisionEngine for fast image classification."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from prism.core.schemas import DecisionResult
from prism.perception.embeddings import ClipEmbedder

ABSTAIN_MARGIN = 0.10


def _softmax(logits: np.ndarray) -> np.ndarray:
    e = np.exp(logits - logits.max())
    return e / e.sum()


class ClipDecisionEngine:
    name = "openclip-vit-b-32"

    def __init__(self, embedder: ClipEmbedder | None = None, temperature: float = 0.01):
        self.embedder = embedder or ClipEmbedder()
        self.temperature = temperature
        self._text_cache: dict[tuple[str, ...], np.ndarray] = {}

    def _encode_prompts(self, prompts: list[str]) -> np.ndarray:
        key = tuple(prompts)
        if key not in self._text_cache:
            self._text_cache[key] = self.embedder.encode_text(prompts)
        return self._text_cache[key]

    def decide_image(
        self,
        image_path: Path | str,
        questions: Mapping[str, Mapping[str, Any]],
        *,
        image_emb: np.ndarray | None = None,
    ) -> dict[str, DecisionResult]:
        t0 = time.perf_counter()
        if image_emb is None:
            image_emb = self.embedder.encode_image(image_path)
        embed_ms = (time.perf_counter() - t0) * 1000.0

        results: dict[str, DecisionResult] = {}
        for qid, q in questions.items():
            qt0 = time.perf_counter()
            qtype = q["type"]
            if qtype == "choice":
                criteria = q["criteria"]
                keys = list(criteria.keys())
                prompts = [f"a photograph showing {desc}" for desc in criteria.values()]
                txt = self._encode_prompts(prompts)
                logits = (image_emb @ txt.T) / self.temperature
                probs_arr = _softmax(logits)
                probs = {k: round(float(p), 4) for k, p in zip(keys, probs_arr)}
                sorted_p = sorted(probs_arr, reverse=True)
                top_p = float(sorted_p[0])
                margin = float(sorted_p[0] - sorted_p[1]) if len(sorted_p) > 1 else top_p
                abstain = margin < ABSTAIN_MARGIN
                choice = keys[int(np.argmax(probs_arr))]
                results[qid] = DecisionResult(
                    question_id=qid,
                    qtype="choice",
                    engine_name=self.name,
                    choice=choice,
                    probabilities=probs,
                    raw_confidence=round(top_p, 4),
                    abstain=abstain,
                    route="review" if abstain else "auto",
                    latency_ms=round(embed_ms + (time.perf_counter() - qt0) * 1000.0, 2),
                )
            elif qtype == "noul":
                inst = q["instructions"]
                txt = self._encode_prompts([f"a photograph where {inst}", f"a photograph where not {inst}"])
                logits = (image_emb @ txt.T) / self.temperature
                probs_arr = _softmax(logits)
                p_yes = float(probs_arr[0])
                abstain = abs(p_yes - 0.5) < (ABSTAIN_MARGIN / 2.0)
                results[qid] = DecisionResult(
                    question_id=qid,
                    qtype="noul",
                    engine_name=self.name,
                    noul=round(p_yes, 4),
                    probabilities={"yes": round(p_yes, 4), "no": round(float(probs_arr[1]), 4)},
                    raw_confidence=round(max(p_yes, 1.0 - p_yes), 4),
                    abstain=abstain,
                    route="review" if abstain else "auto",
                    latency_ms=round(embed_ms + (time.perf_counter() - qt0) * 1000.0, 2),
                )
        return results
