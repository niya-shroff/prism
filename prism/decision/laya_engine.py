"""laya(vegaml=True) multimodal & laya-typed-decisions text DecisionEngine adapters."""

from __future__ import annotations

import gc
import time
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch

from prism.core.schemas import DecisionResult


class LayaVisionEngine:
    def __init__(self, vegaml: str | bool = True):
        self.vegaml = vegaml
        self.name = f"laya-vegaml-{vegaml}"
        self._agent = None

    def _ensure_loaded(self):
        if self._agent is None:
            import laya

            self._agent = laya.Agent(vegaml=self.vegaml)
        return self._agent

    def unload(self) -> None:
        if self._agent is not None:
            self._agent = None
            gc.collect()
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()

    def decide_image(
        self,
        image_path: Path | str,
        questions: Mapping[str, Mapping[str, Any]],
        *,
        image_emb: np.ndarray | None = None,
    ) -> dict[str, DecisionResult]:
        agent = self._ensure_loaded()
        t0 = time.perf_counter()
        out = agent.predict(image=str(image_path), questions=questions)
        total_ms = (time.perf_counter() - t0) * 1000.0

        results: dict[str, DecisionResult] = {}
        for qid, q in questions.items():
            ans = out["answers"][qid]
            qtype = q["type"]
            probs = {str(k): round(float(v), 4) for k, v in (ans.get("probabilities") or {}).items()}
            conf = float(ans.get("answer_confidence", 0.0))
            abstain = bool(ans.get("abstain", False))
            route = ans.get("route", "review")
            raw_score = ans.get("score")
            score_val = int(round(float(raw_score))) if raw_score is not None else None
            results[qid] = DecisionResult(
                question_id=qid,
                qtype=qtype,
                engine_name=self.name,
                choice=ans.get("choice"),
                score=score_val,
                noul=ans.get("noul"),
                probabilities=probs,
                raw_confidence=round(conf, 4),
                abstain=abstain,
                route="auto" if route == "auto" else "review",
                latency_ms=round(total_ms / max(len(questions), 1), 1),
            )
        return results


BRIEF_TRIAGE_QUESTIONS: dict[str, dict[str, Any]] = {
    "intent": {
        "type": "choice",
        "prompt": "Classify the primary creative curation intent of this brief.",
        "options": [
            {"value": "mood_curation", "criteria": "Focuses on atmosphere, emotion, lighting, or tonal mood."},
            {"value": "subject_search", "criteria": "Looks for specific objects, scenes, animals, cities, or people."},
            {"value": "style_critique", "criteria": "Evaluates composition, framing, or technical photographic quality."},
            {"value": "portfolio_audit", "criteria": "Reviews diversity, deduplication, or overall set coherence."},
        ],
    },
    "strictness": {
        "type": "score",
        "prompt": "How strict are the filtering constraints in this creative brief?",
        "levels": ["loose", "balanced", "strict"],
    },
    "safety_flag": {
        "type": "noul",
        "prompt": "Does this brief contain NSFW, unsafe, or off-topic content?",
    },
}


class LayaTextEngine:
    """Fast Classic Encoder (`laya-typed-decisions`) for text-only System 1 decisions (~30-150 ms)."""

    def __init__(self, model_id: str = "convaiinnovations/laya-typed-decisions"):
        self.model_id = model_id
        self.name = model_id
        self._agent = None

    def _ensure_loaded(self):
        if self._agent is None:
            import laya

            self._agent = laya.Agent(self.model_id)
        return self._agent

    def unload(self) -> None:
        if self._agent is not None:
            self._agent = None
            gc.collect()
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()

    def decide_text(
        self,
        state: str,
        questions: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> dict[str, DecisionResult]:
        q_map = dict(questions or BRIEF_TRIAGE_QUESTIONS)
        agent = self._ensure_loaded()
        t0 = time.perf_counter()
        out = agent.predict(state, q_map)
        total_ms = (time.perf_counter() - t0) * 1000.0

        results: dict[str, DecisionResult] = {}
        for qid, q in q_map.items():
            ans = out["answers"][qid]
            qtype = q["type"]
            probs = {str(k): round(float(v), 4) for k, v in (ans.get("probabilities") or {}).items()}
            conf = float(ans.get("answer_confidence", 0.0))
            abstain = bool(ans.get("abstain", False))
            route = ans.get("route", "auto" if not abstain and conf >= 0.65 else "review")
            raw_score = ans.get("score")
            score_val = int(round(float(raw_score))) if raw_score is not None else None
            results[qid] = DecisionResult(
                question_id=qid,
                qtype=qtype,
                engine_name=self.name,
                choice=ans.get("choice"),
                score=score_val,
                noul=ans.get("noul"),
                probabilities=probs,
                raw_confidence=round(conf, 4),
                abstain=abstain,
                route="auto" if route == "auto" else "review",
                latency_ms=round(total_ms / max(len(q_map), 1), 1),
            )
        return results

    def decide_brief(self, brief: str) -> dict[str, DecisionResult]:
        return self.decide_text(f"creative_brief={brief.strip()}", BRIEF_TRIAGE_QUESTIONS)
