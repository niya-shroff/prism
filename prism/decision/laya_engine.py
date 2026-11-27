"""laya(vegaml=True) multimodal DecisionEngine adapter with lazy load & unload."""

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
            results[qid] = DecisionResult(
                question_id=qid,
                qtype=qtype,
                engine_name=self.name,
                choice=ans.get("choice"),
                score=ans.get("score"),
                noul=ans.get("noul"),
                probabilities=probs,
                raw_confidence=round(conf, 4),
                abstain=abstain,
                route="auto" if route == "auto" else "review",
                latency_ms=round(total_ms / max(len(questions), 1), 1),
            )
        return results
