"""Swappable DecisionEngine protocol."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Protocol

import numpy as np

from prism.core.schemas import DecisionResult


class DecisionEngine(Protocol):
    name: str

    def decide_image(
        self,
        image_path: Path | str,
        questions: Mapping[str, Mapping[str, Any]],
        *,
        image_emb: np.ndarray | None = None,
    ) -> dict[str, DecisionResult]:
        ...
