"""Explicit Pydantic schemas separating objective asset facts from subjective judgments."""

from __future__ import annotations

from typing import Any, Literal, Optional
from pydantic import BaseModel, Field


class ObjectiveMetrics(BaseModel):
    """Deterministic pixel and EXIF measurements (objective)."""

    width: int
    height: int
    orientation: Literal["landscape", "portrait", "square"]
    aspect_ratio: float
    brightness_mean: float = Field(ge=0.0, le=1.0)
    contrast_std: float = Field(ge=0.0)
    warmth_score: float = Field(description="R - B normalized channel balance (-1 cool to +1 warm)")
    sharpness_laplacian: float = Field(ge=0.0)


class Asset(BaseModel):
    """A creative asset (photograph) with separated objective metadata."""

    id: str
    rel_path: str
    sha256: str
    camera: Optional[str] = None
    gold_category: Optional[str] = None
    split: Optional[Literal["train", "test"]] = None
    exif: dict[str, Any] = Field(default_factory=dict)
    metrics: Optional[ObjectiveMetrics] = None


class DecisionResult(BaseModel):
    """Structured output from any swappable DecisionEngine."""

    question_id: str
    qtype: Literal["choice", "score", "noul"]
    engine_name: str
    choice: Optional[str] = None
    score: Optional[int] = None
    noul: Optional[float] = None
    probabilities: dict[str, float] = Field(default_factory=dict)
    raw_confidence: float = Field(ge=0.0, le=1.0)
    calibrated_confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    abstain: bool = False
    route: Literal["auto", "review"] = "review"
    latency_ms: float = 0.0


class SpecialistOpinion(BaseModel):
    """Output of a PRISM specialist agent with explicit subjectivity flag."""

    specialist_name: str
    is_subjective: bool
    summary: str
    scores: dict[str, float] = Field(default_factory=dict)
    decisions: dict[str, DecisionResult] = Field(default_factory=dict)
    confidence: float = Field(ge=0.0, le=1.0)
    abstain: bool = False
    latency_ms: float = 0.0


class RankedAsset(BaseModel):
    """Final aggregated ranking entry for a creative brief."""

    asset: Asset
    final_score: float
    brief_similarity: float
    disagreement: float = 0.0
    abstain_any: bool = False
    opinions: list[SpecialistOpinion] = Field(default_factory=list)
    explanation: str = ""
    score_breakdown: dict[str, float] = Field(default_factory=dict)


class FeedbackEvent(BaseModel):
    """Explicit user feedback saved for personal preference learning."""

    asset_id: str
    brief: str
    action: Literal["accept", "reject", "override"]
    field: Optional[str] = None
    old_value: Optional[str] = None
    new_value: Optional[str] = None
    note: Optional[str] = None
