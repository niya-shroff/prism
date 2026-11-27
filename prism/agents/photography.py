"""Phase 4 Photography Specialists: deterministic, embedding-based, and classifier agents."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from prism.core.schemas import Asset, SpecialistOpinion
from prism.decision.clip_engine import ClipDecisionEngine
from prism.perception.embeddings import ClipEmbedder

MOOD_QUESTION = {
    "mood": {
        "type": "choice",
        "instructions": "Dominant emotional atmosphere",
        "criteria": {
            "cinematic_melancholic": "cinematic, atmospheric, melancholic, quiet, or wistful mood",
            "joyful_vibrant": "warm, joyful, lively, celebratory, or energetic mood",
            "serene_minimal": "calm, peaceful, serene, minimal, or meditative mood",
            "dramatic_tense": "dramatic, high-contrast, moody, mysterious, or intense mood",
        },
    }
}


def lighting_specialist(asset: Asset) -> SpecialistOpinion:
    """Deterministic lighting & color temperature specialist."""
    t0 = time.perf_counter()
    m = asset.metrics
    if not m:
        return SpecialistOpinion(
            specialist_name="LightingSpecialist",
            is_subjective=False,
            summary="No pixel metrics available",
            confidence=0.0,
            abstain=True,
        )
    tone = "warm" if m.warmth_score > 0.04 else ("cool" if m.warmth_score < -0.02 else "neutral")
    exposure = "low-key" if m.brightness_mean < 0.25 else ("high-key" if m.brightness_mean > 0.60 else "balanced")
    contrast = "high-contrast" if m.contrast_std > 0.22 else "soft-contrast"
    return SpecialistOpinion(
        specialist_name="LightingSpecialist",
        is_subjective=False,
        summary=f"{exposure}, {tone} tone, {contrast}",
        scores={"brightness": m.brightness_mean, "warmth": m.warmth_score, "contrast": m.contrast_std},
        confidence=1.0,
        abstain=False,
        latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
    )


def composition_specialist(asset: Asset) -> SpecialistOpinion:
    """Deterministic framing & sharpness specialist."""
    t0 = time.perf_counter()
    m = asset.metrics
    if not m:
        return SpecialistOpinion(
            specialist_name="CompositionSpecialist",
            is_subjective=False,
            summary="No pixel metrics available",
            confidence=0.0,
            abstain=True,
        )
    sharp_label = "crisp" if m.sharpness_laplacian > 0.002 else "soft"
    return SpecialistOpinion(
        specialist_name="CompositionSpecialist",
        is_subjective=False,
        summary=f"{m.orientation} ({m.aspect_ratio:.2f}), {sharp_label} focus",
        scores={"aspect_ratio": m.aspect_ratio, "sharpness": m.sharpness_laplacian},
        confidence=1.0,
        abstain=False,
        latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
    )


def mood_specialist(asset: Asset, image_path: str, image_emb: np.ndarray, engine: ClipDecisionEngine) -> SpecialistOpinion:
    """Subjective mood classifier using OpenCLIP probes."""
    t0 = time.perf_counter()
    res = engine.decide_image(image_path, MOOD_QUESTION, image_emb=image_emb)["mood"]
    return SpecialistOpinion(
        specialist_name="MoodSpecialist",
        is_subjective=True,
        summary=f"{res.choice} ({res.raw_confidence:.2f})",
        decisions={"mood": res},
        confidence=res.raw_confidence,
        abstain=res.abstain,
        latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
    )


def run_specialists_parallel(
    asset: Asset,
    image_path: str,
    image_emb: np.ndarray,
    embedder: ClipEmbedder,
) -> list[SpecialistOpinion]:
    """Execute independent specialists in parallel for a single asset."""
    engine = ClipDecisionEngine(embedder=embedder)
    with ThreadPoolExecutor(max_workers=3) as pool:
        f_light = pool.submit(lighting_specialist, asset)
        f_comp = pool.submit(composition_specialist, asset)
        f_mood = pool.submit(mood_specialist, asset, image_path, image_emb, engine)
        return [f_light.result(), f_comp.result(), f_mood.result()]
