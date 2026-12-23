"""Phase 4 Photography Specialists: deterministic, embedding-based, and classifier agents."""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Optional

import numpy as np

from prism.core.schemas import Asset, SpecialistOpinion
from prism.decision.clip_engine import ClipDecisionEngine
from prism.perception.embeddings import ClipEmbedder

if TYPE_CHECKING:
    from prism.decision.openrouter_client import OpenRouterClient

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

SUBJECT_QUESTION = {
    "subject": {
        "type": "choice",
        "instructions": "Primary visual subject matter",
        "criteria": {
            "people": "one or more people, portraits, or candid human subjects",
            "nature": "natural landscapes, waterfalls, mountains, forests, or plants",
            "cities": "urban streets, buildings, bridges, or architecture",
            "animals": "wildlife, birds, or domestic animals",
            "abstract": "abstract patterns, reflections, textures, or minimalist geometry",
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


def subject_specialist(asset: Asset, image_path: str, image_emb: np.ndarray, engine: ClipDecisionEngine) -> SpecialistOpinion:
    """Subjective subject classification specialist using OpenCLIP probes."""
    t0 = time.perf_counter()
    res = engine.decide_image(image_path, SUBJECT_QUESTION, image_emb=image_emb)["subject"]
    return SpecialistOpinion(
        specialist_name="SubjectSpecialist",
        is_subjective=True,
        summary=f"{res.choice} ({res.raw_confidence:.2f})",
        decisions={"subject": res},
        confidence=res.raw_confidence,
        abstain=res.abstain,
        latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
    )


def verify_critique_factuality(critique: str, opinions: list[SpecialistOpinion]) -> dict:
    """Deterministic factuality checker rejecting critiques that contradict specialist metrics."""
    text = critique.lower()
    op_map = {op.specialist_name: op for op in opinions}
    violations: list[str] = []

    light = op_map.get("LightingSpecialist")
    if light and not light.abstain:
        lsum = light.summary.lower()
        if "low-key" in lsum and any(w in text for w in ("bright daylight", "high-key", "sunlit")):
            violations.append("Contradicts LightingSpecialist: claimed bright/high-key on low-key image")
        if "high-key" in lsum and any(w in text for w in ("low-key", "dark night", "pitch black")):
            violations.append("Contradicts LightingSpecialist: claimed dark/low-key on high-key image")
        if "warm tone" in lsum and "cool tone" in text:
            violations.append("Contradicts LightingSpecialist: claimed cool tone on warm image")
        if "cool tone" in lsum and "warm tone" in text:
            violations.append("Contradicts LightingSpecialist: claimed warm tone on cool image")

    comp = op_map.get("CompositionSpecialist")
    if comp and not comp.abstain:
        csum = comp.summary.lower()
        if "landscape" in csum and "portrait orientation" in text:
            violations.append("Contradicts CompositionSpecialist: claimed portrait on landscape image")
        if "portrait" in csum and "landscape orientation" in text:
            violations.append("Contradicts CompositionSpecialist: claimed landscape on portrait image")

    score = max(0.0, 1.0 - 0.5 * len(violations))
    return {"grounded": len(violations) == 0, "score": round(score, 3), "violations": violations}


def escalate_abstained_opinions(
    asset: Asset,
    opinions: list[SpecialistOpinion],
    openrouter_client: Optional["OpenRouterClient"] = None,
) -> list[SpecialistOpinion]:
    """Confidence-routed escalation: route only abstained specialists to OpenRouter System 2."""
    if openrouter_client is None:
        return opinions

    metrics_str = (
        f"orientation={asset.metrics.orientation}, brightness={asset.metrics.brightness_mean:.2f}, "
        f"contrast={asset.metrics.contrast_std:.2f}, warmth={asset.metrics.warmth_score:+.2f}"
        if asset.metrics
        else "no pixel metrics"
    )
    updated: list[SpecialistOpinion] = []
    for op in opinions:
        if not op.abstain or not op.decisions:
            updated.append(op)
            continue
        qid = next(iter(op.decisions.keys()))
        dec = op.decisions[qid]
        candidates = list(dec.probabilities.keys())
        if not candidates:
            updated.append(op)
            continue

        evidence = f"{metrics_str}; probabilities={json.dumps(dec.probabilities)}"
        resp = openrouter_client.escalate_ambiguous(
            qid,
            candidates,
            evidence,
            local_fallback_fn=lambda: json.dumps(
                {"choice": dec.choice or candidates[0], "confidence": dec.raw_confidence, "rationale": op.summary}
            ),
        )
        if resp.fallback_used:
            updated.append(op)
            continue
        try:
            parsed = json.loads(resp.text)
            new_choice = str(parsed.get("choice", dec.choice))
            if new_choice in candidates:
                new_conf = min(1.0, max(0.0, float(parsed.get("confidence", dec.raw_confidence))))
                new_dec = dec.model_copy(update={"choice": new_choice, "calibrated_confidence": new_conf, "abstain": False, "route": "auto"})
                updated.append(
                    op.model_copy(
                        update={
                            "summary": f"{new_choice} ({new_conf:.2f}, System-2)",
                            "decisions": {qid: new_dec},
                            "confidence": new_conf,
                            "abstain": False,
                            "latency_ms": round(op.latency_ms + resp.latency_ms, 2),
                        }
                    )
                )
                continue
        except (json.JSONDecodeError, TypeError, ValueError):
            pass
        updated.append(op)
    return updated


def visual_art_director(
    asset: Asset,
    opinions: list[SpecialistOpinion],
    brief_similarity: float,
    openrouter_client: Optional["OpenRouterClient"] = None,
) -> SpecialistOpinion:
    """Synthesizes specialist opinions into an evidence-grounded artistic critique."""
    t0 = time.perf_counter()
    op_map = {op.specialist_name: op for op in opinions}
    light = op_map.get("LightingSpecialist")
    comp = op_map.get("CompositionSpecialist")
    mood = op_map.get("MoodSpecialist")
    subj = op_map.get("SubjectSpecialist")

    critique_parts = []
    if subj and not subj.abstain:
        critique_parts.append(f"Primary subject identified as {subj.summary}")
    if comp and not comp.abstain:
        critique_parts.append(f"Framing is {comp.summary}")
    if light and not light.abstain:
        critique_parts.append(f"Lighting atmosphere shows {light.summary}")
    if mood and not mood.abstain:
        critique_parts.append(f"Evokes a {mood.summary} aesthetic")

    local_summary = "; ".join(critique_parts) if critique_parts else "Evaluated by multi-agent ensemble"
    summary = local_summary

    if openrouter_client is not None and openrouter_client.configured:
        metrics_str = (
            f"orientation={asset.metrics.orientation}, brightness={asset.metrics.brightness_mean:.2f}, "
            f"contrast={asset.metrics.contrast_std:.2f}, warmth={asset.metrics.warmth_score:+.2f}"
            if asset.metrics
            else "unavailable"
        )
        ops_str = "; ".join(f"{o.specialist_name}: {o.summary}" for o in opinions)
        resp = openrouter_client.synthesize_critique(
            ops_str,
            metrics_str,
            local_fallback_fn=lambda: local_summary,
        )
        if not resp.fallback_used and resp.text.strip():
            fact_check = verify_critique_factuality(resp.text, opinions)
            if fact_check["grounded"]:
                summary = resp.text.strip()

    conf = float(np.mean([op.confidence for op in opinions if not op.abstain])) if opinions else 0.5
    abstain_any = any(op.abstain for op in opinions)

    return SpecialistOpinion(
        specialist_name="VisualArtDirector",
        is_subjective=True,
        summary=summary,
        confidence=round(conf, 4),
        abstain=abstain_any,
        latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
    )


def run_specialists_parallel(
    asset: Asset,
    image_path: str,
    image_emb: np.ndarray,
    embedder: ClipEmbedder,
    openrouter_client: Optional["OpenRouterClient"] = None,
) -> list[SpecialistOpinion]:
    """Execute independent specialists in parallel for a single asset, then synthesize via VisualArtDirector."""
    engine = ClipDecisionEngine(embedder=embedder)
    with ThreadPoolExecutor(max_workers=4) as pool:
        f_light = pool.submit(lighting_specialist, asset)
        f_comp = pool.submit(composition_specialist, asset)
        f_mood = pool.submit(mood_specialist, asset, image_path, image_emb, engine)
        f_subj = pool.submit(subject_specialist, asset, image_path, image_emb, engine)
        base_ops = [f_light.result(), f_comp.result(), f_mood.result(), f_subj.result()]

    if openrouter_client is not None:
        base_ops = escalate_abstained_opinions(asset, base_ops, openrouter_client)

    director_op = visual_art_director(asset, base_ops, brief_similarity=0.5, openrouter_client=openrouter_client)
    return base_ops + [director_op]
