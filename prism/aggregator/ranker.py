"""Rank candidate photographs for a creative brief with diversity and uncertainty tracking."""

from __future__ import annotations

import numpy as np

from prism.core.schemas import Asset, RankedAsset, SpecialistOpinion


def _minmax(arr: np.ndarray) -> np.ndarray:
    if len(arr) == 0:
        return arr
    lo, hi = float(arr.min()), float(arr.max())
    if hi - lo < 1e-8:
        return np.zeros_like(arr)
    return (arr - lo) / (hi - lo)


def rank_for_brief(
    assets: list[Asset],
    embeddings: np.ndarray,
    brief_embedding: np.ndarray,
    opinions_by_id: dict[str, list[SpecialistOpinion]],
    *,
    top_k: int = 10,
    diversity_lambda: float = 0.78,
    taste_vector: np.ndarray | None = None,
    taste_weight: float = 0.15,
) -> list[RankedAsset]:
    """Combine semantic brief match, technical quality, personal taste, and MMR diversity."""
    if not assets:
        return []

    raw_sims = embeddings @ brief_embedding
    sim_norm = _minmax(raw_sims)

    # Objective technical quality signal (sharpness + contrast normalized across collection)
    sharp = np.array([a.metrics.sharpness_laplacian if a.metrics else 0.0 for a in assets], dtype=np.float32)
    contrast = np.array([a.metrics.contrast_std if a.metrics else 0.0 for a in assets], dtype=np.float32)
    tech_norm = 0.6 * _minmax(sharp) + 0.4 * _minmax(contrast)

    if taste_vector is not None and taste_weight > 0:
        taste_norm = _minmax(embeddings @ taste_vector)
        w_sim = max(0.0, 0.80 - taste_weight)
        base_scores = w_sim * sim_norm + 0.20 * tech_norm + taste_weight * taste_norm
    else:
        base_scores = 0.80 * sim_norm + 0.20 * tech_norm

    # Maximal Marginal Relevance (MMR) selection so curated collections stay visually coherent yet non-redundant
    selected_idx: list[int] = []
    remaining = set(range(len(assets)))
    k = min(top_k, len(assets))

    while len(selected_idx) < k and remaining:
        best_i = -1
        best_mmr = -1e9
        for i in remaining:
            if not selected_idx:
                mmr = float(base_scores[i])
            else:
                redundancy = float((embeddings[i] @ embeddings[selected_idx].T).max())
                mmr = diversity_lambda * float(base_scores[i]) - (1.0 - diversity_lambda) * redundancy
            if mmr > best_mmr:
                best_mmr = mmr
                best_i = i
        selected_idx.append(best_i)
        remaining.remove(best_i)

    ranked: list[RankedAsset] = []
    for idx in selected_idx:
        asset = assets[idx]
        ops = opinions_by_id.get(asset.id, [])
        abstain_any = any(op.abstain for op in ops)

        # Compute disagreement across specialists if multiple scored confidence
        confs = [op.confidence for op in ops if not op.abstain]
        disagreement = float(np.std(confs)) if len(confs) > 1 else 0.0

        parts = [f"Brief match {raw_sims[idx]:.3f}"]
        if asset.metrics:
            parts.append(
                f"{asset.metrics.orientation} ({asset.metrics.width}x{asset.metrics.height}, "
                f"brightness={asset.metrics.brightness_mean:.2f}, warmth={asset.metrics.warmth_score:+.2f})"
            )
        for op in ops:
            flag = " [abstain]" if op.abstain else ""
            parts.append(f"{op.specialist_name}: {op.summary}{flag}")

        ranked.append(
            RankedAsset(
                asset=asset,
                final_score=round(float(base_scores[idx]), 4),
                brief_similarity=round(float(raw_sims[idx]), 4),
                disagreement=round(disagreement, 4),
                abstain_any=abstain_any,
                opinions=ops,
                explanation=" | ".join(parts),
            )
        )
    return ranked
