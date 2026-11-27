"""Rank candidate photographs for a creative brief with diversity and uncertainty tracking.

Mathematical Foundations Implemented in this Module:
======================================================
1. Semantic Cosine Alignment:
   sim(x_i, q) = (x_i . q) / (||x_i|| * ||q||)
   where x_i in R^512 is the normalized image embedding from OpenCLIP ViT-B-32,
   and q in R^512 is the normalized creative brief text embedding.

2. Objective Technical Quality Normalization:
   tech(x_i) = 0.6 * norm(LaplacianVariance(x_i)) + 0.4 * norm(ContrastStd(x_i))
   Measures edge focus sharpness via Laplacian kernel convolution and global dynamic range.

3. Personal Taste Vector Projection:
   taste(x_i) = norm(x_i . w_taste)
   where w_taste in R^512 is the L2-regularized margin-ranking preference vector learned
   from user Accept (+1) and Reject (-1) curation events.

4. Blended Base Score (Linear Convex Combination):
   S_i = (0.80 - w_taste) * norm(sim_i) + 0.20 * norm(tech_i) + w_taste * norm(taste_i)
   Default: w_taste = 0.15 when active taste vector is enabled, or 0.0 otherwise.

5. Maximal Marginal Relevance (MMR, Carbonell & Goldstein, 1998):
   i* = argmax_{i in R} [ lambda * S_i - (1 - lambda) * max_{j in S} (x_i . x_j) ]
   where S is the set of already selected photographs and R is the candidate pool.
   Eliminates visually redundant shots while preserving thematic alignment to the brief.
"""

from __future__ import annotations

import numpy as np

from prism.core.schemas import Asset, RankedAsset, SpecialistOpinion


def _minmax(arr: np.ndarray) -> np.ndarray:
    """Normalize array values to [0, 1] range: (x - min) / (max - min)."""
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
    top_k: int | None = None,
    diversity_lambda: float = 0.78,
    taste_vector: np.ndarray | None = None,
    taste_weight: float = 0.15,
) -> list[RankedAsset]:
    """Combine semantic brief match, technical quality, personal taste, and MMR diversity.

    If top_k is None or <= 0, all candidates are evaluated and ordered via MMR without
    artificial count caps, enabling confidence-threshold partitioning (e.g. >= 0.80).
    """
    if not assets:
        return []

    # 1. Cosine similarity between image embeddings and brief query
    # Formula: sim_i = x_i . q (since embeddings are unit normalized)
    raw_sims = embeddings @ brief_embedding
    sim_norm = _minmax(raw_sims)

    # 2. Objective technical quality signal (sharpness + contrast normalized across collection)
    # Formula: tech_i = 0.60 * norm(Laplacian_variance) + 0.40 * norm(contrast_std)
    sharp = np.array([a.metrics.sharpness_laplacian if a.metrics else 0.0 for a in assets], dtype=np.float32)
    contrast = np.array([a.metrics.contrast_std if a.metrics else 0.0 for a in assets], dtype=np.float32)
    tech_norm = 0.6 * _minmax(sharp) + 0.4 * _minmax(contrast)

    # 3. Personal taste vector projection and convex combination score
    # Formula: S_i = (0.80 - w_t) * sim_norm + 0.20 * tech_norm + w_t * taste_norm
    if taste_vector is not None and taste_weight > 0:
        taste_norm = _minmax(embeddings @ taste_vector)
        w_sim = max(0.0, 0.80 - taste_weight)
        base_scores = w_sim * sim_norm + 0.20 * tech_norm + taste_weight * taste_norm
    else:
        base_scores = 0.80 * sim_norm + 0.20 * tech_norm

    # 4. Maximal Marginal Relevance (MMR) greedy submodular selection
    # If top_k is None, select all available candidates in order of marginal utility
    selected_idx: list[int] = []
    remaining = set(range(len(assets)))
    k = min(top_k, len(assets)) if (top_k is not None and top_k > 0) else len(assets)

    while len(selected_idx) < k and remaining:
        best_i = -1
        best_mmr = -1e9
        for i in remaining:
            if not selected_idx:
                mmr = float(base_scores[i])
            else:
                # Formula: redundancy = max_{j in Selected} (x_i . x_j)
                redundancy = float((embeddings[i] @ embeddings[selected_idx].T).max())
                # Formula: MMR = lambda * S_i - (1 - lambda) * redundancy
                mmr = diversity_lambda * float(base_scores[i]) - (1.0 - diversity_lambda) * redundancy
            if mmr > best_mmr:
                best_mmr = mmr
                best_i = i
        selected_idx.append(best_i)
        remaining.remove(best_i)

    # 5. Build structured results with transparent breakdown receipts
    ranked: list[RankedAsset] = []
    for idx in selected_idx:
        asset = assets[idx]
        ops = opinions_by_id.get(asset.id, [])
        abstain_any = any(op.abstain for op in ops)

        # Compute standard deviation across specialist confidences
        # Formula: sigma_d = sqrt( 1/|M| * sum_m (c_m - mean_c)^2 )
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

        taste_val = round(float(taste_norm[idx]), 4) if (taste_vector is not None and taste_weight > 0) else 0.0
        breakdown = {
            "semantic": round(float(sim_norm[idx]), 4),
            "quality": round(float(tech_norm[idx]), 4),
            "taste_shift": round(taste_val * taste_weight, 4) if (taste_vector is not None and taste_weight > 0) else 0.0,
            "has_taste": 1.0 if (taste_vector is not None and taste_weight > 0) else 0.0,
        }

        ranked.append(
            RankedAsset(
                asset=asset,
                final_score=round(float(base_scores[idx]), 4),
                brief_similarity=round(float(raw_sims[idx]), 4),
                disagreement=round(disagreement, 4),
                abstain_any=abstain_any,
                opinions=ops,
                explanation=" | ".join(parts),
                score_breakdown=breakdown,
            )
        )
    return ranked
