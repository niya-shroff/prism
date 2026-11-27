"""Deterministic MVP pipeline: ingest photos, compute embeddings & specialist opinions, curate."""

from __future__ import annotations

import csv
import time
from pathlib import Path

from prism.agents.photography import run_specialists_parallel
from prism.aggregator.ranker import rank_for_brief
from prism.core.schemas import RankedAsset, SpecialistOpinion
from prism.decision.clip_engine import ClipDecisionEngine
from prism.memory.preferences import PreferenceManager
from prism.memory.store import PrismStore
from prism.perception.embeddings import ClipEmbedder
from prism.perception.images import inspect_image

DEFAULT_QUESTIONS = {
    "category": {
        "type": "choice",
        "instructions": "Primary subject category",
        "criteria": {
            "abstract": "abstract patterns, light trails, reflections, double exposures, or art",
            "animals": "wildlife, birds, pets, or animals",
            "cities": "urban scenes, city streets, buildings, bridges, or monuments",
            "nature": "natural landscapes, mountains, waterfalls, forests, or flowers",
            "people": "portraits or candid shots of people",
        },
    },
    "lighting_mood": {
        "type": "choice",
        "instructions": "Lighting and atmosphere",
        "criteria": {
            "warm_golden": "warm sunset, sunrise, golden hour, or amber tones",
            "bright_daylight": "clear bright natural daylight",
            "moody_low_light": "dark, night, shadow-heavy, or moody atmospheric lighting",
            "indoor_artificial": "indoor lighting, neon, stage, or artificial light",
        },
    },
}


def ingest_from_csv(
    store: PrismStore,
    photos_dir: Path,
    csv_path: Path,
    embedder: ClipEmbedder | None = None,
) -> int:
    embedder = embedder or ClipEmbedder()
    existing_ids, _ = store.load_embeddings(embedder.model_name)
    have_emb = set(existing_ids)

    with csv_path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    count = 0
    for row in rows:
        img_path = photos_dir / row["rel_path"]
        if not img_path.exists():
            continue
        asset = inspect_image(
            img_path,
            asset_id=row["id"],
            rel_path=row["rel_path"],
            camera=row.get("camera"),
            gold_category=row.get("category"),
            split=row.get("split"),
        )
        store.upsert_asset(asset)

        if asset.id not in have_emb:
            emb = embedder.encode_image(img_path)
            store.upsert_embedding(asset.id, embedder.model_name, emb)

        # Deterministic objective specialist opinion (always refreshed cheaply)
        if asset.metrics:
            m = asset.metrics
            obj_op = SpecialistOpinion(
                specialist_name="ObjectiveAnalyzer",
                is_subjective=False,
                summary=f"{m.orientation}, brightness={m.brightness_mean:.2f}, warmth={m.warmth_score:+.2f}",
                scores={
                    "brightness": m.brightness_mean,
                    "contrast": m.contrast_std,
                    "warmth": m.warmth_score,
                    "sharpness": m.sharpness_laplacian,
                },
                confidence=1.0,
                abstain=False,
                latency_ms=0.0,
            )
            store.upsert_opinion(asset.id, obj_op)
        count += 1
    return count


def run_clip_specialists(
    store: PrismStore,
    photos_dir: Path,
    embedder: ClipEmbedder,
) -> int:
    engine = ClipDecisionEngine(embedder=embedder)
    assets = store.list_assets()
    ids, vecs = store.load_embeddings(embedder.model_name)
    emb_map = {aid: vecs[i] for i, aid in enumerate(ids)}

    updated = 0
    for asset in assets:
        t0 = time.perf_counter()
        res = engine.decide_image(
            photos_dir / asset.rel_path,
            DEFAULT_QUESTIONS,
            image_emb=emb_map.get(asset.id),
        )
        cat = res["category"]
        light = res["lighting_mood"]
        op = SpecialistOpinion(
            specialist_name="ClipSubjectiveTagger",
            is_subjective=True,
            summary=f"{cat.choice} ({cat.raw_confidence:.2f}), {light.choice} ({light.raw_confidence:.2f})",
            decisions=res,
            confidence=round((cat.raw_confidence + light.raw_confidence) / 2.0, 4),
            abstain=cat.abstain or light.abstain,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )
        store.upsert_opinion(asset.id, op)
        if asset.id in emb_map:
            for spec_op in run_specialists_parallel(asset, str(photos_dir / asset.rel_path), emb_map[asset.id], embedder):
                store.upsert_opinion(asset.id, spec_op)
        updated += 1
    return updated


def curate_for_brief(
    store: PrismStore,
    embedder: ClipEmbedder,
    brief: str,
    *,
    top_k: int = 10,
    diversity_lambda: float = 0.78,
    use_preferences: bool = True,
) -> list[RankedAsset]:
    assets = store.list_assets()
    asset_map = {a.id: a for a in assets}
    ids, vecs = store.load_embeddings(embedder.model_name)
    ordered_assets = [asset_map[aid] for aid in ids if aid in asset_map]
    if not ordered_assets:
        return []

    brief_emb = embedder.encode_text([brief])[0]
    opinions_by_id = {a.id: store.get_opinions(a.id) for a in ordered_assets}
    taste_vec = PreferenceManager(store, embedder.model_name).active_taste_vector() if use_preferences else None
    return rank_for_brief(
        ordered_assets,
        vecs,
        brief_emb,
        opinions_by_id,
        top_k=top_k,
        diversity_lambda=diversity_lambda,
        taste_vector=taste_vec,
    )
