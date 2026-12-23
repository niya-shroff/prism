"""Multi-agent orchestration and verification pipeline (inspired by gemma-harness)."""

from __future__ import annotations

import csv
import time
import uuid
from pathlib import Path

import numpy as np

from prism.agents.photography import run_specialists_parallel
from prism.aggregator.ranker import rank_for_brief
from prism.core.schemas import RankedAsset, SpecialistOpinion
from prism.decision.clip_engine import ClipDecisionEngine
from prism.decision.openrouter_client import OpenRouterClient, OpenRouterResponse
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


class HarnessOrchestrator:
    """State-machine orchestrator with deterministic checks, verification, recovery, and trace spans."""

    def __init__(
        self,
        store: PrismStore,
        embedder: ClipEmbedder,
        openrouter_client: OpenRouterClient | None = None,
    ):
        self.store = store
        self.embedder = embedder
        self.openrouter_client = openrouter_client

    def _new_span_id(self) -> str:
        return f"sp_{uuid.uuid4().hex[:12]}"

    def execute_run(
        self,
        brief: str,
        top_k: int | None = None,
        diversity_lambda: float = 0.78,
        use_preferences: bool = True,
        expand_brief: bool = False,
    ) -> tuple[list[RankedAsset], dict]:
        run_id = f"run_{uuid.uuid4().hex[:10]}"
        root_span_id = self._new_span_id()
        t_start = time.perf_counter()

        # Step 1: Planning
        t_plan = time.perf_counter()
        plan = {
            "brief": brief,
            "target_k": top_k,
            "diversity_lambda": diversity_lambda,
            "max_redundancy_allowed": 0.88,
            "min_pool_size": 1 if top_k is None else min(top_k, 5),
            "expand_brief": expand_brief,
        }
        self.store.record_run(run_id, brief, "planning", plan)
        self.store.record_step(run_id, 1, "plan", True, {"plan": plan})
        self.store.record_span(
            self._new_span_id(),
            run_id,
            "plan",
            parent_span_id=root_span_id,
            duration_ms=(time.perf_counter() - t_plan) * 1000.0,
            attributes={"target_k": top_k, "diversity_lambda": diversity_lambda},
        )

        # Step 2: Late Preconditions Check
        t_check = time.perf_counter()
        assets = self.store.list_assets()
        ids, vecs = self.store.load_embeddings(self.embedder.model_name)
        preconditions_met = len(ids) >= plan["min_pool_size"] and vecs.shape[0] > 0
        self.store.record_step(
            run_id, 2, "late_checks", preconditions_met,
            {"available_assets": len(assets), "embedded_assets": len(ids)}
        )
        self.store.record_span(
            self._new_span_id(),
            run_id,
            "late_checks",
            parent_span_id=root_span_id,
            status="ok" if preconditions_met else "error",
            duration_ms=(time.perf_counter() - t_check) * 1000.0,
            attributes={"available_assets": len(assets), "embedded_assets": len(ids)},
        )
        if not preconditions_met:
            self.store.update_run(run_id, "failed", {"error": "Insufficient asset pool"})
            self.store.record_span(
                root_span_id,
                run_id,
                "execute_run",
                kind="server",
                status="error",
                duration_ms=(time.perf_counter() - t_start) * 1000.0,
                attributes={"error": "Insufficient asset pool"},
            )
            return [], {"status": "failed", "run_id": run_id}

        # Optional Step 2b: OpenRouter Brief Expansion (System 2 query rewriting)
        effective_brief = brief
        openrouter_meta: dict | None = None
        if expand_brief and self.openrouter_client is not None:
            t_exp = time.perf_counter()
            effective_brief, exp_resp = self.openrouter_client.expand_brief(brief)
            self._log_openrouter_span(run_id, root_span_id, "openrouter.expand_brief", exp_resp, t_exp)
            openrouter_meta = {
                "model": exp_resp.model,
                "fallback_used": exp_resp.fallback_used,
                "tokens": exp_resp.total_tokens,
                "cost_usd": exp_resp.estimated_cost_usd,
            }

        # Step 3: Execution
        t_exec = time.perf_counter()
        asset_map = {a.id: a for a in assets}
        ordered_assets = [asset_map[aid] for aid in ids if aid in asset_map]
        brief_emb = self.embedder.encode_text([effective_brief])[0]
        opinions_by_id = {a.id: self.store.get_opinions(a.id) for a in ordered_assets}
        taste_vec = PreferenceManager(self.store, self.embedder.model_name).active_taste_vector() if use_preferences else None

        ranked = rank_for_brief(
            ordered_assets,
            vecs,
            brief_emb,
            opinions_by_id,
            top_k=top_k,
            diversity_lambda=diversity_lambda,
            taste_vector=taste_vec,
        )
        self.store.record_step(
            run_id, 3, "execute", True,
            {"ranked_count": len(ranked), "top_score": ranked[0].final_score if ranked else 0.0}
        )
        self.store.record_span(
            self._new_span_id(),
            run_id,
            "rank_for_brief",
            parent_span_id=root_span_id,
            duration_ms=(time.perf_counter() - t_exec) * 1000.0,
            attributes={
                "ranked_count": len(ranked),
                "top_score": round(ranked[0].final_score, 4) if ranked else 0.0,
                "abstain_count": sum(1 for r in ranked if r.abstain_any),
            },
        )

        # Step 4: Deterministic Verification (Clean-context inspector)
        t_ver = time.perf_counter()
        verifications = self._verify(ranked, ids, vecs, plan)
        all_passed = all(v["passed"] for v in verifications.values())
        self.store.record_step(run_id, 4, "verify", all_passed, {"verifications": verifications})
        self.store.record_span(
            self._new_span_id(),
            run_id,
            "_verify",
            parent_span_id=root_span_id,
            status="ok" if all_passed else "warn",
            duration_ms=(time.perf_counter() - t_ver) * 1000.0,
            attributes=verifications,
        )

        # Step 5: Recovery (if verification failed)
        recovered = False
        if not all_passed:
            t_rec = time.perf_counter()
            recovered_lambda = max(0.40, diversity_lambda - 0.25)
            ranked = rank_for_brief(
                ordered_assets,
                vecs,
                brief_emb,
                opinions_by_id,
                top_k=top_k,
                diversity_lambda=recovered_lambda,
                taste_vector=taste_vec,
            )
            verifications = self._verify(ranked, ids, vecs, plan)
            recovered = all(v["passed"] for v in verifications.values())
            self.store.record_step(run_id, 5, "recover", recovered, {"recovered_lambda": recovered_lambda})
            self.store.record_span(
                self._new_span_id(),
                run_id,
                "recover",
                parent_span_id=root_span_id,
                status="ok" if recovered else "error",
                duration_ms=(time.perf_counter() - t_rec) * 1000.0,
                attributes={"recovered_lambda": recovered_lambda, "recovered": recovered},
            )

        # Step 6: Goal Check & Remember
        status = "completed" if (all_passed or recovered) else "imperfect"
        total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
        run_summary = {
            "run_id": run_id,
            "status": status,
            "verifications": verifications,
            "duration_ms": total_ms,
            "result_count": len(ranked),
            "effective_brief": effective_brief,
            "openrouter": openrouter_meta,
        }
        self.store.update_run(run_id, status, run_summary)
        self.store.record_span(
            root_span_id,
            run_id,
            "execute_run",
            kind="server",
            status="ok" if status == "completed" else "warn",
            duration_ms=total_ms,
            attributes={"result_count": len(ranked), "status": status},
        )
        return ranked, run_summary

    def _log_openrouter_span(
        self,
        run_id: str,
        parent_span_id: str,
        name: str,
        resp: OpenRouterResponse,
        t_start: float,
    ) -> None:
        self.store.record_span(
            self._new_span_id(),
            run_id,
            name,
            parent_span_id=parent_span_id,
            kind="client",
            status="fallback" if resp.fallback_used else "ok",
            duration_ms=resp.latency_ms or ((time.perf_counter() - t_start) * 1000.0),
            attributes={
                "model": resp.model,
                "prompt_id": resp.prompt_id,
                "prompt_version": resp.prompt_version,
                "total_tokens": resp.total_tokens,
                "cost_usd": resp.estimated_cost_usd,
                "fallback_used": resp.fallback_used,
                "fallback_reason": resp.fallback_reason,
            },
        )
        self.store.record_egress_audit(
            run_id=run_id,
            model=resp.model,
            prompt_id=resp.prompt_id,
            prompt_version=resp.prompt_version,
            payload_hash=resp.payload_hash,
            prompt_tokens=resp.prompt_tokens,
            completion_tokens=resp.completion_tokens,
            total_tokens=resp.total_tokens,
            estimated_cost_usd=resp.estimated_cost_usd,
            latency_ms=resp.latency_ms,
            fallback_used=resp.fallback_used,
            fallback_reason=resp.fallback_reason,
            status="fallback" if resp.fallback_used else "ok",
        )

    def _verify(self, ranked: list[RankedAsset], all_ids: list[str], vecs: np.ndarray, plan: dict) -> dict:
        """Deterministic checks inspired by gemma-harness."""
        checks = {}
        # 1. Count check
        checks["count_check"] = {
            "passed": len(ranked) >= 1 if plan["target_k"] is None else len(ranked) == min(plan["target_k"], len(all_ids)),
            "actual": len(ranked),
            "expected": len(all_ids) if plan["target_k"] is None else plan["target_k"],
        }
        # 2. Redundancy check (Max pairwise cosine similarity)
        if len(ranked) > 1:
            id_to_idx = {aid: i for i, aid in enumerate(all_ids)}
            sel_vecs = np.stack([vecs[id_to_idx[r.asset.id]] for r in ranked if r.asset.id in id_to_idx])
            sim_matrix = sel_vecs @ sel_vecs.T
            np.fill_diagonal(sim_matrix, 0.0)
            max_redundancy = float(sim_matrix.max())
            checks["redundancy_check"] = {
                "passed": max_redundancy <= plan["max_redundancy_allowed"],
                "max_similarity": round(max_redundancy, 4),
                "threshold": plan["max_redundancy_allowed"],
            }
        else:
            checks["redundancy_check"] = {"passed": True, "max_similarity": 0.0}

        # 3. Grounding check: verify every ranked asset has specialist opinions
        has_opinions = all(len(r.opinions) >= 2 for r in ranked)
        checks["grounding_check"] = {"passed": has_opinions}

        return checks


def curate_for_brief(
    store: PrismStore,
    embedder: ClipEmbedder,
    brief: str,
    *,
    top_k: int | None = None,
    diversity_lambda: float = 0.78,
    use_preferences: bool = True,
    openrouter_client: OpenRouterClient | None = None,
    expand_brief: bool = False,
) -> list[RankedAsset]:
    """Execute curation using the HarnessOrchestrator."""
    orchestrator = HarnessOrchestrator(store, embedder, openrouter_client=openrouter_client)
    ranked, _ = orchestrator.execute_run(
        brief,
        top_k=top_k,
        diversity_lambda=diversity_lambda,
        use_preferences=use_preferences,
        expand_brief=expand_brief,
    )
    return ranked
