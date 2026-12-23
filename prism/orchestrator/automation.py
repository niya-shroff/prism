"""AI Workflow Automation: watch-folder auto-ingest, Laya retraining loop, and declarative pipelines."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Optional

from prism.agents.photography import run_specialists_parallel
from prism.core.schemas import SpecialistOpinion
from prism.decision.laya_distill import export_feedback_jsonl
from prism.decision.openrouter_client import OpenRouterClient
from prism.memory.preferences import PreferenceManager
from prism.memory.store import PrismStore
from prism.orchestrator.moodboard import curate_multimodal_moodboard
from prism.orchestrator.pipeline import HarnessOrchestrator
from prism.perception.audio import AudioMetrics, ClapAudioEmbedder, inspect_wav
from prism.perception.embeddings import ClipEmbedder
from prism.perception.images import IMAGE_EXTS, inspect_image, sha256_file

AUDIO_EXTS = {".wav", ".mp3", ".ogg", ".flac"}


def scan_and_ingest_new_assets(
    store: PrismStore,
    photos_dir: Path,
    audio_dir: Path,
    embedder: ClipEmbedder,
    openrouter_client: Optional[OpenRouterClient] = None,
) -> dict[str, int]:
    """Scan photos_dir and audio_dir for new unindexed files and ingest them."""
    existing_photos = {a.rel_path for a in store.list_assets()}
    existing_audio = {a["rel_path"] for a in store.list_audio_assets()}
    new_photos = 0
    new_audio = 0

    if photos_dir.exists():
        for path in sorted(photos_dir.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in IMAGE_EXTS:
                continue
            rel = path.relative_to(photos_dir).as_posix()
            if rel in existing_photos:
                continue
            digest = sha256_file(path)
            asset_id = f"photo_{digest[:10]}"
            asset = inspect_image(path, asset_id=asset_id, rel_path=rel)
            store.upsert_asset(asset)
            emb = embedder.encode_image(path)
            store.upsert_embedding(asset_id, embedder.model_name, emb)
            if asset.metrics:
                m = asset.metrics
                store.upsert_opinion(
                    asset_id,
                    SpecialistOpinion(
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
                    ),
                )
            for op in run_specialists_parallel(asset, str(path), emb, embedder, openrouter_client=openrouter_client):
                store.upsert_opinion(asset_id, op)
            new_photos += 1

    if audio_dir.exists():
        clap = ClapAudioEmbedder()
        for path in sorted(audio_dir.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in AUDIO_EXTS:
                continue
            rel = f"audio/{path.relative_to(audio_dir).as_posix()}"
            if rel in existing_audio:
                continue
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            audio_id = f"audio_{digest[:10]}"
            try:
                metrics = inspect_wav(path)
            except Exception:
                metrics = AudioMetrics(
                    duration_s=4.0,
                    sample_rate=44100,
                    channels=1,
                    rms_energy=0.2,
                    zero_crossing_rate=0.05,
                    spectral_centroid=500.0,
                )
            mood_dist = clap.predict_mood(path) if clap.available else {}
            top_mood = max(mood_dist, key=mood_dist.get) if mood_dist else "serene_minimal"
            store.upsert_audio_asset(
                audio_id=audio_id,
                rel_path=rel,
                sha256=digest,
                metrics=metrics,
                mood_tag=top_mood,
            )
            new_audio += 1

    if new_photos or new_audio:
        store.record_governance_event(
            "watch_folder_ingest",
            "media_library",
            details={"new_photos": new_photos, "new_audio": new_audio},
        )
    return {"new_photos": new_photos, "new_audio": new_audio}


def check_and_trigger_retraining(
    store: PrismStore,
    export_jsonl_path: Path,
    min_new_feedback: int = 5,
) -> dict[str, Any]:
    """Export Laya distillation JSONL and promote preference weights only if pairwise accuracy improves."""
    events = store.list_feedback(limit=500)
    actionable = [e for e in events if e["action"] in ("accept", "reject")]
    pm = PreferenceManager(store)
    versions = pm.list_versions()
    prev_n = (versions[0]["n_accept"] + versions[0]["n_reject"]) if versions else 0
    prev_acc = versions[0].get("pairwise_acc") if versions else None
    prev_version = versions[0]["version"] if versions else None

    if len(actionable) - prev_n < min_new_feedback:
        return {
            "triggered": False,
            "reason": f"Need {min_new_feedback} new feedback events (current delta={len(actionable) - prev_n})",
        }

    exported = export_feedback_jsonl(store, export_jsonl_path)
    trained = pm.train_from_feedback()
    if not trained:
        return {"triggered": False, "reason": "Training returned no weights", "exported_rows": exported}

    new_acc = trained.get("pairwise_acc")
    promoted = True
    if prev_acc is not None and new_acc is not None and new_acc < prev_acc and prev_version is not None:
        pm.rollback(prev_version)
        promoted = False

    store.record_governance_event(
        "automated_retrain",
        "preference_and_laya_distill",
        version=str(trained["version"]),
        details={
            "exported_rows": exported,
            "prev_acc": prev_acc,
            "new_acc": new_acc,
            "promoted": promoted,
        },
    )
    return {
        "triggered": True,
        "promoted": promoted,
        "exported_rows": exported,
        "export_path": str(export_jsonl_path),
        "result": trained,
    }


def run_declarative_pipeline(
    spec: dict[str, Any],
    store: PrismStore,
    embedder: ClipEmbedder,
    photos_dir: Path,
    audio_dir: Path,
    openrouter_client: Optional[OpenRouterClient] = None,
) -> dict[str, Any]:
    """Execute a declarative curation workflow (ingest -> curate -> verify -> moodboard -> export)."""
    name = str(spec.get("name", "unnamed_pipeline"))
    brief = str(spec.get("brief", "Curate cohesive editorial portfolio"))
    top_k = int(spec.get("top_k", 6))
    diversity_lambda = float(spec.get("diversity_lambda", 0.78))
    expand_brief = bool(spec.get("expand_brief", False))

    ingest_res = {"new_photos": 0, "new_audio": 0}
    if spec.get("auto_ingest", True):
        ingest_res = scan_and_ingest_new_assets(
            store, photos_dir, audio_dir, embedder, openrouter_client=openrouter_client
        )

    orchestrator = HarnessOrchestrator(store, embedder, openrouter_client=openrouter_client)
    ranked, run_summary = orchestrator.execute_run(
        brief,
        top_k=top_k,
        diversity_lambda=diversity_lambda,
        use_preferences=bool(spec.get("use_preferences", True)),
        expand_brief=expand_brief,
    )

    if run_summary.get("status") not in ("completed", "imperfect"):
        return {"pipeline": name, "status": "blocked_by_verification", "run_summary": run_summary}

    mb = curate_multimodal_moodboard(store, ranked, brief, audio_dir)
    bundle = {
        "pipeline": name,
        "status": "completed",
        "ingest": ingest_res,
        "run_summary": run_summary,
        "moodboard": mb.model_dump(),
    }

    export_path_str = spec.get("export_path")
    if export_path_str:
        out_path = Path(export_path_str)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(bundle, indent=2), encoding="utf-8")
        bundle["exported_to"] = str(out_path)

    store.record_governance_event(
        "declarative_pipeline_run",
        name,
        version=run_summary.get("run_id"),
        details={"status": bundle["status"], "result_count": len(ranked)},
    )
    return bundle
