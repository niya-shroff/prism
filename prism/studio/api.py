"""FastAPI server for PRISM Studio (Photography Curator, Preferences, Audio, and Benchmarks)."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from prism.agents.photography import run_specialists_parallel
from prism.core.schemas import FeedbackEvent
from prism.decision.openrouter_client import OpenRouterClient
from prism.evaluation.benchmark import run_benchmark
from prism.evaluation.research_suite import run_architecture_suite
from prism.memory.preferences import PreferenceManager
from prism.memory.store import PrismStore
from prism.orchestrator.automation import (
    check_and_trigger_retraining,
    run_declarative_pipeline,
    scan_and_ingest_new_assets,
)
from prism.orchestrator.moodboard import curate_multimodal_moodboard, ensure_demo_audio_library
from prism.orchestrator.pipeline import curate_for_brief, ingest_from_csv, run_clip_specialists
from prism.perception.audio import AudioMetrics, ClapAudioEmbedder, inspect_wav
from prism.perception.embeddings import ClipEmbedder
from prism.perception.images import inspect_image

ROOT = Path(__file__).resolve().parent.parent.parent
PHOTOS_DIR = ROOT / "data" / "photos"
AUDIO_DIR = ROOT / "data" / "audio"
CSV_PATH = ROOT / "data" / "photos_labels.csv"
DB_PATH = ROOT / "data" / "prism.db"
STATIC_DIR = Path(__file__).resolve().parent / "static"
FRONTEND_DIST = ROOT / "frontend" / "dist"

AUDIO_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="PRISM Studio", version="0.4.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/photos", StaticFiles(directory=str(PHOTOS_DIR)), name="photos")
app.mount("/audio", StaticFiles(directory=str(AUDIO_DIR)), name="audio")
if (FRONTEND_DIST / "assets").exists():
    app.mount("/assets", StaticFiles(directory=str(FRONTEND_DIST / "assets")), name="frontend_assets")

_store: Optional[PrismStore] = None
_embedder: Optional[ClipEmbedder] = None
_clap_embedder: Optional[ClapAudioEmbedder] = None
_openrouter: Optional[OpenRouterClient] = None


def get_store() -> PrismStore:
    global _store
    if _store is None:
        _store = PrismStore(DB_PATH)
    return _store


def get_openrouter() -> OpenRouterClient:
    global _openrouter
    if _openrouter is None:
        _openrouter = OpenRouterClient()
    return _openrouter


def get_embedder() -> ClipEmbedder:
    global _embedder
    if _embedder is None:
        _embedder = ClipEmbedder()
    return _embedder


def get_clap_embedder() -> ClapAudioEmbedder:
    global _clap_embedder
    if _clap_embedder is None:
        _clap_embedder = ClapAudioEmbedder()
    return _clap_embedder


class CurateRequest(BaseModel):
    brief: str
    top_k: Optional[int] = None
    diversity_lambda: float = 0.78
    use_preferences: bool = True
    expand_brief: bool = False


class MoodboardRequest(BaseModel):
    brief: str
    top_k: int = 6
    diversity_lambda: float = 0.78
    use_preferences: bool = True
    expand_brief: bool = False


@app.get("/", response_class=HTMLResponse)
def index() -> FileResponse:
    if (FRONTEND_DIST / "index.html").exists():
        return FileResponse(FRONTEND_DIST / "index.html")
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health() -> dict:
    store = get_store()
    return {
        "status": "ok",
        "assets": len(store.list_assets()),
        "audio_tracks": len(store.list_audio_assets()),
        "feedback": len(store.list_feedback()),
        "runs": len(store.list_runs()),
    }


@app.get("/api/assets")
def list_assets(category: Optional[str] = None, orientation: Optional[str] = None) -> dict:
    store = get_store()
    assets = store.list_assets()
    out = []
    for a in assets:
        if category and a.gold_category != category:
            continue
        if orientation and (not a.metrics or a.metrics.orientation != orientation):
            continue
        ops = store.get_opinions(a.id)
        out.append({"asset": a.model_dump(), "opinions": [o.model_dump() for o in ops]})
    return {"count": len(out), "items": out}


@app.post("/api/ingest")
def ingest() -> dict:
    store = get_store()
    emb = get_embedder()
    n = ingest_from_csv(store, PHOTOS_DIR, CSV_PATH, embedder=emb)
    t = run_clip_specialists(store, PHOTOS_DIR, emb)
    ensure_demo_audio_library(store, AUDIO_DIR)
    return {"ingested": n, "tagged": t}


@app.post("/api/upload")
async def upload_asset(request: Request, filename: Optional[str] = None) -> dict:
    raw_name = filename or request.headers.get("X-Filename") or request.query_params.get("filename")
    if not raw_name:
        raise HTTPException(status_code=400, detail="Missing filename parameter or X-Filename header")
    fname = Path(raw_name).name
    if not fname or fname in {".", ".."}:
        raise HTTPException(status_code=400, detail="Invalid filename")

    body = await request.body()
    if not body:
        raise HTTPException(status_code=400, detail="Empty file payload")

    store = get_store()
    ext = Path(fname).suffix.lower()
    sha256 = hashlib.sha256(body).hexdigest()

    if ext in [".jpg", ".jpeg", ".png", ".webp", ".heic"]:
        upload_dir = PHOTOS_DIR / "uploads"
        upload_dir.mkdir(parents=True, exist_ok=True)
        dest_path = upload_dir / fname
        dest_path.write_bytes(body)

        rel_path = f"uploads/{fname}"
        asset_id = f"photo_{sha256[:10]}"
        asset = inspect_image(dest_path, asset_id=asset_id, rel_path=rel_path)
        store.upsert_asset(asset)

        emb = get_embedder().encode_image(dest_path)
        store.upsert_embedding(asset_id, get_embedder().model_name, emb)

        ops = run_specialists_parallel(asset, str(dest_path), emb, get_embedder())
        for op in ops:
            store.upsert_opinion(asset_id, op)

        return {
            "type": "photo",
            "asset_id": asset_id,
            "rel_path": rel_path,
            "summary": f"Photo indexed and tagged by {len(ops)} specialists",
            "asset": asset.model_dump(),
            "opinions": [o.model_dump() for o in ops],
        }

    elif ext in [".wav", ".mp3", ".ogg", ".flac"]:
        upload_dir = AUDIO_DIR / "uploads"
        upload_dir.mkdir(parents=True, exist_ok=True)
        dest_path = upload_dir / fname
        dest_path.write_bytes(body)

        rel_path = f"audio/uploads/{fname}"
        audio_id = f"audio_{sha256[:10]}"

        clap = get_clap_embedder()
        mood_dist = clap.predict_mood(dest_path) if clap.available else {}
        top_mood = max(mood_dist, key=mood_dist.get) if mood_dist else "serene_minimal"

        try:
            metrics = inspect_wav(dest_path)
        except Exception:
            metrics = AudioMetrics(duration_s=10.0, sample_rate=44100, channels=2, rms_energy=0.2, zero_crossing_rate=0.05, spectral_centroid=600.0)

        store.upsert_audio_asset(
            audio_id=audio_id,
            rel_path=rel_path,
            sha256=sha256,
            metrics=metrics,
            mood_tag=top_mood,
        )

        return {
            "type": "audio",
            "audio_id": audio_id,
            "rel_path": rel_path,
            "top_mood": top_mood,
            "mood_distribution": mood_dist,
            "metrics": metrics.model_dump(),
        }
    else:
        raise HTTPException(status_code=400, detail=f"Unsupported file extension: {ext}")


@app.post("/api/curate")
def curate(req: CurateRequest) -> dict:
    if not req.brief.strip():
        raise HTTPException(status_code=400, detail="brief must not be empty")
    store = get_store()
    if not store.list_assets():
        ingest()
    ranked = curate_for_brief(
        store,
        get_embedder(),
        req.brief,
        top_k=req.top_k,
        diversity_lambda=req.diversity_lambda,
        use_preferences=req.use_preferences,
        openrouter_client=get_openrouter(),
        expand_brief=req.expand_brief,
    )
    return {"brief": req.brief, "count": len(ranked), "results": [r.model_dump() for r in ranked]}


@app.get("/api/audio")
def list_audio() -> dict:
    store = get_store()
    tracks = ensure_demo_audio_library(store, AUDIO_DIR)
    return {"count": len(tracks), "tracks": tracks}


@app.post("/api/moodboard")
def moodboard(req: MoodboardRequest) -> dict:
    if not req.brief.strip():
        raise HTTPException(status_code=400, detail="brief must not be empty")
    store = get_store()
    if not store.list_assets():
        ingest()
    ranked = curate_for_brief(
        store,
        get_embedder(),
        req.brief,
        top_k=req.top_k,
        diversity_lambda=req.diversity_lambda,
        use_preferences=req.use_preferences,
        openrouter_client=get_openrouter(),
        expand_brief=req.expand_brief,
    )
    mb = curate_multimodal_moodboard(store, ranked, req.brief, AUDIO_DIR)
    return mb.model_dump()


@app.get("/api/runs")
def list_runs() -> dict:
    store = get_store()
    runs = store.list_runs()
    return {"count": len(runs), "runs": runs}


@app.get("/api/runs/{run_id}")
def get_run(run_id: str) -> dict:
    store = get_store()
    run = store.get_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail=f"Run {run_id} not found")
    return run


@app.get("/api/runs/{run_id}/traces")
def get_run_traces(run_id: str) -> dict:
    store = get_store()
    run = store.get_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail=f"Run {run_id} not found")
    return {"run_id": run_id, "spans": run.get("spans", []), "steps": run.get("steps", [])}


@app.get("/api/telemetry")
def telemetry() -> dict:
    store = get_store()
    return {
        "telemetry": store.get_telemetry_summary(),
        "openrouter_budget": get_openrouter().budget_status(),
    }


@app.get("/api/governance/audit")
def governance_audit() -> dict:
    store = get_store()
    return {
        "egress_logs": store.list_egress_audit(limit=50),
        "governance_events": store.list_governance_events(limit=50),
    }


@app.post("/api/feedback")
def feedback(event: FeedbackEvent) -> dict:
    row_id = get_store().add_feedback(event)
    return {"id": row_id, "status": "saved"}


@app.get("/api/feedback")
def list_feedback() -> dict:
    store = get_store()
    pm = PreferenceManager(store)
    return {"events": store.list_feedback(), "versions": pm.list_versions()}


@app.post("/api/preferences/train")
def train_preferences() -> dict:
    pm = PreferenceManager(get_store())
    res = pm.train_from_feedback()
    if res is None:
        raise HTTPException(status_code=400, detail="Need at least one accept or reject feedback event first")
    return res


@app.post("/api/preferences/rollback/{version}")
def rollback_preferences(version: int) -> dict:
    pm = PreferenceManager(get_store())
    if not pm.rollback(version):
        raise HTTPException(status_code=404, detail=f"Preference version {version} not found")
    return {"active_version": version}


@app.post("/api/benchmark")
def benchmark() -> dict:
    store = get_store()
    if not store.list_assets():
        ingest()
    return run_benchmark(store, get_embedder(), CSV_PATH)


@app.post("/api/research/evaluate")
def research_evaluate() -> dict:
    store = get_store()
    if not store.list_assets():
        ingest()
    return run_architecture_suite(
        store, get_embedder(), CSV_PATH, PHOTOS_DIR, openrouter_client=get_openrouter()
    )


class PipelineSpecRequest(BaseModel):
    name: str = "studio_pipeline"
    brief: str
    top_k: int = 6
    diversity_lambda: float = 0.78
    use_preferences: bool = True
    expand_brief: bool = False
    auto_ingest: bool = False


@app.post("/api/automation/watch-scan")
def automation_watch_scan() -> dict:
    return scan_and_ingest_new_assets(
        get_store(), PHOTOS_DIR, AUDIO_DIR, get_embedder(), openrouter_client=get_openrouter()
    )


@app.post("/api/automation/retrain-check")
def automation_retrain_check(min_new_feedback: int = 5) -> dict:
    export_path = ROOT / "data" / "laya_feedback_export.jsonl"
    return check_and_trigger_retraining(get_store(), export_path, min_new_feedback=min_new_feedback)


@app.post("/api/automation/pipeline")
def automation_pipeline(req: PipelineSpecRequest) -> dict:
    if not req.brief.strip():
        raise HTTPException(status_code=400, detail="brief must not be empty")
    return run_declarative_pipeline(
        req.model_dump(),
        get_store(),
        get_embedder(),
        PHOTOS_DIR,
        AUDIO_DIR,
        openrouter_client=get_openrouter(),
    )

