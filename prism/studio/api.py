"""FastAPI server for PRISM Studio (Photography Curator, Preferences, and Benchmarks)."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from prism.core.schemas import FeedbackEvent
from prism.evaluation.benchmark import run_benchmark
from prism.memory.preferences import PreferenceManager
from prism.memory.store import PrismStore
from prism.orchestrator.pipeline import curate_for_brief, ingest_from_csv, run_clip_specialists
from prism.perception.embeddings import ClipEmbedder

ROOT = Path(__file__).resolve().parent.parent.parent
PHOTOS_DIR = ROOT / "data" / "photos"
CSV_PATH = ROOT / "data" / "photos_labels.csv"
DB_PATH = ROOT / "data" / "prism.db"
STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(title="PRISM Studio", version="0.2.0")
app.mount("/photos", StaticFiles(directory=str(PHOTOS_DIR)), name="photos")

_store: Optional[PrismStore] = None
_embedder: Optional[ClipEmbedder] = None


def get_store() -> PrismStore:
    global _store
    if _store is None:
        _store = PrismStore(DB_PATH)
    return _store


def get_embedder() -> ClipEmbedder:
    global _embedder
    if _embedder is None:
        _embedder = ClipEmbedder()
    return _embedder


class CurateRequest(BaseModel):
    brief: str
    top_k: int = 10
    diversity_lambda: float = 0.78
    use_preferences: bool = True


@app.get("/", response_class=HTMLResponse)
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health() -> dict:
    store = get_store()
    return {"status": "ok", "assets": len(store.list_assets()), "feedback": len(store.list_feedback())}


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
    return {"ingested": n, "tagged": t}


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
    )
    return {"brief": req.brief, "count": len(ranked), "results": [r.model_dump() for r in ranked]}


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
