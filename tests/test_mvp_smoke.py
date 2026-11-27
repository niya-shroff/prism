"""End-to-end smoke test for PRISM Photography MVP: ingest, tag, curate, and feedback."""

import time
from pathlib import Path

from prism.core.schemas import FeedbackEvent
from prism.memory.store import PrismStore
from prism.orchestrator.pipeline import curate_for_brief, ingest_from_csv, run_clip_specialists
from prism.perception.embeddings import ClipEmbedder

ROOT = Path(__file__).resolve().parent.parent
PHOTOS_DIR = ROOT / "data" / "photos"
CSV_PATH = ROOT / "data" / "photos_labels.csv"
DB_PATH = ROOT / "data" / "prism.db"


def main() -> None:
    t0 = time.perf_counter()
    store = PrismStore(DB_PATH)
    embedder = ClipEmbedder()

    n = ingest_from_csv(store, PHOTOS_DIR, CSV_PATH, embedder=embedder)
    assert n >= 79, f"Expected at least 79 ingested assets, got {n}"

    t = run_clip_specialists(store, PHOTOS_DIR, embedder)
    assert t >= 79, f"Expected at least 79 tagged assets, got {t}"

    brief = (
        "Find 10 photographs that feel cinematic, atmospheric and melancholic. "
        "Prioritize interesting lighting, strong composition and visual coherence."
    )
    ranked = curate_for_brief(store, embedder, brief, top_k=10)
    assert len(ranked) == 10, f"Expected 10 ranked results, got {len(ranked)}"

    print(f"Ingested & tagged {n} photos in {time.perf_counter() - t0:.2f}s. Top 10 for brief:")
    for i, item in enumerate(ranked, 1):
        print(f"  {i:2d}. [{item.final_score:.3f}] {item.asset.rel_path} -> {item.explanation}")

    fb_id = store.add_feedback(
        FeedbackEvent(asset_id=ranked[0].asset.id, brief=brief, action="accept", note="smoke test")
    )
    assert fb_id >= 1
    store.close()
    print("MVP smoke test PASSED.")


if __name__ == "__main__":
    main()
