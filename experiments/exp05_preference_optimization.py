"""Phase 5 Experiment: Preference Optimization and Held-out Ranking Gain."""

import time
from pathlib import Path

import numpy as np

from prism.core.schemas import FeedbackEvent
from prism.memory.preferences import PreferenceManager
from prism.memory.store import PrismStore
from prism.perception.embeddings import ClipEmbedder

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "data" / "prism.db"


def main() -> None:
    store = PrismStore(DB_PATH)
    embedder = ClipEmbedder()
    pm = PreferenceManager(store, embedder.model_name)

    # Load assets
    assets = store.list_assets()
    ids, vecs = store.load_embeddings(embedder.model_name)
    emb_map = {aid: vecs[i] for i, aid in enumerate(ids)}

    # Define user taste pattern: prefers "nature" / "waterfall" over "cities"
    nature_assets = [a for a in assets if a.gold_category == "nature"]
    cities_assets = [a for a in assets if a.gold_category == "cities"]

    # Split into train feedback and held-out test sets
    train_nature = nature_assets[:10]
    test_nature = nature_assets[10:]
    train_cities = cities_assets[:10]
    test_cities = cities_assets[10:]

    brief = "Atmospheric tranquil landscape"

    # Log feedback events
    for a in train_nature:
        store.add_feedback(FeedbackEvent(asset_id=a.id, brief=brief, action="accept", note="loves tranquil nature"))
    for a in train_cities:
        store.add_feedback(FeedbackEvent(asset_id=a.id, brief=brief, action="reject", note="dislikes busy cities"))

    # Train optimized preference model
    t0 = time.perf_counter()
    res = pm.train_from_feedback(optimize_margin=True)
    train_ms = (time.perf_counter() - t0) * 1000.0
    print(f"Trained Preference Model v{res['version']} in {train_ms:.2f}ms: pairwise accuracy on train = {res['pairwise_acc']}")

    taste_vec = pm.active_taste_vector()
    assert taste_vec is not None

    # Evaluate held-out ranking accuracy on unseen nature vs cities photos
    test_nat_vecs = np.stack([emb_map[a.id] for a in test_nature if a.id in emb_map])
    test_cit_vecs = np.stack([emb_map[a.id] for a in test_cities if a.id in emb_map])

    nat_scores = test_nat_vecs @ taste_vec
    cit_scores = test_cit_vecs @ taste_vec

    # Held-out pairwise accuracy: percent of (nature, city) pairs where nature is ranked higher
    pair_wins = (nat_scores[:, np.newaxis] > cit_scores[np.newaxis, :]).mean()
    print(f"Held-out test pairwise ranking accuracy: {pair_wins * 100:.2f}% (nature ranked above city)")
    print(f"Mean score on held-out preferred (nature): {float(nat_scores.mean()):.4f}")
    print(f"Mean score on held-out rejected (cities): {float(cit_scores.mean()):.4f}")

    assert pair_wins >= 0.85, f"Expected at least 85% held-out ranking accuracy, got {pair_wins:.2f}"
    print("Phase 5 preference optimization test PASSED.")
    store.close()


if __name__ == "__main__":
    main()
