"""Small-dataset Laya fine-tuning & Arch E soft-label distillation utilities for PRISM."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from prism.memory.store import PrismStore

PERSONAL_CURATION_QUESTIONS: dict[str, dict[str, Any]] = {
    "curation_fit": {
        "type": "choice",
        "prompt": "Should this photograph be accepted, held for review, or rejected for the brief?",
        "options": [
            {"value": "accept", "criteria": "Strong visual fit for the creative brief and personal taste."},
            {"value": "review", "criteria": "Borderline fit; needs human curator inspection."},
            {"value": "reject", "criteria": "Does not match the brief or quality bar."},
        ],
    },
    "taste_match": {
        "type": "noul",
        "prompt": "Does this photograph align with the curator's personal aesthetic?",
    },
}

ARCH_E_DISTILL_QUESTIONS: dict[str, dict[str, Any]] = {
    "category": {
        "type": "choice",
        "prompt": "Classify the primary photographic category.",
        "options": [
            {"value": "abstract", "criteria": "Abstract patterns, light trails, reflections, or art installations."},
            {"value": "animals", "criteria": "Wildlife, birds, pets, or animals as the main subject."},
            {"value": "cities", "criteria": "Urban scenes, streets, buildings, bridges, or architecture."},
            {"value": "nature", "criteria": "Natural landscapes, mountains, waterfalls, forests, or flowers."},
            {"value": "people", "criteria": "Portrait or candid photograph with people as the main subject."},
        ],
    }
}


def export_feedback_jsonl(store: PrismStore, out_path: Path | str, limit: int = 500) -> int:
    """Export personal curation feedback from PrismStore into Laya {state, questions, expected} JSONL."""
    rows = store.list_feedback(limit=limit)
    assets = {a.id: a for a in store.list_assets()}
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    written = 0
    with out.open("w", encoding="utf-8") as f:
        for fb in rows:
            asset = assets.get(fb["asset_id"])
            action = str(fb.get("action", "review")).lower()
            expected_choice = action if action in ("accept", "reject", "review") else "review"
            state_parts = [f"brief={fb.get('brief', '')}"]
            if asset is not None:
                state_parts.append(f"asset={asset.rel_path}")
                if asset.gold_category:
                    state_parts.append(f"category={asset.gold_category}")
            if fb.get("note"):
                state_parts.append(f"note={fb['note']}")
            record = {
                "state": "; ".join(state_parts),
                "questions": PERSONAL_CURATION_QUESTIONS,
                "expected": {
                    "curation_fit": expected_choice,
                    "taste_match": expected_choice == "accept",
                },
            }
            f.write(json.dumps(record) + "\n")
            written += 1
    return written


def export_arch_e_gold_jsonl(
    items: Sequence[Mapping[str, Any]],
    out_path: Path | str,
    questions: Mapping[str, Mapping[str, Any]] | None = None,
) -> int:
    """Export Arch E specialist ensemble probability distributions under `"gold"` for RLCD distillation."""
    q_map = dict(questions or ARCH_E_DISTILL_QUESTIONS)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    written = 0
    with out.open("w", encoding="utf-8") as f:
        for item in items:
            state = str(item["state"])
            probs = {str(k): float(v) for k, v in item["probabilities"].items()}
            qid = next(iter(q_map.keys()))
            record = {
                "state": state,
                "questions": q_map,
                "gold": {qid: {"probabilities": probs}},
            }
            f.write(json.dumps(record) + "\n")
            written += 1
    return written


def small_dataset_train_config(n_rows: int, *, loss: str = "soft-ce", eval_data: str | None = None):
    """Build Exp 1's small-dataset TrainConfig (4x4 batch, 12 epochs, calib_frac=0.0 under 100 rows)."""
    from laya.train import TrainConfig

    calib_frac = 0.0 if n_rows < 100 else 0.1
    return TrainConfig(
        epochs=12,
        micro_batch=4,
        grad_accum=4,
        loss=loss,
        calib_frac=calib_frac,
        eval_data=eval_data,
    )


def run_laya_dry_run(
    data_path: Path | str,
    model_dir: str = "convaiinnovations/laya-typed-decisions",
    *,
    n_rows: int = 40,
    loss: str = "soft-ce",
) -> dict[str, Any]:
    """Run laya.train.dry_run to inspect token budgets and skipped items before training."""
    from laya.train import dry_run

    cfg = small_dataset_train_config(n_rows, loss=loss)
    return dry_run(data=str(data_path), model_dir=model_dir, config=cfg)


def finetune_or_distill(
    data_path: Path | str,
    output_dir: Path | str,
    *,
    model_dir: str = "convaiinnovations/laya-typed-decisions",
    n_rows: int = 40,
    distill_gold: bool = False,
    eval_data: str | None = None,
):
    """Fine-tune on personal curation labels (soft-ce) or distill Arch E gold probs (rlcd)."""
    from laya.train import finetune

    loss = "rlcd" if distill_gold else "soft-ce"
    cfg = small_dataset_train_config(n_rows, loss=loss, eval_data=eval_data)
    return finetune(
        data=str(data_path),
        output_dir=str(output_dir),
        model_dir=model_dir,
        config=cfg,
    )
