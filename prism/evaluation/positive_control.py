"""Positive-control sanity check from laya_exp Exp 1 for PRISM evaluation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

from prism.decision.laya_engine import LayaTextEngine


def build_positive_control_rows(classes: Sequence[str] = ("accept", "reject"), n_per_class: int = 10) -> list[dict[str, Any]]:
    """Generate trivial `label=<class>; ` rows to separate optimizer issues from data signal issues."""
    questions = {
        "curation_fit": {
            "type": "choice",
            "prompt": "Classify the curation label.",
            "options": [{"value": c, "criteria": f"Labeled as {c}."} for c in classes],
        }
    }
    rows: list[dict[str, Any]] = []
    for c in classes:
        for i in range(n_per_class):
            rows.append(
                {
                    "state": f"label={c}; sample_idx={i}; brief=positive control sanity check",
                    "questions": questions,
                    "expected": {"curation_fit": c},
                }
            )
    return rows


def write_positive_control_jsonl(out_path: Path | str, classes: Sequence[str] = ("accept", "reject"), n_per_class: int = 10) -> Path:
    rows = build_positive_control_rows(classes=classes, n_per_class=n_per_class)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return out


def run_positive_control_check(
    engine: LayaTextEngine | None = None,
    classes: Sequence[str] = ("accept", "reject"),
    n_per_class: int = 3,
) -> dict[str, Any]:
    """Evaluate LayaTextEngine on `label=<class>; ` positive-control rows."""
    eng = engine or LayaTextEngine()
    rows = build_positive_control_rows(classes=classes, n_per_class=n_per_class)
    correct = 0
    details = []
    for r in rows:
        res = eng.decide_text(r["state"], r["questions"])["curation_fit"]
        expected = r["expected"]["curation_fit"]
        ok = res.choice == expected
        correct += int(ok)
        details.append(
            {
                "expected": expected,
                "predicted": res.choice,
                "confidence": res.raw_confidence,
                "latency_ms": res.latency_ms,
                "correct": ok,
            }
        )
    accuracy = round(correct / max(len(rows), 1), 4)
    return {
        "total": len(rows),
        "correct": correct,
        "accuracy": accuracy,
        "details": details,
    }
