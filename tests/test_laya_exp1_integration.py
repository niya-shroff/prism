"""Tests for Laya Exp 1 integration in PRISM (LayaTextEngine, distillation, positive control)."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from prism.core.schemas import Asset, FeedbackEvent
from prism.decision.laya_distill import (
    export_arch_e_gold_jsonl,
    export_feedback_jsonl,
    small_dataset_train_config,
)
from prism.decision.laya_engine import BRIEF_TRIAGE_QUESTIONS, LayaTextEngine
from prism.evaluation.positive_control import build_positive_control_rows, run_positive_control_check
from prism.memory.store import PrismStore


class _MockAgent:
    def predict(self, state: str, questions: dict):
        answers = {}
        for qid, q in questions.items():
            qtype = q["type"]
            if qtype == "choice":
                opts = [o["value"] for o in q["options"]]
                chosen = opts[0]
                for o in opts:
                    if f"label={o}" in state:
                        chosen = o
                        break
                probs = {o: (0.85 if o == chosen else 0.15 / max(len(opts) - 1, 1)) for o in opts}
                answers[qid] = {"type": "choice", "choice": chosen, "probabilities": probs, "answer_confidence": 0.85}
            elif qtype == "score":
                answers[qid] = {
                    "type": "score",
                    "score": 1.5,
                    "probabilities": {"0": 0.1, "1": 0.3, "2": 0.6},
                    "answer_confidence": 0.6,
                }
            else:
                answers[qid] = {"type": "noul", "noul": 0.05, "answer_confidence": 0.95}
        return {"answers": answers, "usage": {"output_tokens": 0}}


def test_laya_text_engine_brief_triage() -> None:
    eng = LayaTextEngine()
    eng._agent = _MockAgent()
    res = eng.decide_brief("Find 10 moody atmospheric street photos at dusk.")
    assert set(res.keys()) == set(BRIEF_TRIAGE_QUESTIONS.keys())
    assert res["intent"].choice == "mood_curation"
    assert res["strictness"].score == 2
    assert res["safety_flag"].noul == 0.05


def test_small_dataset_config_and_exports() -> None:
    cfg_small = small_dataset_train_config(n_rows=40, loss="soft-ce")
    assert cfg_small.micro_batch == 4
    assert cfg_small.grad_accum == 4
    assert cfg_small.epochs == 12
    assert cfg_small.calib_frac == 0.0

    cfg_large = small_dataset_train_config(n_rows=250, loss="rlcd")
    assert cfg_large.calib_frac == 0.1
    assert cfg_large.loss == "rlcd"

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        store = PrismStore(tmp_dir / "test_prism.db")
        store.upsert_asset(
            Asset(
                id="a1",
                rel_path="nature/001.jpg",
                split="train",
                gold_category="nature",
                sha256="abc123",
            )
        )
        store.add_feedback(FeedbackEvent(asset_id="a1", brief="Moody forest", action="accept", note="Great light"))

        fb_jsonl = tmp_dir / "feedback.jsonl"
        n_fb = export_feedback_jsonl(store, fb_jsonl)
        assert n_fb == 1
        row = json.loads(fb_jsonl.read_text(encoding="utf-8").strip())
        assert row["expected"]["curation_fit"] == "accept"
        assert row["expected"]["taste_match"] is True
        store.close()

        gold_jsonl = tmp_dir / "arch_e_gold.jsonl"
        n_gold = export_arch_e_gold_jsonl(
            [{"state": "asset=nature/001.jpg", "probabilities": {"nature": 0.9, "cities": 0.1}}],
            gold_jsonl,
        )
        assert n_gold == 1
        g_row = json.loads(gold_jsonl.read_text(encoding="utf-8").strip())
        assert g_row["gold"]["category"]["probabilities"]["nature"] == 0.9


def test_positive_control_check() -> None:
    rows = build_positive_control_rows(classes=("accept", "reject"), n_per_class=2)
    assert len(rows) == 4
    assert rows[0]["state"].startswith("label=accept; ")

    eng = LayaTextEngine()
    eng._agent = _MockAgent()
    report = run_positive_control_check(engine=eng, classes=("accept", "reject"), n_per_class=2)
    assert report["total"] == 4
    assert report["accuracy"] == 1.0


if __name__ == "__main__":
    test_laya_text_engine_brief_triage()
    test_small_dataset_config_and_exports()
    test_positive_control_check()
    print("PRISM Laya Exp 1 integration tests PASSED.")
