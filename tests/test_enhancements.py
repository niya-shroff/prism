"""Regression & integration tests for OpenRouter, Governance, Observability, Arch G, and Automation."""

from __future__ import annotations

import tempfile
from pathlib import Path

from fastapi.testclient import TestClient

from prism.agents.photography import verify_critique_factuality
from prism.core.schemas import FeedbackEvent, SpecialistOpinion
from prism.decision.governance import EgressPolicy, sanitize_for_egress, strip_sensitive_exif
from prism.decision.openrouter_client import OpenRouterClient
from prism.memory.store import PrismStore
from prism.orchestrator.automation import check_and_trigger_retraining, scan_and_ingest_new_assets
from prism.perception.embeddings import ClipEmbedder
from prism.studio.api import app


def test_privacy_and_governance() -> None:
    clean_exif, stripped = strip_sensitive_exif(
        {"GPSLatitude": "42.0", "Make": "Fujifilm", "Model": "X-T5", "FNumber": 2.8}
    )
    assert "GPSLatitude" in stripped
    assert "Make" in stripped
    assert clean_exif == {"FNumber": 2.8}

    blocked = sanitize_for_egress("hello", has_raw_media=True)
    assert not blocked.allowed

    redacted = sanitize_for_egress("File at /Users/niyas/secret.jpg by user@example.com with sk-1234567890")
    assert redacted.allowed
    assert "/Users/niyas" not in redacted.sanitized_text
    assert "user@example.com" not in redacted.sanitized_text
    assert "sk-1234567890" not in redacted.sanitized_text


def test_openrouter_policy_and_fallback() -> None:
    # Unconfigured client falls back cleanly
    client = OpenRouterClient(api_key="", model="openrouter/free")
    resp = client.chat("Describe sunset", local_fallback_fn=lambda: "local-sunset")
    assert resp.fallback_used is True
    assert resp.text == "local-sunset"

    # Disallowed model rejected even if key is set
    policy = EgressPolicy(allowed_models=["openrouter/free"])
    client2 = OpenRouterClient(api_key="sk-or-v1-testdummy", policy=policy)
    resp2 = client2.chat("hi", model="unauthorized/model", local_fallback_fn=lambda: "safe-fb")
    assert resp2.fallback_used is True
    assert "allowlist" in (resp2.fallback_reason or "")
    assert resp2.text == "safe-fb"

    # Brief expansion fallback
    expanded, exp_resp = client.expand_brief("moody waterfall")
    assert expanded == "moody waterfall"
    assert exp_resp.fallback_used is True


def test_factuality_critic() -> None:
    ops = [
        SpecialistOpinion(
            specialist_name="LightingSpecialist",
            is_subjective=False,
            summary="low-key, warm tone, high-contrast",
            confidence=1.0,
            abstain=False,
        ),
        SpecialistOpinion(
            specialist_name="CompositionSpecialist",
            is_subjective=False,
            summary="landscape (1.50), crisp focus",
            confidence=1.0,
            abstain=False,
        ),
    ]
    bad = verify_critique_factuality("A bright daylight portrait orientation scene with cool tone.", ops)
    assert bad["grounded"] is False
    assert len(bad["violations"]) == 3

    good = verify_critique_factuality("A low-key landscape frame with warm tone and crisp focus.", ops)
    assert good["grounded"] is True
    assert good["score"] == 1.0


def test_store_traces_and_audit() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        store = PrismStore(Path(tmp) / "test.db")
        store.record_run("run_test1", "test brief", "completed", {"target_k": 3})
        store.record_span("sp_1", "run_test1", "plan", duration_ms=1.2, attributes={"k": 3})
        store.record_egress_audit(
            run_id="run_test1",
            model="local-fallback",
            prompt_id="brief_expand_v1",
            prompt_version="1.0.0",
            payload_hash="abc123",
            prompt_tokens=0,
            completion_tokens=0,
            total_tokens=0,
            estimated_cost_usd=0.0,
            latency_ms=0.5,
            fallback_used=True,
            fallback_reason="offline",
            status="fallback",
        )
        store.record_governance_event("preference_promoted", "taste_vector", version="1")

        spans = store.get_run_spans("run_test1")
        assert len(spans) == 1
        assert spans[0]["name"] == "plan"

        tel = store.get_telemetry_summary()
        assert tel["total_runs"] == 1
        assert tel["openrouter_calls"] == 1
        assert tel["openrouter_fallback_rate"] == 1.0
        assert len(store.list_governance_events()) == 1
        store.close()


def test_studio_new_endpoints() -> None:
    client = TestClient(app)

    cur = client.post("/api/curate", json={"brief": "moody waterfall", "top_k": 3, "expand_brief": True})
    assert cur.status_code == 200
    assert cur.json()["count"] == 3

    tel = client.get("/api/telemetry")
    assert tel.status_code == 200
    assert "telemetry" in tel.json()
    assert "openrouter_budget" in tel.json()

    gov = client.get("/api/governance/audit")
    assert gov.status_code == 200
    assert "egress_logs" in gov.json()
    assert "governance_events" in gov.json()

    runs = client.get("/api/runs").json()["runs"]
    assert len(runs) >= 1
    run_id = runs[0]["run_id"]
    tr = client.get(f"/api/runs/{run_id}/traces")
    assert tr.status_code == 200
    assert len(tr.json()["spans"]) >= 4

    res = client.post("/api/research/evaluate")
    assert res.status_code == 200
    archs = res.json()["architectures"]
    arch_ids = [a["id"] for a in archs]
    assert "G" in arch_ids
    assert "groundedness" in res.json()

    pipe = client.post(
        "/api/automation/pipeline",
        json={"name": "smoke_drop", "brief": "warm golden landscape", "top_k": 3, "auto_ingest": False},
    )
    assert pipe.status_code == 200
    assert pipe.json()["status"] == "completed"
    assert "moodboard" in pipe.json()


def test_watch_scan_and_retrain_loop() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        store = PrismStore(tmp_path / "auto.db")
        photos_dir = tmp_path / "photos"
        audio_dir = tmp_path / "audio"
        photos_dir.mkdir()
        audio_dir.mkdir()

        # Copy 2 real sample photos + 1 wav into temp watch folders
        root = Path(__file__).resolve().parent.parent
        sample_imgs = list((root / "data" / "photos").glob("**/*.JPG"))[:2]
        for i, src in enumerate(sample_imgs):
            (photos_dir / f"sample_{i}.jpg").write_bytes(src.read_bytes())

        embedder = ClipEmbedder()
        res = scan_and_ingest_new_assets(store, photos_dir, audio_dir, embedder)
        assert res["new_photos"] == 2

        # Second scan should be a no-op
        res2 = scan_and_ingest_new_assets(store, photos_dir, audio_dir, embedder)
        assert res2["new_photos"] == 0

        # Add feedback events to trigger retraining loop
        assets = store.list_assets()
        store.add_feedback(FeedbackEvent(asset_id=assets[0].id, brief="test", action="accept"))
        store.add_feedback(FeedbackEvent(asset_id=assets[1].id, brief="test", action="reject"))
        retrain_res = check_and_trigger_retraining(store, tmp_path / "laya_export.jsonl", min_new_feedback=2)
        assert retrain_res["triggered"] is True
        assert retrain_res["exported_rows"] == 2
        assert (tmp_path / "laya_export.jsonl").exists()
        store.close()


if __name__ == "__main__":
    test_privacy_and_governance()
    test_openrouter_policy_and_fallback()
    test_factuality_critic()
    test_store_traces_and_audit()
    test_studio_new_endpoints()
    test_watch_scan_and_retrain_loop()
    print("Enhancement regression tests (OpenRouter, Governance, Observability, Arch G, Automation) PASSED.")
