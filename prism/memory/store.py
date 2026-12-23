"""SQLite store for PRISM assets, audio, embeddings, specialist opinions, runs, and user feedback."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Optional

import numpy as np

from prism.core.schemas import Asset, FeedbackEvent, ObjectiveMetrics, SpecialistOpinion
from prism.perception.audio import AudioMetrics


class PrismStore:
    def __init__(self, db_path: Path | str):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS assets (
                id TEXT PRIMARY KEY,
                rel_path TEXT NOT NULL UNIQUE,
                sha256 TEXT NOT NULL,
                camera TEXT,
                gold_category TEXT,
                split TEXT,
                exif_json TEXT NOT NULL DEFAULT '{}',
                metrics_json TEXT
            );

            CREATE TABLE IF NOT EXISTS audio_assets (
                id TEXT PRIMARY KEY,
                rel_path TEXT NOT NULL UNIQUE,
                sha256 TEXT NOT NULL,
                duration_s REAL NOT NULL,
                sample_rate INTEGER NOT NULL,
                channels INTEGER NOT NULL,
                rms_energy REAL NOT NULL,
                zero_crossing_rate REAL NOT NULL,
                mood_tag TEXT,
                created_at TEXT NOT NULL DEFAULT (datetime('now'))
            );

            CREATE TABLE IF NOT EXISTS embeddings (
                asset_id TEXT NOT NULL,
                model_name TEXT NOT NULL,
                dim INTEGER NOT NULL,
                vector BLOB NOT NULL,
                PRIMARY KEY (asset_id, model_name),
                FOREIGN KEY (asset_id) REFERENCES assets(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS specialist_opinions (
                asset_id TEXT NOT NULL,
                specialist_name TEXT NOT NULL,
                opinion_json TEXT NOT NULL,
                updated_at TEXT NOT NULL DEFAULT (datetime('now')),
                PRIMARY KEY (asset_id, specialist_name),
                FOREIGN KEY (asset_id) REFERENCES assets(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS feedback_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                asset_id TEXT NOT NULL,
                brief TEXT NOT NULL,
                action TEXT NOT NULL,
                field TEXT,
                old_value TEXT,
                new_value TEXT,
                note TEXT,
                created_at TEXT NOT NULL DEFAULT (datetime('now')),
                FOREIGN KEY (asset_id) REFERENCES assets(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS runs (
                run_id TEXT PRIMARY KEY,
                brief TEXT NOT NULL,
                status TEXT NOT NULL,
                plan_json TEXT NOT NULL DEFAULT '{}',
                verification_json TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL DEFAULT (datetime('now'))
            );

            CREATE TABLE IF NOT EXISTS run_steps (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id TEXT NOT NULL,
                step_index INTEGER NOT NULL,
                step_name TEXT NOT NULL,
                checks_passed INTEGER NOT NULL,
                output_json TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL DEFAULT (datetime('now')),
                FOREIGN KEY (run_id) REFERENCES runs(run_id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS trace_spans (
                span_id TEXT PRIMARY KEY,
                run_id TEXT NOT NULL,
                parent_span_id TEXT,
                name TEXT NOT NULL,
                kind TEXT NOT NULL DEFAULT 'internal',
                status TEXT NOT NULL DEFAULT 'ok',
                duration_ms REAL NOT NULL DEFAULT 0.0,
                attributes_json TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL DEFAULT (datetime('now')),
                FOREIGN KEY (run_id) REFERENCES runs(run_id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS egress_audit_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id TEXT,
                model TEXT NOT NULL,
                prompt_id TEXT NOT NULL,
                prompt_version TEXT NOT NULL,
                payload_hash TEXT NOT NULL DEFAULT '',
                prompt_tokens INTEGER NOT NULL DEFAULT 0,
                completion_tokens INTEGER NOT NULL DEFAULT 0,
                total_tokens INTEGER NOT NULL DEFAULT 0,
                estimated_cost_usd REAL NOT NULL DEFAULT 0.0,
                latency_ms REAL NOT NULL DEFAULT 0.0,
                fallback_used INTEGER NOT NULL DEFAULT 0,
                fallback_reason TEXT,
                status TEXT NOT NULL DEFAULT 'ok',
                created_at TEXT NOT NULL DEFAULT (datetime('now'))
            );

            CREATE TABLE IF NOT EXISTS governance_audit_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                event_type TEXT NOT NULL,
                target_id TEXT NOT NULL,
                version TEXT,
                actor TEXT NOT NULL DEFAULT 'system',
                details_json TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL DEFAULT (datetime('now'))
            );
            """
        )
        self.conn.commit()

    def upsert_asset(self, asset: Asset) -> None:
        self.conn.execute(
            """
            INSERT INTO assets (id, rel_path, sha256, camera, gold_category, split, exif_json, metrics_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                rel_path=excluded.rel_path,
                sha256=excluded.sha256,
                camera=excluded.camera,
                gold_category=excluded.gold_category,
                split=excluded.split,
                exif_json=excluded.exif_json,
                metrics_json=excluded.metrics_json
            """,
            (
                asset.id,
                asset.rel_path,
                asset.sha256,
                asset.camera,
                asset.gold_category,
                asset.split,
                json.dumps(asset.exif),
                asset.metrics.model_dump_json() if asset.metrics else None,
            ),
        )
        self.conn.commit()

    def list_assets(self, split: Optional[str] = None) -> list[Asset]:
        q = "SELECT * FROM assets"
        params: tuple = ()
        if split is not None:
            q += " WHERE split = ?"
            params = (split,)
        q += " ORDER BY id"
        rows = self.conn.execute(q, params).fetchall()
        out = []
        for r in rows:
            metrics = ObjectiveMetrics.model_validate_json(r["metrics_json"]) if r["metrics_json"] else None
            out.append(
                Asset(
                    id=r["id"],
                    rel_path=r["rel_path"],
                    sha256=r["sha256"],
                    camera=r["camera"],
                    gold_category=r["gold_category"],
                    split=r["split"],
                    exif=json.loads(r["exif_json"]),
                    metrics=metrics,
                )
            )
        return out

    def upsert_audio_asset(
        self,
        audio_id: str,
        rel_path: str,
        sha256: str,
        metrics: AudioMetrics,
        mood_tag: str | None = None,
    ) -> None:
        self.conn.execute(
            """
            INSERT INTO audio_assets (id, rel_path, sha256, duration_s, sample_rate, channels, rms_energy, zero_crossing_rate, mood_tag)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                rel_path=excluded.rel_path,
                sha256=excluded.sha256,
                duration_s=excluded.duration_s,
                sample_rate=excluded.sample_rate,
                channels=excluded.channels,
                rms_energy=excluded.rms_energy,
                zero_crossing_rate=excluded.zero_crossing_rate,
                mood_tag=excluded.mood_tag
            """,
            (
                audio_id,
                rel_path,
                sha256,
                metrics.duration_s,
                metrics.sample_rate,
                metrics.channels,
                metrics.rms_energy,
                metrics.zero_crossing_rate,
                mood_tag,
            ),
        )
        self.conn.commit()

    def list_audio_assets(self) -> list[dict]:
        rows = self.conn.execute("SELECT * FROM audio_assets ORDER BY id").fetchall()
        return [dict(r) for r in rows]

    def upsert_embedding(self, asset_id: str, model_name: str, vector: np.ndarray) -> None:
        vec = np.asarray(vector, dtype=np.float32)
        self.conn.execute(
            """
            INSERT INTO embeddings (asset_id, model_name, dim, vector)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(asset_id, model_name) DO UPDATE SET
                dim=excluded.dim,
                vector=excluded.vector
            """,
            (asset_id, model_name, int(vec.shape[0]), vec.tobytes()),
        )
        self.conn.commit()

    def load_embeddings(self, model_name: str) -> tuple[list[str], np.ndarray]:
        rows = self.conn.execute(
            "SELECT asset_id, dim, vector FROM embeddings WHERE model_name = ? ORDER BY asset_id",
            (model_name,),
        ).fetchall()
        if not rows:
            return [], np.zeros((0, 0), dtype=np.float32)
        ids = [r["asset_id"] for r in rows]
        vecs = [np.frombuffer(r["vector"], dtype=np.float32) for r in rows]
        return ids, np.stack(vecs)

    def upsert_opinion(self, asset_id: str, opinion: SpecialistOpinion) -> None:
        self.conn.execute(
            """
            INSERT INTO specialist_opinions (asset_id, specialist_name, opinion_json, updated_at)
            VALUES (?, ?, ?, datetime('now'))
            ON CONFLICT(asset_id, specialist_name) DO UPDATE SET
                opinion_json=excluded.opinion_json,
                updated_at=datetime('now')
            """,
            (asset_id, opinion.specialist_name, opinion.model_dump_json()),
        )
        self.conn.commit()

    def get_opinions(self, asset_id: str) -> list[SpecialistOpinion]:
        rows = self.conn.execute(
            "SELECT opinion_json FROM specialist_opinions WHERE asset_id = ? ORDER BY specialist_name",
            (asset_id,),
        ).fetchall()
        return [SpecialistOpinion.model_validate_json(r["opinion_json"]) for r in rows]

    def add_feedback(self, event: FeedbackEvent) -> int:
        cur = self.conn.execute(
            """
            INSERT INTO feedback_events (asset_id, brief, action, field, old_value, new_value, note)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (event.asset_id, event.brief, event.action, event.field, event.old_value, event.new_value, event.note),
        )
        self.conn.commit()
        return int(cur.lastrowid)

    def list_feedback(self, limit: int = 100) -> list[dict]:
        rows = self.conn.execute(
            "SELECT * FROM feedback_events ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
        return [dict(r) for r in rows]

    def record_run(self, run_id: str, brief: str, status: str, plan: dict) -> None:
        self.conn.execute(
            """
            INSERT INTO runs (run_id, brief, status, plan_json)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(run_id) DO UPDATE SET
                status=excluded.status,
                plan_json=excluded.plan_json
            """,
            (run_id, brief, status, json.dumps(plan)),
        )
        self.conn.commit()

    def update_run(self, run_id: str, status: str, verification: dict) -> None:
        self.conn.execute(
            """
            UPDATE runs SET status = ?, verification_json = ? WHERE run_id = ?
            """,
            (status, json.dumps(verification), run_id),
        )
        self.conn.commit()

    def record_step(
        self,
        run_id: str,
        step_index: int,
        step_name: str,
        checks_passed: bool,
        output: dict,
    ) -> None:
        self.conn.execute(
            """
            INSERT INTO run_steps (run_id, step_index, step_name, checks_passed, output_json)
            VALUES (?, ?, ?, ?, ?)
            """,
            (run_id, step_index, step_name, int(checks_passed), json.dumps(output)),
        )
        self.conn.commit()

    def get_run(self, run_id: str) -> Optional[dict]:
        row = self.conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        if not row:
            return None
        steps = self.conn.execute(
            "SELECT * FROM run_steps WHERE run_id = ? ORDER BY step_index", (run_id,)
        ).fetchall()
        spans = self.get_run_spans(run_id)
        run_dict = dict(row)
        run_dict["plan"] = json.loads(run_dict["plan_json"])
        run_dict["verification"] = json.loads(run_dict["verification_json"])
        run_dict["steps"] = [dict(s) for s in steps]
        run_dict["spans"] = spans
        return run_dict

    def list_runs(self, limit: int = 50) -> list[dict]:
        rows = self.conn.execute("SELECT * FROM runs ORDER BY created_at DESC LIMIT ?", (limit,)).fetchall()
        return [dict(r) for r in rows]

    def record_span(
        self,
        span_id: str,
        run_id: str,
        name: str,
        *,
        parent_span_id: Optional[str] = None,
        kind: str = "internal",
        status: str = "ok",
        duration_ms: float = 0.0,
        attributes: Optional[dict] = None,
    ) -> None:
        self.conn.execute(
            """
            INSERT OR REPLACE INTO trace_spans
                (span_id, run_id, parent_span_id, name, kind, status, duration_ms, attributes_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                span_id,
                run_id,
                parent_span_id,
                name,
                kind,
                status,
                round(float(duration_ms), 3),
                json.dumps(attributes or {}),
            ),
        )
        self.conn.commit()

    def get_run_spans(self, run_id: str) -> list[dict]:
        rows = self.conn.execute(
            "SELECT * FROM trace_spans WHERE run_id = ? ORDER BY created_at ASC, rowid ASC",
            (run_id,),
        ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["attributes"] = json.loads(d.pop("attributes_json", "{}") or "{}")
            out.append(d)
        return out

    def record_egress_audit(
        self,
        *,
        run_id: Optional[str],
        model: str,
        prompt_id: str,
        prompt_version: str,
        payload_hash: str,
        prompt_tokens: int,
        completion_tokens: int,
        total_tokens: int,
        estimated_cost_usd: float,
        latency_ms: float,
        fallback_used: bool,
        fallback_reason: Optional[str],
        status: str,
    ) -> None:
        self.conn.execute(
            """
            INSERT INTO egress_audit_log (
                run_id, model, prompt_id, prompt_version, payload_hash,
                prompt_tokens, completion_tokens, total_tokens, estimated_cost_usd,
                latency_ms, fallback_used, fallback_reason, status
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                model,
                prompt_id,
                prompt_version,
                payload_hash,
                prompt_tokens,
                completion_tokens,
                total_tokens,
                estimated_cost_usd,
                latency_ms,
                int(fallback_used),
                fallback_reason,
                status,
            ),
        )
        self.conn.commit()

    def list_egress_audit(self, limit: int = 100) -> list[dict]:
        rows = self.conn.execute(
            "SELECT * FROM egress_audit_log ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
        return [dict(r) for r in rows]

    def record_governance_event(
        self,
        event_type: str,
        target_id: str,
        *,
        version: Optional[str] = None,
        actor: str = "system",
        details: Optional[dict] = None,
    ) -> None:
        self.conn.execute(
            """
            INSERT INTO governance_audit_log (event_type, target_id, version, actor, details_json)
            VALUES (?, ?, ?, ?, ?)
            """,
            (event_type, target_id, version, actor, json.dumps(details or {})),
        )
        self.conn.commit()

    def list_governance_events(self, limit: int = 100) -> list[dict]:
        rows = self.conn.execute(
            "SELECT * FROM governance_audit_log ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["details"] = json.loads(d.pop("details_json", "{}") or "{}")
            out.append(d)
        return out

    def get_telemetry_summary(self) -> dict:
        """Aggregate calibration, abstention, recovery, and OpenRouter usage telemetry."""
        op_rows = self.conn.execute("SELECT opinion_json FROM specialist_opinions").fetchall()
        total_opinions = len(op_rows)
        abstain_count = 0
        for r in op_rows:
            try:
                if json.loads(r["opinion_json"]).get("abstain"):
                    abstain_count += 1
            except json.JSONDecodeError:
                pass

        run_rows = self.conn.execute("SELECT verification_json FROM runs").fetchall()
        total_runs = len(run_rows)
        max_sims: list[float] = []
        for r in run_rows:
            try:
                v = json.loads(r["verification_json"] or "{}")
                red = (v.get("verifications") or {}).get("redundancy_check") or {}
                if "max_similarity" in red:
                    max_sims.append(float(red["max_similarity"]))
            except (json.JSONDecodeError, TypeError, ValueError):
                pass

        recover_count = int(
            self.conn.execute(
                "SELECT COUNT(*) AS c FROM run_steps WHERE step_name = 'recover'"
            ).fetchone()["c"]
        )

        egress_row = self.conn.execute(
            """
            SELECT
                COUNT(*) AS total_calls,
                COALESCE(SUM(total_tokens), 0) AS total_tokens,
                COALESCE(SUM(estimated_cost_usd), 0.0) AS total_cost_usd,
                COALESCE(SUM(fallback_used), 0) AS fallback_calls
            FROM egress_audit_log
            """
        ).fetchone()
        total_calls = int(egress_row["total_calls"])
        fallback_calls = int(egress_row["fallback_calls"])

        return {
            "total_opinions": total_opinions,
            "abstention_count": abstain_count,
            "abstention_rate": round(abstain_count / max(total_opinions, 1), 4),
            "total_runs": total_runs,
            "recovery_invocations": recover_count,
            "recovery_rate": round(recover_count / max(total_runs, 1), 4),
            "max_similarity_mean": round(float(np.mean(max_sims)), 4) if max_sims else 0.0,
            "max_similarity_samples": max_sims[-20:],
            "openrouter_calls": total_calls,
            "openrouter_tokens": int(egress_row["total_tokens"]),
            "openrouter_cost_usd": round(float(egress_row["total_cost_usd"]), 6),
            "openrouter_fallback_rate": round(fallback_calls / max(total_calls, 1), 4),
        }

    def close(self) -> None:
        self.conn.close()
