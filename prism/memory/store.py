"""SQLite store for PRISM assets, audio, embeddings, specialist opinions, runs, and user feedback."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any, Optional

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
        run_dict = dict(row)
        run_dict["plan"] = json.loads(run_dict["plan_json"])
        run_dict["verification"] = json.loads(run_dict["verification_json"])
        run_dict["steps"] = [dict(s) for s in steps]
        return run_dict

    def list_runs(self, limit: int = 50) -> list[dict]:
        rows = self.conn.execute("SELECT * FROM runs ORDER BY created_at DESC LIMIT ?", (limit,)).fetchall()
        return [dict(r) for r in rows]

    def close(self) -> None:
        self.conn.close()
