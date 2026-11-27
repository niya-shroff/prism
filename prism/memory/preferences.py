"""Phase 5 Personal Preference Learning: taste vector adaptation with versioned rollback."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Optional

import numpy as np

from prism.memory.store import PrismStore


class PreferenceManager:
    """Learns a transparent user taste vector from explicit accept/reject feedback."""

    def __init__(self, store: PrismStore, model_name: str = "openclip-vit-b-32"):
        self.store = store
        self.model_name = model_name
        self._init_table()

    def _init_table(self) -> None:
        self.store.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS preference_versions (
                version INTEGER PRIMARY KEY AUTOINCREMENT,
                n_accept INTEGER NOT NULL,
                n_reject INTEGER NOT NULL,
                taste_vector BLOB NOT NULL,
                active INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL DEFAULT (datetime('now'))
            )
            """
        )
        self.store.conn.commit()

    def train_from_feedback(self) -> Optional[dict]:
        events = self.store.list_feedback(limit=1000)
        accept_ids = {e["asset_id"] for e in events if e["action"] == "accept"}
        reject_ids = {e["asset_id"] for e in events if e["action"] == "reject"}
        if not accept_ids and not reject_ids:
            return None

        ids, vecs = self.store.load_embeddings(self.model_name)
        emb_map = {aid: vecs[i] for i, aid in enumerate(ids)}

        pos = [emb_map[aid] for aid in accept_ids if aid in emb_map]
        neg = [emb_map[aid] for aid in reject_ids if aid in emb_map]
        if not pos and not neg:
            return None

        dim = vecs.shape[1]
        taste = np.zeros((dim,), dtype=np.float32)
        if pos:
            taste += np.mean(np.stack(pos), axis=0)
        if neg:
            taste -= 0.5 * np.mean(np.stack(neg), axis=0)
        norm = float(np.linalg.norm(taste))
        if norm > 1e-8:
            taste = taste / norm

        self.store.conn.execute("UPDATE preference_versions SET active = 0")
        cur = self.store.conn.execute(
            "INSERT INTO preference_versions (n_accept, n_reject, taste_vector, active) VALUES (?, ?, ?, 1)",
            (len(pos), len(neg), taste.astype(np.float32).tobytes()),
        )
        self.store.conn.commit()
        return {"version": int(cur.lastrowid), "n_accept": len(pos), "n_reject": len(neg)}

    def active_taste_vector(self) -> Optional[np.ndarray]:
        row = self.store.conn.execute(
            "SELECT taste_vector FROM preference_versions WHERE active = 1 ORDER BY version DESC LIMIT 1"
        ).fetchone()
        if not row:
            return None
        return np.frombuffer(row["taste_vector"], dtype=np.float32)

    def list_versions(self) -> list[dict]:
        rows = self.store.conn.execute(
            "SELECT version, n_accept, n_reject, active, created_at FROM preference_versions ORDER BY version DESC"
        ).fetchall()
        return [dict(r) for r in rows]

    def rollback(self, version: int) -> bool:
        row = self.store.conn.execute(
            "SELECT version FROM preference_versions WHERE version = ?", (version,)
        ).fetchone()
        if not row:
            return False
        self.store.conn.execute("UPDATE preference_versions SET active = 0")
        self.store.conn.execute("UPDATE preference_versions SET active = 1 WHERE version = ?", (version,))
        self.store.conn.commit()
        return True
