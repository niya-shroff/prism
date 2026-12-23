"""Phase 5 Personal Preference Learning: taste vector adaptation with versioned rollback."""

from __future__ import annotations

import sqlite3
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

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
                pairwise_acc REAL,
                active INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL DEFAULT (datetime('now'))
            )
            """
        )
        try:
            self.store.conn.execute("ALTER TABLE preference_versions ADD COLUMN pairwise_acc REAL")
        except sqlite3.OperationalError:
            pass
        self.store.conn.commit()

    def train_from_feedback(self, optimize_margin: bool = True) -> Optional[dict]:
        """Train or update user preference taste vector from recorded feedback events."""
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
        if optimize_margin and pos and neg:
            # Mathematical Formulation (Pairwise Margin Ranking Preference Loss):
            # L(w) = 1/(|Pos|*|Neg|) * sum_{i in Pos, j in Neg} max(0, margin - (x_i . w - x_j . w))
            #        + lambda * ||w||_2^2
            # Optimizes a unit taste vector w in R^512 such that accepted photos score higher
            # than rejected photos by at least the margin threshold (margin = 0.5).
            pos_t = torch.from_numpy(np.stack(pos)).float()
            neg_t = torch.from_numpy(np.stack(neg)).float()
            w = nn.Parameter(torch.zeros(dim, dtype=torch.float32))
            opt = optim.Adam([w], lr=0.05, weight_decay=1e-2)

            for _ in range(200):
                opt.zero_grad()
                pos_scores = pos_t @ w
                neg_scores = neg_t @ w
                # Margin ranking: pos should be ranked above neg by at least margin 0.5
                diff = pos_scores.unsqueeze(1) - neg_scores.unsqueeze(0)
                loss = torch.relu(0.5 - diff).mean() + 0.01 * (w ** 2).sum()
                loss.backward()
                opt.step()

            w_np = w.detach().numpy()
            norm = float(np.linalg.norm(w_np))
            taste = w_np / max(norm, 1e-8)
        else:
            # Centroid difference fallback
            taste = np.zeros((dim,), dtype=np.float32)
            if pos:
                taste += np.mean(np.stack(pos), axis=0)
            if neg:
                taste -= 0.5 * np.mean(np.stack(neg), axis=0)
            norm = float(np.linalg.norm(taste))
            if norm > 1e-8:
                taste = taste / norm

        # Compute pairwise ranking accuracy if both pos and neg exist
        pairwise_acc = None
        if pos and neg:
            pos_sc = np.stack(pos) @ taste
            neg_sc = np.stack(neg) @ taste
            diff = pos_sc[:, np.newaxis] > neg_sc[np.newaxis, :]
            pairwise_acc = round(float(diff.mean()), 4)

        self.store.conn.execute("UPDATE preference_versions SET active = 0")
        cur = self.store.conn.execute(
            "INSERT INTO preference_versions (n_accept, n_reject, taste_vector, pairwise_acc, active) VALUES (?, ?, ?, ?, 1)",
            (len(pos), len(neg), taste.astype(np.float32).tobytes(), pairwise_acc),
        )
        self.store.conn.commit()
        new_version = int(cur.lastrowid)
        self.store.record_governance_event(
            "preference_promoted",
            "taste_vector",
            version=str(new_version),
            details={"n_accept": len(pos), "n_reject": len(neg), "pairwise_acc": pairwise_acc},
        )
        return {
            "version": new_version,
            "n_accept": len(pos),
            "n_reject": len(neg),
            "pairwise_acc": pairwise_acc,
        }

    def active_taste_vector(self) -> Optional[np.ndarray]:
        row = self.store.conn.execute(
            "SELECT taste_vector FROM preference_versions WHERE active = 1 ORDER BY version DESC LIMIT 1"
        ).fetchone()
        if not row:
            return None
        return np.frombuffer(row["taste_vector"], dtype=np.float32)

    def list_versions(self) -> list[dict]:
        rows = self.store.conn.execute(
            "SELECT version, n_accept, n_reject, pairwise_acc, active, created_at FROM preference_versions ORDER BY version DESC"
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
        self.store.record_governance_event(
            "preference_rollback",
            "taste_vector",
            version=str(version),
            details={"restored_version": version},
        )
        return True
