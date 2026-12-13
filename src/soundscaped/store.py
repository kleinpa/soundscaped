from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
import sqlite3
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS episodes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    rev INTEGER NOT NULL,
    model TEXT NOT NULL,
    label TEXT NOT NULL,
    sci_name TEXT,
    start_ts REAL NOT NULL,
    end_ts REAL NOT NULL,
    peak_score REAL NOT NULL,
    hits INTEGER NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('open', 'closed')),
    new_label INTEGER NOT NULL,
    clip TEXT,
    clip_bytes INTEGER
);
CREATE INDEX IF NOT EXISTS episodes_rev ON episodes (rev);
CREATE INDEX IF NOT EXISTS episodes_label ON episodes (model, label);
CREATE INDEX IF NOT EXISTS episodes_end ON episodes (end_ts DESC, id DESC);
"""

_NEXT_REV_SQL = "(SELECT COALESCE(MAX(rev), 0) + 1 FROM episodes)"


class Store:
    """SQLite persistence layer: one writer connection + thread-local read-only connections."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._writer = sqlite3.connect(self.db_path, check_same_thread=False)
        self._writer.row_factory = sqlite3.Row
        self._writer.execute("PRAGMA journal_mode=WAL")
        self._writer.execute("PRAGMA synchronous=NORMAL")
        self._writer.execute("PRAGMA busy_timeout=5000")
        self._writer.executescript(SCHEMA)
        self._writer.commit()

    @contextmanager
    def _reader(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path)
        try:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA query_only=ON")
            conn.execute("PRAGMA busy_timeout=5000")
            yield conn
        finally:
            conn.close()

    def close(self) -> None:
        self._writer.close()

    def recover_open_episodes(self) -> int:
        """Close any rows left open from a previous crash, bumping rev for each."""
        with self._writer:
            ids = [r[0] for r in self._writer.execute("SELECT id FROM episodes WHERE status = 'open' ORDER BY id")]
            for ep_id in ids:
                self._writer.execute(
                    f"UPDATE episodes SET status = 'closed', rev = {_NEXT_REV_SQL} WHERE id = ?",
                    (ep_id,),
                )
        return len(ids)

    def has_label(self, model: str, label: str) -> bool:
        row = self._writer.execute(
            "SELECT 1 FROM episodes WHERE model = ? AND label = ? LIMIT 1",
            (model, label),
        ).fetchone()
        return row is not None

    def insert_episode(
        self,
        *,
        model: str,
        label: str,
        sci_name: str | None,
        start_ts: float,
        end_ts: float,
        peak_score: float,
        hits: int,
        status: str,
        new_label: bool,
    ) -> int:
        with self._writer:
            cur = self._writer.execute(
                f"""
                INSERT INTO episodes (rev, model, label, sci_name, start_ts, end_ts, peak_score, hits, status, new_label)
                VALUES ({_NEXT_REV_SQL}, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (model, label, sci_name, start_ts, end_ts, peak_score, hits, status, int(new_label)),
            )
            assert cur.lastrowid is not None
            return int(cur.lastrowid)

    def update_episode(
        self,
        episode_id: int,
        *,
        end_ts: float,
        peak_score: float,
        hits: int,
        status: str,
        clip: str | None = None,
        clip_bytes: int | None = None,
    ) -> None:
        with self._writer:
            self._writer.execute(
                f"""
                UPDATE episodes
                SET rev = {_NEXT_REV_SQL},
                    end_ts = ?,
                    peak_score = ?,
                    hits = ?,
                    status = ?,
                    clip = COALESCE(?, clip),
                    clip_bytes = COALESCE(?, clip_bytes)
                WHERE id = ?
                """,
                (end_ts, peak_score, hits, status, clip, clip_bytes, episode_id),
            )

    def clear_clip(self, episode_id: int) -> None:
        with self._writer:
            self._writer.execute(
                f"UPDATE episodes SET rev = {_NEXT_REV_SQL}, clip = NULL, clip_bytes = NULL WHERE id = ?",
                (episode_id,),
            )

    def total_clip_bytes(self) -> int:
        with self._reader() as conn:
            row = conn.execute("SELECT COALESCE(SUM(clip_bytes), 0) FROM episodes WHERE clip IS NOT NULL").fetchone()
        return int(row[0])

    def oldest_clips(self) -> list[tuple[int, str, int]]:
        rows = self._writer.execute(
            "SELECT id, clip, COALESCE(clip_bytes, 0) FROM episodes WHERE clip IS NOT NULL ORDER BY id ASC"
        ).fetchall()
        return [(int(r[0]), str(r[1]), int(r[2])) for r in rows]

    def list_episodes(
        self,
        *,
        after_rev: int = 0,
        limit: int = 100,
        status: str | None = None,
        order: str = "asc",
        since: float | None = None,
    ) -> tuple[list[dict[str, Any]], int, int]:
        clauses = ["rev > ?"]
        params: list[Any] = [after_rev]
        if status is not None:
            clauses.append("status = ?")
            params.append(status)
        if since is not None:
            clauses.append("end_ts >= ?")
            params.append(since)
        order_sql = "end_ts DESC, id DESC" if order == "desc" else "rev ASC"
        params.append(limit)
        with self._reader() as conn:
            conn.execute("BEGIN")
            max_rev = int(conn.execute("SELECT COALESCE(MAX(rev), 0) FROM episodes").fetchone()[0])
            rows = conn.execute(
                f"SELECT * FROM episodes WHERE {' AND '.join(clauses)} ORDER BY {order_sql} LIMIT ?",
                params,
            ).fetchall()
            conn.execute("COMMIT")
        items = [
            {
                "id": r["id"],
                "rev": r["rev"],
                "model": r["model"],
                "label": r["label"],
                "sci_name": r["sci_name"],
                "start_ts": r["start_ts"],
                "end_ts": r["end_ts"],
                "peak_score": r["peak_score"],
                "hits": r["hits"],
                "status": r["status"],
                "new_label": bool(r["new_label"]),
                "has_clip": r["clip"] is not None,
            }
            for r in rows
        ]
        next_rev = max((int(e["rev"]) for e in items), default=after_rev)
        return items, next_rev, max_rev

    def list_labels(
        self,
        *,
        limit: int | None = None,
        since: float | None = None,
        model: str | None = None,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if since is not None:
            clauses.append("end_ts >= ?")
            params.append(since)
        if model is not None:
            clauses.append("model = ?")
            params.append(model)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        limit_sql = "LIMIT ?" if limit is not None else ""
        if limit is not None:
            params.append(limit)
        with self._reader() as conn:
            rows = conn.execute(
                f"""
                SELECT model,
                       label,
                       MAX(sci_name) AS sci_name,
                       COUNT(*) AS episodes,
                       MIN(start_ts) AS first_seen,
                       MAX(end_ts) AS last_seen,
                       MAX(peak_score) AS peak_score,
                       MAX(id) AS last_episode_id
                FROM episodes
                {where_sql}
                GROUP BY model, label
                ORDER BY last_seen DESC
                {limit_sql}
                """,
                params,
            ).fetchall()
        return [
            {
                "model": r["model"],
                "label": r["label"],
                "sci_name": r["sci_name"],
                "episodes": r["episodes"],
                "first_seen": r["first_seen"],
                "last_seen": r["last_seen"],
                "peak_score": r["peak_score"],
                "last_episode_id": r["last_episode_id"],
            }
            for r in rows
        ]

    def get_clip_filename(self, episode_id: int) -> str | None:
        with self._reader() as conn:
            row = conn.execute("SELECT clip FROM episodes WHERE id = ?", (episode_id,)).fetchone()
        return str(row["clip"]) if row and row["clip"] is not None else None
