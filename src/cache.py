"""SQLite WAL-mode decision cache + audit log for mularr-classifier-proxy."""
import hashlib
import json
import pathlib
import sqlite3
import threading
import time


class DecisionCache:
    def __init__(self, db_path: str | pathlib.Path, ttl_seconds: int = 30 * 86400, max_audit: int = 2000):
        self.db_path = pathlib.Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.ttl_seconds = ttl_seconds
        self.max_audit = max_audit
        self._lock = threading.Lock()
        self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self.conn.execute("PRAGMA journal_mode=WAL;")
        self.conn.execute("PRAGMA synchronous=NORMAL;")
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS decisions (
                cache_key TEXT PRIMARY KEY,
                accepted INTEGER NOT NULL,
                prob REAL NOT NULL,
                reason TEXT NOT NULL,
                synthesized TEXT NOT NULL,
                created_at REAL NOT NULL
            )
            """
        )
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS audit (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts REAL NOT NULL,
                wanted TEXT NOT NULL,
                raw_title TEXT NOT NULL,
                accepted INTEGER NOT NULL,
                prob REAL NOT NULL,
                reason TEXT NOT NULL,
                synthesized TEXT NOT NULL,
                cached INTEGER NOT NULL,
                shadow INTEGER NOT NULL
            )
            """
        )
        self.conn.commit()

    @staticmethod
    def make_key(wanted: dict, raw_title: str, model_version: str) -> str:
        payload = json.dumps(
            {
                "type": wanted.get("type"),
                "title": wanted.get("title"),
                "year": wanted.get("year"),
                "season": wanted.get("season"),
                "episode": wanted.get("episode"),
                "aka": sorted(wanted.get("aka") or []),
                "raw": raw_title,
                "mv": model_version,
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def get(self, key: str) -> dict | None:
        with self._lock:
            row = self.conn.execute(
                "SELECT accepted, prob, reason, synthesized, created_at FROM decisions WHERE cache_key = ?",
                (key,),
            ).fetchone()
        if not row:
            return None
        if (time.time() - row[4]) > self.ttl_seconds:
            return None
        return {"accepted": bool(row[0]), "prob": float(row[1]), "reason": row[2], "synthesized": row[3]}

    def put(self, key: str, accepted: bool, prob: float, reason: str, synthesized: str) -> None:
        with self._lock:
            self.conn.execute(
                """
                INSERT OR REPLACE INTO decisions (cache_key, accepted, prob, reason, synthesized, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (key, int(accepted), float(prob), reason, synthesized, time.time()),
            )
            self.conn.commit()

    def put_many(self, rows: list[tuple]) -> None:
        if not rows:
            return
        with self._lock:
            self.conn.executemany(
                """
                INSERT OR REPLACE INTO decisions (cache_key, accepted, prob, reason, synthesized, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
            self.conn.commit()

    def log_audit(
        self,
        wanted_label: str,
        raw_title: str,
        accepted: bool,
        prob: float,
        reason: str,
        synthesized: str,
        cached: bool,
        shadow: bool,
    ) -> None:
        with self._lock:
            self.conn.execute(
                """
                INSERT INTO audit (ts, wanted, raw_title, accepted, prob, reason, synthesized, cached, shadow)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (time.time(), wanted_label, raw_title, int(accepted), float(prob), reason, synthesized, int(cached), int(shadow)),
            )
            self.conn.execute(
                "DELETE FROM audit WHERE id NOT IN (SELECT id FROM audit ORDER BY id DESC LIMIT ?)",
                (self.max_audit,),
            )
            self.conn.commit()

    def log_audit_many(self, rows: list[tuple]) -> None:
        if not rows:
            return
        with self._lock:
            self.conn.executemany(
                """
                INSERT INTO audit (ts, wanted, raw_title, accepted, prob, reason, synthesized, cached, shadow)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
            self.conn.execute(
                "DELETE FROM audit WHERE id NOT IN (SELECT id FROM audit ORDER BY id DESC LIMIT ?)",
                (self.max_audit,),
            )
            self.conn.commit()

    def recent_audit(self, limit: int = 50) -> list[dict]:
        with self._lock:
            rows = self.conn.execute(
                "SELECT ts, wanted, raw_title, accepted, prob, reason, synthesized, cached, shadow "
                "FROM audit ORDER BY id DESC LIMIT ?",
                (max(1, min(limit, 500)),),
            ).fetchall()
        return [
            {
                "ts": round(r[0], 1),
                "wanted": r[1],
                "raw_title": r[2],
                "accepted": bool(r[3]),
                "prob": round(float(r[4]), 4),
                "reason": r[5],
                "synthesized": r[6],
                "cached": bool(r[7]),
                "shadow": bool(r[8]),
            }
            for r in rows
        ]

    def count(self) -> int:
        with self._lock:
            return int(self.conn.execute("SELECT COUNT(*) FROM decisions").fetchone()[0])

    def close(self) -> None:
        with self._lock:
            self.conn.close()
