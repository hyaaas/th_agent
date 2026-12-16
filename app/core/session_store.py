"""基于 SQLite 的持久化会话元数据存储。"""
from __future__ import annotations

import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class SessionStore:
    """会话元数据存储；每次操作独立连接，兼容 FastAPI 线程池。"""

    def __init__(self, db_path: str | Path | None = None):
        from app.core.config import config
        self.db_path = Path(db_path or config.SESSION_DB_PATH)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self):
        conn = sqlite3.connect(str(self.db_path), timeout=30)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA busy_timeout=30000")
        return conn

    def _initialize(self) -> None:
        with self._connect() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    ended_at TEXT,
                    title TEXT,
                    status TEXT NOT NULL DEFAULT 'active'
                )
            """)
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_sessions_user_created "
                "ON sessions(user_id, created_at DESC)"
            )

    def create(self, user_id: str) -> dict[str, Any]:
        now = _now()
        session = {
            "session_id": str(uuid.uuid4()),
            "user_id": user_id,
            "created_at": now,
            "updated_at": now,
            "status": "active",
        }
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO sessions(session_id,user_id,created_at,updated_at,status) "
                "VALUES(?,?,?,?,?)",
                (session["session_id"], user_id, now, now, "active"),
            )
        return session

    def list(self, user_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT session_id,user_id,created_at,updated_at,ended_at,title,status "
                "FROM sessions WHERE user_id=? ORDER BY created_at DESC",
                (user_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def exists(self, user_id: str, session_id: str) -> bool:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT 1 FROM sessions WHERE user_id=? AND session_id=?",
                (user_id, session_id),
            ).fetchone()
        return row is not None

    def is_active(self, user_id: str, session_id: str) -> bool:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT 1 FROM sessions WHERE user_id=? AND session_id=? AND status='active'",
                (user_id, session_id),
            ).fetchone()
        return row is not None

    def mark_ended(self, user_id: str, session_id: str) -> bool:
        now = _now()
        with self._connect() as conn:
            cursor = conn.execute(
                "UPDATE sessions SET status='ended', ended_at=COALESCE(ended_at,?), updated_at=? "
                "WHERE user_id=? AND session_id=? AND status!='ended'",
                (now, now, user_id, session_id),
            )
        return cursor.rowcount > 0

    def update_title(self, user_id: str, session_id: str, title: str) -> bool:
        with self._connect() as conn:
            cursor = conn.execute(
                "UPDATE sessions SET title=?,updated_at=? WHERE user_id=? AND session_id=?",
                (title[:120], _now(), user_id, session_id),
            )
        return cursor.rowcount > 0

    def delete(self, user_id: str, session_id: str) -> bool:
        with self._connect() as conn:
            cursor = conn.execute(
                "DELETE FROM sessions WHERE user_id=? AND session_id=?",
                (user_id, session_id),
            )
        return cursor.rowcount > 0


session_store = SessionStore()
