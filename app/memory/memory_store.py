"""长期记忆存储适配层。

SQLite 是结构化记忆事实的默认持久化存储；Chroma 为可选语义检索后端，
且只允许与真实 Embedding 配合。MemoryStore 接口提供新增、更新、删除、
按用户隔离检索和枚举能力。
"""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _terms(text: str) -> set[str]:
    normalized = text.lower()
    segments = re.findall(r"[\u4e00-\u9fff]+", normalized)
    cjk_bigrams = {
        segment[index:index + 2]
        for segment in segments
        for index in range(max(0, len(segment) - 1))
    }
    words = re.findall(r"[a-z0-9_]{2,}", normalized)
    return cjk_bigrams | set(words)


class SQLiteMemoryStore:
    def __init__(self, db_path: str | Path | None = None):
        from app.core.config import config
        self.db_path = Path(db_path or config.MEMORY_DB_PATH)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS memories (
                    id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    memory_type TEXT NOT NULL,
                    memory_key TEXT NOT NULL,
                    value TEXT NOT NULL,
                    confidence REAL NOT NULL DEFAULT 0.8,
                    source_session_id TEXT,
                    source_message_ids TEXT NOT NULL DEFAULT '[]',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    expires_at TEXT,
                    status TEXT NOT NULL DEFAULT 'active',
                    UNIQUE(user_id, memory_key)
                )
            """)
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_memories_user_status "
                "ON memories(user_id,status,updated_at DESC)"
            )

    def _connect(self):
        conn = sqlite3.connect(str(self.db_path), timeout=30)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA busy_timeout=30000")
        return conn

    @staticmethod
    def _row(row: sqlite3.Row) -> dict[str, Any]:
        item = dict(row)
        item["source_message_ids"] = json.loads(item.pop("source_message_ids", "[]"))
        item["fact"] = item["value"]
        item["type"] = item["memory_type"]
        return item

    def add(
        self, fact: str, user_id: str, fact_type: str = "fact",
        memory_key: str | None = None, confidence: float = 0.8,
        source_session_id: str | None = None,
        source_message_ids: list[str] | None = None,
        expires_at: str | None = None,
    ) -> str:
        value = fact.strip()
        key = (memory_key or value[:160]).strip().lower()
        if not value or not key:
            raise ValueError("记忆内容和 key 不能为空")
        memory_id = hashlib.sha256(f"{user_id}:{key}".encode()).hexdigest()
        now = _now()
        with self._connect() as conn:
            conn.execute("""
                INSERT INTO memories(
                    id,user_id,memory_type,memory_key,value,confidence,
                    source_session_id,source_message_ids,created_at,updated_at,expires_at,status
                ) VALUES(?,?,?,?,?,?,?,?,?,?,?,'active')
                ON CONFLICT(user_id,memory_key) DO UPDATE SET
                    value=excluded.value,
                    memory_type=excluded.memory_type,
                    confidence=excluded.confidence,
                    source_session_id=COALESCE(excluded.source_session_id,memories.source_session_id),
                    source_message_ids=excluded.source_message_ids,
                    updated_at=excluded.updated_at,
                    expires_at=excluded.expires_at,
                    status='active'
            """, (
                memory_id,user_id,fact_type,key,value,max(0.0,min(1.0,confidence)),
                source_session_id,json.dumps(source_message_ids or [],ensure_ascii=False),
                now,now,expires_at,
            ))
        return memory_id

    def update(self, memory_id: str, user_id: str, **changes: Any) -> bool:
        allowed = {"memory_type", "memory_key", "value", "confidence", "expires_at", "status"}
        updates = {k: v for k, v in changes.items() if k in allowed}
        if not updates:
            return False
        updates["updated_at"] = _now()
        assignments = ",".join(f"{key}=?" for key in updates)
        with self._connect() as conn:
            cursor = conn.execute(
                f"UPDATE memories SET {assignments} WHERE id=? AND user_id=?",
                (*updates.values(), memory_id, user_id),
            )
        return cursor.rowcount > 0

    def delete(self, memory_id: str, user_id: str) -> bool:
        with self._connect() as conn:
            cursor = conn.execute(
                "DELETE FROM memories WHERE id=? AND user_id=?",
                (memory_id, user_id),
            )
        return cursor.rowcount > 0

    def search(self, query: str, user_id: str, k: int = 5) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM memories WHERE user_id=? AND status='active' "
                "AND (expires_at IS NULL OR expires_at>?) ORDER BY updated_at DESC",
                (user_id, _now()),
            ).fetchall()
        query_terms = _terms(query)
        scored = []
        for row in rows:
            item = self._row(row)
            content_terms = _terms(item["memory_key"] + " " + item["value"])
            overlap = len(query_terms & content_terms)
            score = overlap / max(1, len(query_terms))
            # 零关键词命中时，不把用户全部个人记忆无差别注入模型。
            if score > 0:
                scored.append((score, item))
        scored.sort(key=lambda pair: (pair[0], pair[1]["updated_at"]), reverse=True)
        return [item for _, item in scored[:max(1, k)]]

    def search_with_score(self, query: str, user_id: str, k: int = 5):
        results = self.search(query, user_id, k)
        query_terms = _terms(query)
        return [
            (item, 1.0 - len(query_terms & _terms(item["memory_key"] + " " + item["value"])) / max(1, len(query_terms)))
            for item in results
        ]

    def get_all(self, user_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM memories WHERE user_id=? AND status='active' ORDER BY updated_at DESC",
                (user_id,),
            ).fetchall()
        return [self._row(row) for row in rows]


class MemoryStore:
    """进程内 Mock，仅用于测试或明确选择的演示模式。"""
    def __init__(self):
        self._items: dict[str, dict[str, Any]] = {}

    def add(self, fact: str, user_id: str, fact_type: str = "fact", memory_key: str | None = None, **kwargs):
        key = (memory_key or fact).lower()
        memory_id = hashlib.sha256(f"{user_id}:{key}".encode()).hexdigest()
        self._items[memory_id] = {
            "id": memory_id, "user_id": user_id, "fact": fact, "value": fact,
            "type": fact_type, "memory_type": fact_type, "memory_key": key,
            "confidence": kwargs.get("confidence", 0.8), "status": "active",
            "updated_at": _now(), "source_message_ids": kwargs.get("source_message_ids", []),
        }
        return memory_id

    def search(self, query: str, user_id: str, k: int = 5):
        q = _terms(query)
        items = [
            v for v in self._items.values()
            if v["user_id"] == user_id and v["status"] == "active"
            and q & _terms(v["memory_key"] + " " + v["value"])
        ]
        return items[:k]

    def search_with_score(self, query: str, user_id: str, k: int = 5):
        return [(x, 0.0) for x in self.search(query, user_id, k)]

    def get_all(self, user_id: str):
        return [v for v in self._items.values() if v["user_id"] == user_id and v["status"] == "active"]

    def delete(self, memory_id: str, user_id: str):
        item = self._items.get(memory_id)
        if item and item["user_id"] == user_id:
            del self._items[memory_id]
            return True
        return False

    def update(self, memory_id: str, user_id: str, **changes):
        item = self._items.get(memory_id)
        if not item or item["user_id"] != user_id:
            return False
        item.update(changes)
        return True


def create_memory_store():
    from app.core.config import config
    backend = config.MEMORY_STORE_BACKEND
    if backend == "memory":
        return MemoryStore()
    if backend == "chroma":
        from app.core.embedding import embed_model
        from langchain_chroma import Chroma
        store = Chroma(
            collection_name=config.CHROMA_MEMORY_COLLECTION_NAME,
            embedding_function=embed_model,
            persist_directory=str(config.CHROMA_PERSIST_DIR),
        )
        return ChromaMemoryStoreAdapter(store)
    return SQLiteMemoryStore()


class ChromaMemoryStoreAdapter:
    """Chroma 语义索引适配器。默认结构化事实仍建议使用 SQLite。"""
    def __init__(self, store):
        self._store = store

    def add(self, fact: str, user_id: str, fact_type: str = "fact", memory_key: str | None = None, **kwargs):
        memory_key = memory_key or fact
        memory_id = kwargs.get("memory_id") or hashlib.sha256(
            f"{user_id}:{memory_key}".encode("utf-8")
        ).hexdigest()
        self._store.add_texts(
            texts=[fact],
            ids=[memory_id],
            metadatas=[{
                "user_id": user_id, "type": fact_type,
                "memory_key": memory_key or fact,
                "confidence": float(kwargs.get("confidence", 0.8)),
            }],
        )
        return memory_id

    def search(self, query: str, user_id: str, k: int = 5):
        docs = self._store.similarity_search(query, k=k, filter={"user_id": user_id})
        return [
            {"fact": d.page_content, "value": d.page_content, "type": d.metadata.get("type", "fact"),
             "memory_key": d.metadata.get("memory_key", ""), "user_id": user_id}
            for d in docs
        ]

    def search_with_score(self, query: str, user_id: str, k: int = 5):
        results = self._store.similarity_search_with_score(query, k=k, filter={"user_id": user_id})
        return [
            ({"fact": d.page_content, "value": d.page_content, "type": d.metadata.get("type", "fact"),
              "memory_key": d.metadata.get("memory_key", ""), "user_id": user_id}, float(score))
            for d, score in results
        ]

    def get_all(self, user_id: str):
        raw = self._store.get(where={"user_id": user_id})
        return [
            {"id": id_, "fact": doc, "value": doc, "type": meta.get("type", "fact"),
             "memory_key": meta.get("memory_key", ""), "user_id": user_id}
            for id_, doc, meta in zip(raw.get("ids", []), raw.get("documents", []), raw.get("metadatas", []))
        ]

    def delete(self, memory_id: str, user_id: str):
        current = next((item for item in self.get_all(user_id) if item.get("id") == memory_id), None)
        if current is None:
            return False
        self._store.delete(ids=[memory_id])
        return True

    def update(self, memory_id: str, user_id: str, **changes):
        current = next((x for x in self.get_all(user_id) if x.get("id") == memory_id), None)
        if not current:
            return False
        self._store.delete(ids=[memory_id])
        self.add(
            changes.get("value", current["value"]), user_id,
            changes.get("memory_type", current["type"]),
            changes.get("memory_key", current.get("memory_key")),
            memory_id=memory_id,
            confidence=changes.get("confidence", current.get("confidence", 0.8)),
        )
        return True
