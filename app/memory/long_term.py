"""跨会话长期记忆：结构化提炼、去重更新、按用户隔离检索。"""
from __future__ import annotations
from typing import Any
from pydantic import BaseModel, Field
from app.core.config import config
from app.core.llm_client import chat_model
from app.prompt.templates import build_extract_memory_prompt
from app.observability.tracer import logger
from app.memory.memory_store import create_memory_store

class MemoryFact(BaseModel):
    fact: str = Field(description="关于用户的稳定事实或偏好，使用一句话描述")
    type: str = Field(default="fact", description="profile/preference/fact/decision/project")
    key: str = Field(default="", description="稳定且可复用的记忆键")
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)

class MemoryExtraction(BaseModel):
    facts: list[MemoryFact] = Field(default_factory=list)

class LongTermMemory:
    def __init__(self, store=None):
        self.store = store or create_memory_store()

    def add(self, fact: str, fact_type: str = "fact", user_id: str = "default",
            memory_key: str | None = None, confidence: float = 0.8,
            source_session_id: str | None = None,
            source_message_ids: list[str] | None = None) -> bool:
        value = (fact or "").strip()
        if not value:
            return False
        key = (memory_key or value[:160]).strip()
        if not key:
            return False
        self.store.add(value, user_id, fact_type, memory_key=key, confidence=confidence,
                       source_session_id=source_session_id, source_message_ids=source_message_ids)
        return True

    def extract_from_history(self, messages_text: str, user_id: str = "default",
                             source_session_id: str | None = None) -> list[dict[str, Any]]:
        if config.use_mock or not messages_text.strip():
            logger.info("[long-term-memory] Mock mode or empty history: extraction skipped")
            return []
        try:
            result = chat_model.with_structured_output(MemoryExtraction).invoke(
                build_extract_memory_prompt(messages_text)
            )
        except Exception:
            logger.exception("[long-term-memory] structured extraction failed")
            return []
        saved = []
        for item in result.facts:
            fact = item.fact.strip()
            key = item.key.strip() or fact[:160]
            if not fact or item.confidence < 0.55:
                continue
            self.add(fact, item.type or "fact", user_id, key, item.confidence, source_session_id)
            saved.append({"key": key, "fact": fact, "type": item.type, "confidence": item.confidence})
        if saved:
            logger.info("[long-term-memory] upserted %s memory item(s)", len(saved))
        return saved

    def build_memory_context(self, query: str, user_id: str = "default", top_k: int | None = None) -> str:
        if not config.ENABLE_LONG_TERM_MEMORY or not query:
            return ""
        memories = self.store.search(query, user_id, k=top_k or config.MEMORY_TOP_K)
        lines = [f"- {m.get('value') or m.get('fact')}" for m in memories
                 if m.get("value") or m.get("fact")]
        if not lines:
            return ""
        return ("仅供个性化参考的用户长期记忆（如与当前请求冲突，以用户本轮明确表达为准）：\n"
                + "\n".join(lines))

    def delete(self, memory_id: str, user_id: str) -> bool:
        return bool(self.store.delete(memory_id, user_id))

    def get_all(self, user_id: str) -> list[dict[str, Any]]:
        return self.store.get_all(user_id)

long_term_memory = LongTermMemory()
