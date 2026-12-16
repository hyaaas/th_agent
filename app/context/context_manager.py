"""统一上下文管理入口。

负责读取适用的长期记忆、接收运行时工作状态、整合检索查询提示，
并通过 Token 预算管理器决定哪些内容进入当前模型调用。
原始对话消息及滚动摘要仍由 LangGraph Checkpointer / SummarizationMiddleware 负责。
"""
from __future__ import annotations

from typing import Any, Mapping

from app.context.context_assembler import ContextAssembler
from app.context.token_budget import TokenBudgetManager
from app.core.config import config
from app.memory.long_term import long_term_memory
from app.observability.tracer import logger


class ContextManager:
    def __init__(self, memory_service=long_term_memory) -> None:
        self.memory_service = memory_service
        self.budget_manager = TokenBudgetManager(
            context_window_tokens=config.CONTEXT_WINDOW_TOKENS,
            max_output_tokens=config.MAX_OUTPUT_TOKENS,
            reserve_tokens=config.CONTEXT_RESERVE_TOKENS,
            tokenizer_model=config.TOKENIZER_MODEL,
        )
        self.assembler = ContextAssembler(self.budget_manager)

    def build_system_prompt(
        self,
        base_prompt: str,
        messages: list[Any],
        user_id: str,
        query: str,
        runtime_context: Mapping[str, Any] | None = None,
    ) -> str:
        runtime_context = runtime_context or {}
        sections: list[dict[str, Any]] = []

        working_memory = runtime_context.get("working_memory")
        if working_memory:
            sections.append({
                "name": "working_memory",
                "content": str(working_memory),
                "priority": 100,
            })

        retrieval_query = runtime_context.get("retrieval_query")
        if retrieval_query and retrieval_query.strip() and retrieval_query.strip() != query.strip():
            sections.append({
                "name": "retrieval_query",
                "content": retrieval_query.strip(),
                "priority": 80,
            })

        if config.ENABLE_LONG_TERM_MEMORY and query:
            try:
                memory_query = str(runtime_context.get("retrieval_query") or query)
                memories = self.memory_service.store.search(
                    memory_query, user_id, k=config.MEMORY_TOP_K
                )
                if memories:
                    lines = [item.get("fact", "") for item in memories if item.get("fact")]
                    if lines:
                        sections.append({
                            "name": "long_term_memory",
                            "content": "\n".join(f"- {line}" for line in lines),
                            "priority": 60,
                        })
            except Exception:
                logger.exception("[context] 长期记忆检索失败，本轮跳过记忆注入")

        prompt, metadata = self.assembler.assemble(base_prompt, messages, sections)
        logger.debug(
            "[context] sections=%s dropped=%s fixed_tokens=%s additional_tokens=%s",
            metadata["included_sections"],
            metadata["dropped_sections"],
            metadata["fixed_tokens"],
            metadata["additional_tokens"],
        )
        return prompt

    def truncate_tool_output(self, content: Any, max_tokens: int | None = None) -> Any:
        if not isinstance(content, str):
            return content
        limit = max_tokens or config.MAX_TOOL_RESULT_TOKENS
        if self.budget_manager.count_text(content) <= limit:
            return content
        return self.budget_manager.truncate(content, limit)


context_manager = ContextManager()
