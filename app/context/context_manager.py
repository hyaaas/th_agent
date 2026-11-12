"""
上下文工程模块（已弃用，保留作概念参考）
========================================
⚠️ 本模块的"滑窗裁剪"已被官方 SummarizationMiddleware（摘要压缩）替代，
   默认不再被 Agent 接入（见 app/agent/react_agent.py）。

【为何弃用滑窗裁剪】
滑窗裁剪是"从最新往回保留、超预算直接丢弃最旧消息"，会不可逆地丢掉
早期关键信息（如用户最初的目标、已完成的决策）。摘要压缩则把旧消息
用 LLM 提炼成摘要替换，既省 token 又保留语义。

【历史说明】原用于管理"喂给 LLM 的上下文"，实现预算 / 窗口管理，
核心思想是：把上下文窗口当成一笔需要主动管理的预算。
如仍需要 token 估算能力，可复用本模块的 estimate_tokens / should_trim / trim_messages。
"""
from typing import List, Sequence

from langchain_core.messages import BaseMessage
from langchain_core.messages.utils import count_tokens_approximately


class ContextManager:
    """上下文管理器：预算 + 窗口管理"""

    def __init__(self, max_tokens: int = 4000):
        """
        Args:
            max_tokens: 历史消息的 token 预算（超过才触发裁剪）。
                        真实项目取模型 context window 的约 70~80%。
        """
        self.max_tokens = max_tokens

    def estimate_tokens(self, messages: Sequence[BaseMessage]) -> int:
        """
        估算消息列表的 token 数。

        真实项目：用 tiktoken 等分词器精确计算，或用模型的
        get_num_tokens_from_messages 精确统计。
        本项目：用 LangChain 的 count_tokens_approximately 近似估算。

        Args:
            messages: 消息列表

        Returns:
            int: 估算的 token 数
        """
        return count_tokens_approximately(list(messages))

    def should_trim(self, messages: Sequence[BaseMessage]) -> bool:
        """
        判断是否需要裁剪（是否超出 token 预算）。

        Args:
            messages: 消息列表

        Returns:
            bool: True 表示超预算、需要裁剪
        """
        return self.estimate_tokens(messages) > self.max_tokens

    def trim_messages(
        self,
        messages: Sequence[BaseMessage],
        budget: int = None,
    ) -> List[BaseMessage]:
        """
        滑动窗口裁剪：从最新一条往回保留，直到预算用完（保证最近的保留）。

        真实项目：可用 LangChain 的 trim_messages 工具，或摘要压缩
        （把最旧的消息用 LLM 摘要成一段替换）。本项目用滑窗策略。

        Args:
            messages: 消息列表
            budget: token 预算，默认用 max_tokens

        Returns:
            List[BaseMessage]: 裁剪后的消息列表
        """
        budget = budget if budget is not None else self.max_tokens
        kept, used = [], 0
        # 从最新的一条往回加，保证最近的消息一定保留
        for msg in reversed(messages):
            t = count_tokens_approximately([msg])
            if used + t > budget:
                break  # 预算用完，更早的消息丢弃
            kept.insert(0, msg)
            used += t
        return kept


# 全局共享的上下文管理器实例
context_manager = ContextManager()
