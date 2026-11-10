"""
上下文工程模块
============
管理"喂给 LLM 的上下文"，实现预算 / 窗口 / 组装。

核心思想：把上下文窗口当成一笔需要主动管理的预算，
分层（system / 历史 / 检索结果）、按需、受控地组装，
而不是"东西越堆越多、快满了再临时救火"。

提供的能力：
1. estimate_tokens  token 估算
2. trim_history     窗口管理（只保留最近 N 条 / 超预算截断）
3. build_messages   统一组装最终 messages
"""
from typing import List, Dict


class ContextManager:
    """上下文管理器：预算 + 窗口 + 组装"""

    def __init__(self, max_tokens: int = 8000, history_budget: int = 4000):
        """
        Args:
            max_tokens: 上下文总预算（token 上限）
            history_budget: 历史消息的预算（给历史留多少 token）
        """
        self.max_tokens = max_tokens
        self.history_budget = history_budget

    def estimate_tokens(self, text: str) -> int:
        """
        粗略估算 token 数。

        真实项目：用 tiktoken 等分词器精确计算。
        本项目：按字符数粗略估算。

        Args:
            text: 文本

        Returns:
            int: 估算的 token 数
        """
        return len(text)

    def trim_history(self, messages: List[Dict], budget: int = None) -> List[Dict]:
        """
        窗口管理：从最新往回保留，直到预算用完（保证最近的留着）。

        Args:
            messages: 历史消息列表
            budget: 预算，默认用 history_budget

        Returns:
            List[Dict]: 裁剪后的消息列表
        """
        budget = budget if budget is not None else self.history_budget
        kept, used = [], 0
        # 从最新的一条往回加，保证最近的消息一定保留
        for msg in reversed(messages):
            t = self.estimate_tokens(msg.get("content", ""))
            if used + t > budget:
                break  # 预算用完，更早的消息丢弃
            kept.insert(0, msg)
            used += t
        return kept

    def build_messages(self, system: str, history: List[Dict], context: str = "") -> List[Dict]:
        """
        统一组装最终 messages。

        顺序（重要的缓存优化技巧）：
        system（固定）→ 参考资料（本轮检索，变化）→ 历史（裁剪后）
        固定的放前面，利于 prompt 缓存命中。

        Args:
            system: system 提示词
            history: 历史消息
            context: 检索到的参考资料文本

        Returns:
            List[Dict]: 组装好的 messages
        """
        # 先裁剪历史
        trimmed = self.trim_history(history)

        messages = [{"role": "system", "content": system}]
        if context:
            messages.append({"role": "user", "content": f"参考资料：\n{context}"})
        messages.extend(trimmed)
        return messages


# 全局共享的上下文管理器实例
context_manager = ContextManager()
