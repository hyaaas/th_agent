"""
短期记忆模块
==========
短期记忆 = 当前会话的消息列表，存内存，会话结束即清。

在 LangChain Agent 里，短期记忆就是 Agent 的 state["messages"]，
由框架自动维护。本模块提供一层便捷封装，方便显式理解和操作。
"""
from typing import List, Dict


class ShortTermMemory:
    """
    短期记忆：当前会话的消息列表。

    特点：存内存、会话级、结束即清（对应"短期"的语义）。
    """

    def __init__(self):
        # 消息列表，每条形如 {"role": "user", "content": "..."}
        self._messages: List[Dict] = []

    def add(self, role: str, content: str) -> None:
        """
        添加一条消息。

        Args:
            role: 角色，如 "user" / "assistant" / "system"
            content: 消息内容
        """
        self._messages.append({"role": role, "content": content})

    def get_all(self) -> List[Dict]:
        """获取全部消息"""
        return self._messages

    def get_recent(self, n: int) -> List[Dict]:
        """获取最近 n 条消息"""
        return self._messages[-n:]

    def clear(self) -> None:
        """清空记忆（会话结束时调用）"""
        self._messages = []


# 全局共享的短期记忆实例（真实项目应按 session 隔离）
short_term_memory = ShortTermMemory()
