"""
长期记忆模块
==========
长期记忆 = 跨会话的用户画像/偏好，存持久化库。

【本项目】用内存字典模拟持久化存储。
【真实项目】存向量库 / Postgres，通过"提炼 + 检索注入"机制管理。

关键机制（之前聊过的长短期记忆体系）：
1. 提炼（写入）：从对话中提炼稳定事实，写入长期记忆
2. 检索注入（读取）：新会话时检索相关记忆，注入 prompt
"""
from typing import List, Dict


class LongTermMemory:
    """
    长期记忆：跨会话的用户画像/偏好。

    特点：持久、跨会话、按需检索注入（对应"长期"的语义）。
    """

    def __init__(self):
        # 内存存储（真实项目：向量库 / Postgres）
        # 每条形如 {"fact": "...", "type": "偏好|事实|决策"}
        self._memories: List[Dict] = []

    def add(self, fact: str, fact_type: str = "偏好") -> None:
        """
        写入一条长期记忆。

        Args:
            fact: 记忆内容（提炼出的稳定事实）
            fact_type: 记忆类型（偏好/事实/决策）
        """
        # 真实项目：这里应做去重合并（相似度比对，冲突则更新）
        self._memories.append({"fact": fact, "type": fact_type})

    def search(self, query: str, top_k: int = 3) -> List[Dict]:
        """
        检索相关记忆（读取路径）。

        真实项目：向量检索（语义召回）。
        本项目：简单关键词匹配模拟。

        Args:
            query: 查询文本
            top_k: 返回条数

        Returns:
            List[Dict]: 相关记忆列表
        """
        results = [m for m in self._memories if query in m["fact"]]
        return results[:top_k] if results else self._memories[:top_k]

    def get_all(self) -> List[Dict]:
        """获取全部长期记忆"""
        return self._memories

    def build_memory_context(self, query: str, top_k: int = 3) -> str:
        """
        构建"记忆注入文本"（检索注入）。

        把检索到的相关记忆拼成一段文本，用于注入 system prompt。

        Args:
            query: 当前查询
            top_k: 召回条数

        Returns:
            str: 记忆注入文本
        """
        memories = self.search(query, top_k)
        if not memories:
            return ""
        return "已知用户信息：\n" + "\n".join(m["fact"] for m in memories)


# 全局共享的长期记忆实例
long_term_memory = LongTermMemory()
