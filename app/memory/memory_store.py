"""
长期记忆存储层
============
长期记忆的持久化存储，支持两种实现（配置切换 config.USE_REAL_VECTOR_STORE）：

1. ChromaMemoryStore：真实向量库（langchain-chroma，语义召回 + 按 user_id 隔离）
2. MockMemoryStore：内存假数据（默认，无依赖，仅字符串匹配）

两者统一接口：
- add(fact, user_id, fact_type)        写入一条记忆
- search(query, user_id, k)            语义检索（按 user_id 隔离，防串号）
- search_with_score(query, user_id, k) 带距离检索（用于去重判断）
- get_all(user_id)                     获取某用户全部记忆

【为什么长期记忆存向量库】
长期记忆的读取是"用当前 query 语义召回相关记忆"，向量库的语义检索是正解。
每条记忆 = content(fact 文本) + metadata(user_id / type / created_at)，
按 user_id 过滤，保证 A 用户的偏好不会被 B 用户召回。
"""
from typing import List, Dict, Tuple

from app.core.config import config
from app.core.embedding import embed_model


class MockMemoryStore:
    """
    模拟记忆存储（内存假数据）。

    真实项目：这里应是 Chroma / pgvector 等向量库的封装。
    本项目：用内存 list + 简单关键词匹配，模拟语义检索，无任何依赖。
    """

    def __init__(self):
        # 内存记忆列表，每条 {"fact":..., "type":..., "user_id":...}
        self._memories: List[Dict] = []

    def add(self, fact: str, user_id: str, fact_type: str = "偏好") -> None:
        """写入一条记忆（内存 append）"""
        self._memories.append({"fact": fact, "type": fact_type, "user_id": user_id})

    def search(self, query: str, user_id: str, k: int = 3) -> List[Dict]:
        """
        语义检索（本项目用关键词匹配模拟）。

        只返回指定 user_id 的记忆（隔离）。

        Args:
            query: 查询文本
            user_id: 用户标识
            k: 返回条数

        Returns:
            List[Dict]: 记忆列表
        """
        mine = [m for m in self._memories if m["user_id"] == user_id]
        # 简单关键词匹配：query 里的词出现在 fact 里就算相关
        results = [m for m in mine if query in m["fact"]]
        return results[:k] if results else mine[:k]

    def search_with_score(self, query: str, user_id: str, k: int = 1) -> List[Tuple[Dict, float]]:
        """
        带"相似度"的检索（用于去重判断）。

        本项目：完全相同返回距离 0，否则距离 1（模拟"完全相同才视为重复"）。

        Args:
            query: 查询文本
            user_id: 用户标识
            k: 返回条数

        Returns:
            List[Tuple[Dict, float]]: (记忆, 距离) 列表，距离越小越相似
        """
        mine = [m for m in self._memories if m["user_id"] == user_id]
        scored = [(m, 0.0 if m["fact"] == query else 1.0) for m in mine]
        # 按距离升序（最近的在前），取前 k
        scored.sort(key=lambda x: x[1])
        return scored[:k]

    def get_all(self, user_id: str) -> List[Dict]:
        """获取某用户全部记忆"""
        return [m for m in self._memories if m["user_id"] == user_id]


class ChromaMemoryStore:
    """
    真实记忆存储（Chroma 向量库封装）。

    每条记忆用 embedding 向量化后写入 Chroma，检索走语义相似度，
    并通过 metadata 里的 user_id 过滤实现用户隔离。
    """

    def __init__(self):
        # 延迟 import：只有真正用 Chroma 时才加载依赖，
        # 保证 Mock 模式（未装 langchain-chroma）也能正常跑
        from langchain_chroma import Chroma

        self._store = Chroma(
            collection_name=config.CHROMA_MEMORY_COLLECTION_NAME,  # 独立的记忆集合
            embedding_function=embed_model,
            persist_directory=config.CHROMA_PERSIST_DIR,
        )

    def add(self, fact: str, user_id: str, fact_type: str = "偏好") -> None:
        """
        写入一条记忆（向量化后持久化到 Chroma）。

        Args:
            fact: 记忆内容
            user_id: 用户标识（写入 metadata，检索时按它过滤）
            fact_type: 记忆类型
        """
        # metadata 存结构化字段，检索时可过滤
        self._store.add_texts(
            texts=[fact],
            metadatas=[{"user_id": user_id, "type": fact_type}],
        )

    def search(self, query: str, user_id: str, k: int = 3) -> List[Dict]:
        """
        语义检索（真实向量检索 + user_id 过滤）。

        Args:
            query: 查询文本
            user_id: 用户标识
            k: 返回条数

        Returns:
            List[Dict]: 记忆列表（统一 dict 格式，与 Mock 返回一致）
        """
        docs = self._store.similarity_search(
            query,
            k=k,
            filter={"user_id": user_id},  # metadata 过滤，实现用户隔离
        )
        return [
            {"fact": d.page_content, "type": d.metadata.get("type", "偏好"), "user_id": user_id}
            for d in docs
        ]

    def search_with_score(self, query: str, user_id: str, k: int = 1) -> List[Tuple[Dict, float]]:
        """
        带距离的检索（用于去重判断：距离越小越相似）。

        Args:
            query: 查询文本
            user_id: 用户标识
            k: 返回条数

        Returns:
            List[Tuple[Dict, float]]: (记忆, 距离) 列表
        """
        docs_and_scores = self._store.similarity_search_with_score(
            query,
            k=k,
            filter={"user_id": user_id},
        )
        return [
            (
                {"fact": d.page_content, "type": d.metadata.get("type", "偏好"), "user_id": user_id},
                score,
            )
            for d, score in docs_and_scores
        ]

    def get_all(self, user_id: str) -> List[Dict]:
        """
        获取某用户全部记忆（按 user_id 过滤）。

        Args:
            user_id: 用户标识

        Returns:
            List[Dict]: 记忆列表
        """
        try:
            raw = self._store.get(where={"user_id": user_id})
            return [
                {"fact": doc, "type": meta.get("type", "偏好"), "user_id": user_id}
                for doc, meta in zip(raw["documents"], raw["metadatas"])
            ]
        except Exception:
            # 兜底：集合为空或查询异常时返回空列表
            return []


def create_memory_store():
    """
    工厂函数：根据配置返回 Chroma 或 Mock 记忆存储。

    Returns:
        记忆存储实例（统一 add/search/search_with_score/get_all 接口）
    """
    if config.USE_REAL_VECTOR_STORE:
        return ChromaMemoryStore()
    return MockMemoryStore()
