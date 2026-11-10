"""
向量库模块
=========
支持两种实现，通过配置切换（config.USE_REAL_VECTOR_STORE）：

1. ChromaVectorStore：真实向量库（langchain-chroma，本地持久化）
2. MockVectorStore：内存假数据（默认，无任何依赖）

两者统一接口：similarity_search(query, k) -> List[Dict]，
下游（retriever.py）通过工厂函数获取实例，不感知具体实现。

【切换方式】
在 .env 中设置 USE_REAL_VECTOR_STORE=true 即可切换到 Chroma。
"""
from typing import List, Dict

from langchain_core.documents import Document

from app.core.config import config
from app.core.embedding import embed_model


class MockVectorStore:
    """
    模拟向量库（内存假数据）。

    真实项目中，这里应该是 Chroma / Milvus 等向量库的封装。
    """

    def __init__(self, docs: List[Dict]):
        """
        初始化向量库。

        Args:
            docs: 文档列表，每条含 content + metadata
        """
        # 内存中的文档（真实项目是向量库持久化存储）
        self._docs = docs

    def similarity_search(self, query: str, k: int = 3) -> List[Dict]:
        """
        相似度检索（向量检索）。

        本项目：用简单关键词匹配模拟向量相似度检索。

        Args:
            query: 查询文本
            k: 返回条数

        Returns:
            List[Dict]: 文档列表（含 content + metadata）
        """
        results = []
        for doc in self._docs:
            # 用股票代码或文档开头做简单匹配（真实场景是向量相似度）
            if doc["metadata"].get("code") in query or doc["content"][:4] in query:
                results.append(doc)
        # 匹配不到时返回前 k 条（模拟兜底）
        return results[:k] if results else self._docs[:k]


class ChromaVectorStore:
    """
    真实向量库（Chroma 封装）。

    使用 langchain-chroma，文档向量化后持久化到本地目录。
    用法对齐黑马项目：Chroma(collection_name, embedding_function, persist_directory)。
    """

    def __init__(self, docs: List[Dict]):
        """
        初始化 Chroma 向量库，并把文档写入。

        Args:
            docs: 文档列表，每条含 content + metadata
        """
        # 延迟 import：只有真正用 Chroma 时才加载依赖，
        # 保证 Mock 模式（未装 langchain-chroma）也能正常跑
        from langchain_chroma import Chroma

        self._store = Chroma(
            collection_name=config.CHROMA_COLLECTION_NAME,
            embedding_function=embed_model,
            persist_directory=config.CHROMA_PERSIST_DIR,
        )

        # 把 dict 文档转成 LangChain 的 Document 对象
        documents = [
            Document(page_content=d["content"], metadata=d["metadata"]) for d in docs
        ]

        # 简单去重：集合为空时才写入，避免每次启动重复添加
        try:
            count = self._store._collection.count()
        except Exception:
            count = 0  # 拿不到数量就按空处理，走写入逻辑
        if count == 0:
            self._store.add_documents(documents)

    def similarity_search(self, query: str, k: int = 3) -> List[Dict]:
        """
        相似度检索（真实 Chroma 向量检索）。

        Args:
            query: 查询文本
            k: 返回条数

        Returns:
            List[Dict]: 文档列表（统一转成 dict 格式，与 Mock 返回一致）
        """
        # Chroma 返回 Document 对象，转成统一 dict 格式
        docs = self._store.similarity_search(query, k=k)
        return [{"content": d.page_content, "metadata": d.metadata} for d in docs]


def create_vector_store(docs: List[Dict]):
    """
    工厂函数：根据配置返回 Chroma 或 Mock 向量库。

    Args:
        docs: 文档列表（含 content + metadata）

    Returns:
        向量库实例（统一 similarity_search 接口）
    """
    if config.USE_REAL_VECTOR_STORE:
        # 真实向量库
        return ChromaVectorStore(docs)
    # 默认 Mock 向量库
    return MockVectorStore(docs)
