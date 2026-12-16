"""
向量库模块
=========
支持两种实现，通过配置切换（config.USE_REAL_VECTOR_STORE）：

1. ChromaVectorStore：真实向量库（langchain-chroma，本地持久化）
2. MockVectorStore：内存假数据（默认，无任何依赖）

两者统一接口：
- similarity_search(query, k) -> List[Dict]   检索
- add_documents(documents, ids) -> None        写入（幂等 upsert，按 ids 去重）

【数据怎么进库】
文档不再在"启动时"塞进来，而是通过上传接口（POST /api/upload）
→ app/uploadFile/ingest.py 解析分块后调用 add_documents(documents, ids=ids) 写入。
id = source + 分块序号，重复上传同一文档时同 id 覆盖，天然去重，
彻底取代了旧版"构造时 count() 探重"的脆弱做法。

【切换方式】
在 .env 中设置 USE_REAL_VECTOR_STORE=true 即可切换到 Chroma。
"""
from typing import List, Dict

from langchain_core.documents import Document

from app.core.config import config
from app.core.embedding import embed_model


def _mock_terms(text: str) -> set[str]:
    import re
    normalized = text.lower()
    segments = re.findall(r"[\u4e00-\u9fff]+", normalized)
    cjk = {
        segment[index:index + 2]
        for segment in segments
        for index in range(max(0, len(segment) - 1))
    }
    return cjk | set(re.findall(r"[a-z0-9_]{2,}", normalized))


class MockVectorStore:
    """
    模拟向量库（内存假数据）。

    真实项目中，这里应该是 Chroma / Milvus 等向量库的封装。
    用 dict（id -> doc）存储，add_documents 按 id 覆盖，实现与 Chroma 一致的幂等语义。
    """

    def __init__(self):
        # id -> {"content":..., "metadata":...}，按 id 覆盖（幂等 upsert）
        self._docs: Dict[str, Dict] = {}

    def add_documents(self, documents: List[Document], ids: List[str]) -> None:
        """
        写入文档（幂等 upsert）：同 id 覆盖，不同 id 追加。

        与 Chroma 的 add_documents(ids=...) 语义对齐，去重逻辑一致。

        Args:
            documents: LangChain Document 对象列表
            ids: 与 documents 一一对应的唯一 id（id = source + 分块序号）
        """
        for doc, doc_id in zip(documents, ids):
            self._docs[doc_id] = {"content": doc.page_content, "metadata": doc.metadata}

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
        # 用轻量关键词重合模拟召回；无匹配时返回空列表，不伪造相关性。
        query_terms = _mock_terms(query)
        scored = []
        for doc in self._docs.values():
            code = str(doc["metadata"].get("code", ""))
            score = len(query_terms & _mock_terms(doc["content"]))
            if code and code in query:
                score += 5
            if score:
                scored.append((score, doc))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [doc for _, doc in scored[:k]]


class ChromaVectorStore:
    """
    真实向量库（Chroma 封装）。

    只负责"连接集合 + 检索 + 写入"，不再承担"启动时灌数据/去重"的职责——
    数据摄入统一走上传接口（app/uploadFile/ingest.py）。
    """

    def __init__(self):
        # 延迟 import：只有真正用 Chroma 时才加载依赖，
        # 保证 Mock 模式（未装 langchain-chroma）也能正常跑
        from langchain_chroma import Chroma

        self._store = Chroma(
            collection_name=config.CHROMA_COLLECTION_NAME,
            embedding_function=embed_model,
            persist_directory=config.CHROMA_PERSIST_DIR,
        )

    def add_documents(self, documents: List[Document], ids: List[str]) -> None:
        """
        写入文档（幂等 upsert）：同 id 覆盖，不同 id 追加。

        Chroma 的 add 在 id 已存在时走 upsert（覆盖），因此重复上传
        同一文档（相同 source + 分块序号）不会产生重复，天然去重。

        Args:
            documents: LangChain Document 对象列表
            ids: 与 documents 一一对应的唯一 id（id = source + 分块序号）
        """
        self._store.add_documents(documents, ids=ids)

    def similarity_search(self, query: str, k: int = 3) -> List[Dict]:
        """
        相似度检索（真实 Chroma 向量检索）。

        Args:
            query: 查询文本
            k: 返回条数

        Returns:
            List[Dict]: 文档列表（统一转成 dict 格式，与 Mock 返回一致）
        """
        docs = self._store.similarity_search(query, k=k)
        return [{"content": d.page_content, "metadata": d.metadata} for d in docs]


def create_vector_store():
    """
    工厂函数：根据配置返回 Chroma 或 Mock 向量库。

    Returns:
        向量库实例（统一 similarity_search / add_documents 接口）
    """
    if config.USE_REAL_VECTOR_STORE:
        return ChromaVectorStore()
    return MockVectorStore()


# 全局单例：retriever（查询）和 uploadFile/ingest（写入）共用同一个实例。
# 对 Chroma 来说数据持久化在磁盘、天然共享；对 Mock 来说内存单例保证
# "上传的文档能被检索到"（若各自 new 一个实例，内存数据互不可见）。
vector_store = create_vector_store()
