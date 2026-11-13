"""
Embedding 向量化模块
==================
负责把文本转成向量，用于 RAG 检索。

支持两种实现，通过配置切换（config.USE_REAL_EMBEDDING）：
1. OpenAIEmbeddings：真实向量模型（OpenAI 兼容接口，可接 SiliconFlow/智谱/Qwen 等）
2. MockEmbeddings：MD5 哈希生成的"确定性伪向量"（默认，无需 key）

【格式对齐】两者都实现 LangChain 的 Embeddings 接口，下游代码不感知差异。

【注意】向量库里的向量维度由 embedding 模型决定。若中途切换 embedding
（比如从 Mock 的 8 维伪向量换到真实 1536 维），旧集合维度不匹配，
需要删除 chroma_db/ 目录重建（或换一个 collection 名）。
"""
import hashlib

from langchain_core.embeddings import Embeddings

from app.core.config import config


class MockEmbeddings(Embeddings):
    """
    模拟 Embedding 类。

    用文本哈希生成确定性伪向量：同文本→同向量，异文本→异向量。
    这样即使切换到真实 Chroma 向量库，不同文档也能被"区分"开，
    （虽然语义上仍是随机的，真实语义效果需换真实 embedding 模型）。
    """

    def _embed(self, text: str):
        """
        把单个文本转成伪向量。

        Args:
            text: 文本

        Returns:
            list[float]: 8 维伪向量（取值 -1~1）
        """
        # 用 MD5 生成 16 字节摘要，取前 8 字节转成 -1~1 的浮点
        digest = hashlib.md5(text.encode("utf-8")).digest()
        return [(b / 127.5 - 1.0) for b in digest[:8]]

    def embed_documents(self, texts):
        """
        批量把文档转成向量（用于入库时向量化文档）。

        Args:
            texts: 文档文本列表，如 ["文档1", "文档2"]

        Returns:
            list[list[float]]: 每个文档对应的向量
        """
        # 真实实现：调用 Embedding 模型，如 BGE
        return [self._embed(t) for t in texts]

    def embed_query(self, text):
        """
        把查询文本转成向量（用于检索时向量化 query）。

        Args:
            text: 查询文本

        Returns:
            list[float]: 查询向量
        """
        # 真实实现：调用 Embedding 模型
        return self._embed(text)


def create_embedding():
    """
    创建 Embedding 实例：按配置返回真实模型或 Mock。

    真实模式要求 USE_REAL_EMBEDDING=true 且已配 EMBEDDING_API_KEY，
    否则回退 MockEmbeddings（保证无 key 也能跑通流程）。

    Returns:
        Embeddings: 向量化实例
    """
    if config.USE_REAL_EMBEDDING and config.EMBEDDING_API_KEY:
        # 延迟 import：只有真正用真实 Embedding 时才加载依赖
        from langchain_openai import OpenAIEmbeddings

        kwargs = {
            "model": config.EMBEDDING_MODEL,
            "api_key": config.EMBEDDING_API_KEY,
        }
        if config.EMBEDDING_BASE_URL:
            kwargs["base_url"] = config.EMBEDDING_BASE_URL
        return OpenAIEmbeddings(**kwargs)
    return MockEmbeddings()


# 全局共享的 Embedding 实例，其他模块直接 import 使用
embed_model = create_embedding()
