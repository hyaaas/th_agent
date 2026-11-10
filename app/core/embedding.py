"""
Embedding 向量化模块
==================
负责把文本转成向量，用于 RAG 检索。

本项目不调真实 Embedding 模型，因此提供 MockEmbeddings：
用文本的 MD5 哈希生成"确定性伪向量"，即——相同的文本永远得到相同的向量，
不同的文本得到不同的向量（模拟真实 embedding 的区分度）。

【格式对齐真实返回】list[list[float]]，保证下游代码不感知差异。

真实项目中，这里应换成真实 Embedding 模型，例如：
    from langchain_community.embeddings import DashScopeEmbeddings  # 阿里
    # 或其他 BGE / m3e 系列模型的封装
"""
import hashlib

from langchain_core.embeddings import Embeddings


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


# 全局共享的 Embedding 实例，其他模块直接 import 使用
embed_model = MockEmbeddings()
