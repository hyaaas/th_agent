"""
RAG 检索工具
==========
把"知识库检索"能力封装成工具，供 Agent 调用。

Agent 在回答投研问题时，通过本工具检索知识库中的研报资料，
实现"检索增强生成（RAG）"。
"""
from langchain_core.tools import tool

from app.rag.retriever import hybrid_retrieve


@tool(description="从知识库中检索相关研报资料。入参 query 为检索内容。返回相关文档内容。")
def search_knowledge(query: str) -> str:
    """
    知识库检索工具（RAG）。

    Args:
        query: 检索内容

    Returns:
        str: 检索到的文档内容（多条用换行分隔）
    """
    # 调用混合检索（关键词 + 向量 + RRF 融合 + 重排）
    docs = hybrid_retrieve(query, top_k=3)

    if not docs:
        return "未检索到相关资料"

    # 把文档列表转成可读字符串
    parts = []
    for d in docs:
        source = d.get("metadata", {}).get("source", "未知来源")
        parts.append(f"[{source}] {d['content']}")
    return "\n\n".join(parts)
