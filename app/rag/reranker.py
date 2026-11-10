"""
重排模块（Rerank）
===============
真实项目：用交叉编码器（如 BGE-Reranker）对召回结果精排。
本项目：mock，用简单匹配打分模拟重排。

【重排的作用】
召回阶段（双塔）为了快，只能粗筛；重排阶段（交叉编码器）为了准，
把 query 和 doc 拼成整体一起编码，做精细打分，把最相关的提到前面。

真实实现示例：
    from langchain_community.cross_encoders import HuggingFaceCrossEncoder
    # 或直接调用 reranker 模型 API
"""
from typing import List, Dict


def rerank(docs: List[Dict], query: str, top_k: int = 3) -> List[Dict]:
    """
    对召回结果重排（精排）。

    真实实现：
        1. 把 query 和每个 doc 拼成 [CLS] query [SEP] doc [SEP]
        2. 用交叉编码器（Cross-Encoder）打分
        3. 按分数降序返回 top_k
    本项目：mock，按 query 词在文档中出现次数打分排序。

    Args:
        docs: 召回文档列表
        query: 查询文本
        top_k: 返回条数

    Returns:
        List[Dict]: 重排后的文档列表
    """
    scored = []
    for doc in docs:
        # mock 打分：query 词在文档中出现次数
        score = sum(1 for w in query if w in doc["content"])
        scored.append((score, doc))
    scored.sort(key=lambda x: -x[0])
    return [doc for _, doc in scored[:top_k]]
