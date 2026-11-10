"""
混合检索模块
==========
实现"稀疏检索（关键词）+ 稠密检索（向量）+ RRF 融合"的混合检索。

【各环节说明】
1. keyword_search  稀疏检索：模拟 BM25，简单关键词匹配打分
2. vector_search   稠密检索：模拟向量相似度检索
3. rrf_fusion      RRF（倒数排名融合）：把多路结果融合成统一排序
4. rerank          重排：对融合结果精排（交叉编码器，本项目 mock）
5. hybrid_retrieve 混合检索入口：关键词 + 向量 → RRF 融合 → 重排

【真实项目】
- 稀疏检索走 BM25（Elasticsearch / Lucene）
- 稠密检索走向量库（Chroma / Milvus）
- RRF 融合逻辑是真实可用的（本项目 RRF 就是真实实现）
"""
from typing import List, Dict

from data.mock_data import RESEARCH_DOCS
from app.rag.vector_store import create_vector_store
from app.rag.reranker import rerank

# 全局向量库实例
# 通过工厂函数创建：根据配置自动选 Chroma（真实）或 Mock（内存）
vector_store = create_vector_store(RESEARCH_DOCS)


def keyword_search(query: str, top_k: int = 5) -> List[Dict]:
    """
    关键词检索（稀疏检索）。

    真实实现：BM25 打分（Elasticsearch / Lucene）。
    本项目：模拟，按 query 中的字在文档里出现次数打分。

    Args:
        query: 查询文本
        top_k: 返回条数

    Returns:
        List[Dict]: 文档列表
    """
    scored = []  # [(分数, 文档)]
    for doc in RESEARCH_DOCS:
        # 简单匹配打分：query 里的每个字在文档中出现次数累加
        score = sum(1 for w in query if w in doc["content"])
        if score > 0:
            scored.append((score, doc))
    # 按分数降序
    scored.sort(key=lambda x: -x[0])
    return [doc for _, doc in scored[:top_k]]


def vector_search(query: str, top_k: int = 5) -> List[Dict]:
    """
    向量检索（稠密检索）。

    真实实现：query 向量化后，在向量库做 ANN 检索。
    本项目：调用 mock 向量库。

    Args:
        query: 查询文本
        top_k: 返回条数

    Returns:
        List[Dict]: 文档列表
    """
    return vector_store.similarity_search(query, k=top_k)


def rrf_fusion(ranked_lists: List[List[Dict]], k: int = 60) -> List[Dict]:
    """
    RRF（Reciprocal Rank Fusion，倒数排名融合）。

    把多路召回结果融合成统一排序。
    公式：score(d) = Σ 1/(k + rank_i(d))
    - rank_i(d)：文档 d 在第 i 路结果中的排名（从 1 开始）
    - k：常数，一般取 60，防止单个排名过高时权重爆炸

    只依赖排名、不依赖分数，所以能把不同量纲的分数（BM25 vs 向量）直接融合。

    Args:
        ranked_lists: 多路排序结果，每路是一个文档列表
        k: RRF 常数

    Returns:
        List[Dict]: 融合后的统一排序文档列表
    """
    scores = {}   # 文档标识 -> RRF 总分
    doc_map = {}  # 文档标识 -> 文档对象

    for lst in ranked_lists:
        for rank, doc in enumerate(lst):
            # 用 content 作为文档唯一标识
            key = doc["content"]
            doc_map[key] = doc
            # 累加该文档在本路的 RRF 分
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank + 1)

    # 按 RRF 总分降序排序
    sorted_keys = sorted(scores, key=lambda x: -scores[x])
    return [doc_map[key] for key in sorted_keys]


def hybrid_retrieve(query: str, top_k: int = 3) -> List[Dict]:
    """
    混合检索入口（完整链路）。

    流程：关键词检索 + 向量检索 → RRF 融合 → 重排精排 → 返回 top_k。

    Args:
        query: 查询文本
        top_k: 返回条数

    Returns:
        List[Dict]: 混合检索结果
    """
    # 第一步：两路召回
    kw_results = keyword_search(query, top_k=top_k)
    vec_results = vector_search(query, top_k=top_k)

    # 第二步：RRF 融合
    fused = rrf_fusion([kw_results, vec_results])

    # 第三步：重排（精排）—— 对融合结果用交叉编码器重新打分，
    # 把最相关的提到前面（真实项目用 BGE-Reranker，本项目 mock）
    return rerank(fused, query, top_k=top_k)
