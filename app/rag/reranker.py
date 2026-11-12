"""
重排模块（Rerank）
===============
对召回结果精排（交叉编码器 Cross-Encoder）。

【重排的作用】
召回阶段（双塔 Bi-Encoder）为了快，只能粗筛——query 和 doc 各自独立编码，
两者"互相看不见"，精度有限。
重排阶段（交叉编码器 Cross-Encoder）为了准，把 query 和 doc 拼成整体一起编码，
注意力逐 token 对齐，做精细的相关性打分，把最相关的提到前面。

【两种实现，通过开关切换】
- _rerank_real：真实交叉编码器（BGE-Reranker）
- _rerank_mock：简单关键词打分（无需依赖）

【依赖说明】
真实实现依赖 sentence-transformers（黑马 langchain1.2 环境未装），
需先执行：pip install sentence-transformers
模型 BAAI/bge-reranker-base 首次运行会自动联网下载。
"""
from typing import List, Dict, Tuple, Optional

# =====================================================================
# 重排模式开关
# True  = 使用真实交叉编码器（BGE-Reranker）
#         前置：pip install sentence-transformers（模型首次运行联网下载）
# False = 使用 Mock 打分（无需任何依赖，开箱即用）
# =====================================================================
USE_REAL_RERANKER = False

# 使用的重排模型（中文场景 bge-reranker-base 即可，CPU 可跑）
RERANKER_MODEL = "BAAI/bge-reranker-base"

# 全局单例缓存：交叉编码器加载很慢（几秒~几十秒），避免每次重排都重新加载
_cross_encoder: Optional[object] = None


def _rerank_real(docs: List[Dict], query: str, top_k: int) -> List[Dict]:
    """
    真实重排：用 BGE-Reranker 交叉编码器打分。

    原理：
    1. 把 (query, doc) 拼成 [CLS] query [SEP] doc [SEP] 一起输入模型
    2. 交叉编码器做深度语义交互，输出相关性分数
    3. 按分数降序，取 top_k

    Args:
        docs: 召回文档列表（含 content + metadata）
        query: 查询文本
        top_k: 返回条数

    Returns:
        List[Dict]: 重排后的文档列表
    """
    # 延迟 import：只有真正启用真实重排时才加载依赖
    from langchain_community.cross_encoders import HuggingFaceCrossEncoder

    global _cross_encoder
    if _cross_encoder is None:
        # 首次调用：加载模型（联网下载，耗时较长）
        # device="cpu"：跨环境兼容；有 NVIDIA GPU 可改成 "cuda"
        _cross_encoder = HuggingFaceCrossEncoder(
            model_name=RERANKER_MODEL,
            model_kwargs={"device": "cpu"},
        )

    # 构造 (query, doc) 文本对
    pairs: List[Tuple[str, str]] = [(query, doc["content"]) for doc in docs]

    # 交叉编码器打分，得到每个文档的相关性分数
    scores: List[float] = list(_cross_encoder.score(pairs))

    # 按分数降序，取 top_k
    scored = sorted(zip(scores, docs), key=lambda x: -x[0])
    return [doc for _, doc in scored[:top_k]]


def _rerank_mock(docs: List[Dict], query: str, top_k: int) -> List[Dict]:
    """
    Mock 重排：按 query 词在文档中出现次数打分（无需依赖）。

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


def rerank(docs: List[Dict], query: str, top_k: int = 3) -> List[Dict]:
    """
    重排入口：根据 USE_REAL_RERANKER 开关选择真实/Mock 实现。

    Args:
        docs: 召回文档列表（含 content + metadata）
        query: 查询文本
        top_k: 返回条数

    Returns:
        List[Dict]: 重排后的文档列表
    """
    if USE_REAL_RERANKER:
        # 真实交叉编码器（需装 sentence-transformers）
        return _rerank_real(docs, query, top_k)
    # 默认 Mock 打分（无需依赖）
    return _rerank_mock(docs, query, top_k)
