"""
语义切分模块
============
用 embedding 相似度找"语义断点"：
逐句编码 → 计算相邻句子相似度 → 相似度骤降（低于阈值）处断开 → 合并成块。

【原理示意】
"茅台营收增长15%" ─相似度0.9─► "增长主要来自直营渠道"  ← 语义连续，不切
"增长主要来自直营渠道" ─相似度0.2─► "公司董事会改选"   ← 语义突变，切！

【注意】
Mock 模式下 embed_model 是 MD5 伪向量，无真实语义，相似度接近随机，
语义切分效果差；切换到真实 Embedding（OpenAIEmbeddings 等）后才有效。
"""
from typing import List

from app.core.embedding import embed_model

# 句子结束标点（中文 + 英文）
_SENT_END = set("。！？；!?;\n")


def _split_sentences(text: str) -> List[str]:
    """按标点/换行把文本切成句子，保留句子完整性。"""
    sentences: List[str] = []
    buf = ""
    for ch in text:
        buf += ch
        if ch in _SENT_END:
            s = buf.strip()
            if s:
                sentences.append(s)
            buf = ""
    tail = buf.strip()
    if tail:
        sentences.append(tail)
    return sentences


def _cosine(a: List[float], b: List[float]) -> float:
    """余弦相似度。"""
    dot = sum(x * y for x, y in zip(a, b))
    na = sum(x * x for x in a) ** 0.5
    nb = sum(y * y for y in b) ** 0.5
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def semantic_split(text: str, threshold: float = 0.5, max_chunk_size: int = 800) -> List[str]:
    """
    语义切分：按 embedding 相似度找断点，把一段文本切成若干语义块。

    Args:
        text: 待切分的段落文本
        threshold: 相邻句子相似度低于该值则断开（0~1，越大切得越碎）
        max_chunk_size: 单个块最大字符数，超过则硬切（防止某块过长）

    Returns:
        List[str]: 语义块列表
    """
    text = text.strip()
    if not text:
        return []

    sentences = _split_sentences(text)
    if len(sentences) <= 1:
        return [text]

    try:
        vectors = embed_model.embed_documents(sentences)
    except Exception:
        # embedding 失败（如 mock 向量维度异常）→ 降级为整段返回
        return [text]

    # 计算相邻句子相似度，低于阈值的下标作为断点（断点 = 新块的起始句子下标）
    breakpoints = {0}
    for i in range(len(sentences) - 1):
        sim = _cosine(vectors[i], vectors[i + 1])
        if sim < threshold:
            breakpoints.add(i + 1)

    # 按断点合并句子成块
    chunks: List[str] = []
    buf = ""
    for i, s in enumerate(sentences):
        if i in breakpoints and buf:
            chunks.append(buf)
            buf = ""
        buf = (buf + s) if buf else s
    if buf:
        chunks.append(buf)

    # max_chunk_size 兜底：超长块再按长度硬切
    final: List[str] = []
    for c in chunks:
        if len(c) <= max_chunk_size:
            final.append(c)
        else:
            for j in range(0, len(c), max_chunk_size):
                final.append(c[j:j + max_chunk_size])
    return final
