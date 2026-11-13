"""
文档摄入模块（Ingestion）
=======================
"上传文档 → 解析 → 分块 → 向量化写入向量库"的编排入口。

对外接口：ingest_document(file_path, source_name)
由 API 层 POST /api/upload 用 FastAPI BackgroundTasks 异步调起。

【去重设计】
id = source + 分块序号（如 "贵州茅台研报.pdf:3"）。
重复上传同一文档时，相同 id 覆盖旧向量（幂等 upsert），不会产生重复；
这也是旧版"启动时 count() 探重"的替代方案。
"""
from typing import Dict

from langchain_core.documents import Document

from app.observability.tracer import logger
from app.rag.vector_store import vector_store
from app.uploadFile.loaders import load_file
from typing import List
from langchain_text_splitters import RecursiveCharacterTextSplitter


def ingest_document(file_path: str, source_name: str) -> Dict:
    """
    摄入单个文档：解析 → 分块 → 带 id 写入向量库。

    Args:
        file_path: 本地文件路径
        source_name: 文档标识（一般用原始文件名），作为 metadata.source 与 id 前缀

    Returns:
        Dict: 处理结果（status / source / chunks / error）
    """
    try:
        text = load_file(file_path)            # 1. 按后缀解析成文本
        chunks = chunk_text(text)              # 2. 分块
        if not chunks:
            logger.warning(f"[ingest] 文档 {source_name} 分块后为空，跳过")
            return {"status": "empty", "source": source_name, "chunks": 0}

        # 3. 转成 LangChain Document，并生成幂等 id（source + 分块序号）
        documents = [
            Document(
                page_content=c,
                metadata={"source": source_name, "chunk_index": i},
            )
            for i, c in enumerate(chunks)
        ]
        ids = [f"{source_name}:{i}" for i in range(len(chunks))]

        # 4. 写入向量库（同 id 覆盖，天然去重）
        vector_store.add_documents(documents, ids=ids)
        logger.info(f"[ingest] 文档 {source_name} 摄入完成，共 {len(chunks)} 块")
        return {"status": "ok", "source": source_name, "chunks": len(chunks)}
    except Exception as e:
        logger.error(f"[ingest] 文档 {source_name} 摄入失败：{e}")
        return {"status": "error", "source": source_name, "error": str(e)}



"""
文档分块模块
============
把长文档切成合适大小的文本块，用于向量化入库。

分块是 RAG 检索质量的关键一步：
- 块太大 → 检索粒度粗、容易塞进无关内容、超 embedding 长度限制
- 块太小 → 上下文断裂、召回零散
本项目用 RecursiveCharacterTextSplitter（按段落/换行/标点递归切分，适合中文）。
"""
def chunk_text(text: str, chunk_size: int = 500, chunk_overlap: int = 50) -> List[str]:
    """
    把一段文本切成若干块。

    Args:
        text: 待分块的文本
        chunk_size: 每块最大字符数
        chunk_overlap: 相邻块重叠字符数（保留上下文衔接）

    Returns:
        List[str]: 分块后的文本列表
    """
    if not text or not text.strip():
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        # 中文优先按段落/句号/标点切分
        separators=["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""],
    )
    return splitter.split_text(text)
