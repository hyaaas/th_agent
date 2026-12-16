"""
表格切分模块
============
把表格元素转成一个完整 chunk，保留表头 + 所有行。

【为什么表格要单独切】
表格如果被普通文本切分器切断，会变成无法理解的数据碎片：
表头丢失 → 每行数据失去列含义；一行被劈成两半 → 数据残缺。
所以表格必须作为一个完整单元处理，表头始终保留。
"""
from typing import Dict

from langchain_core.documents import Document


def table_to_chunk(table: Dict, source_name: str, section_title: str, index: int) -> Document:
    """
    把表格元素转成 Document chunk。

    Args:
        table: element_parser 产出的表格元素（含 headers/rows/content）
        source_name: 文档标识（用于 metadata.source）
        section_title: 所属章节标题（用于 metadata.section）
        index: 表格在文档中的序号

    Returns:
        Document: 表格 chunk，metadata 带 type=table、headers 等
    """
    # 保留 markdown 表格原样作为正文（结构完整、可读）
    content = table["content"]

    return Document(
        page_content=content,
        metadata={
            "source": source_name,
            "type": "table",
            "section": section_title,
            "headers": table.get("headers", []),
            "chunk_index": index,
        },
    )
