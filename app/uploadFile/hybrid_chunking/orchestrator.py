"""
多策略协同切分编排模块
======================
统一入口 hybrid_chunk()：把"结构切分 + 语义切分 + 表格切分 + 多模态 + 父子切分"
五种策略协同起来，处理一篇含标题/段落/表格/图片的文档。

【协同流程】
1. parse_elements        识别元素（标题/段落/表格/图片）
2. split_by_structure    结构切分：按标题分节
3. 逐节处理：
   - 段落 → semantic_split 语义切分
   - 表格 → table_to_chunk 表格切分（保留表头）
   - 图片 → image_to_chunk 多模态（描述）
4. build_parent_child    父子切分：章节=父块，语义块/表格/图片=子块
5. 输出统一的 Document 列表（带完整元数据）

【与现有 ingest 的关系】
ingest.ingest_document 里的 chunk_text 是最简单的递归切分；
hybrid_chunk 是它的"进阶版"，可按需替换 ingest 里的分块调用。
"""
from typing import List, Tuple

from langchain_core.documents import Document

from app.uploadFile.hybrid_chunking.element_parser import parse_elements
from app.uploadFile.hybrid_chunking.multimodal_splitter import image_to_chunk
from app.uploadFile.hybrid_chunking.parent_child import build_parent_child
from app.uploadFile.hybrid_chunking.semantic_splitter import semantic_split
from app.uploadFile.hybrid_chunking.structure_splitter import split_by_structure
from app.uploadFile.hybrid_chunking.table_splitter import table_to_chunk


def hybrid_chunk(
    text: str,
    source_name: str,
    semantic_threshold: float = 0.5,
) -> Tuple[List[Document], List[Document]]:
    """
    多策略协同切分入口。

    Args:
        text: 文档全文（Markdown 或纯文本）
        source_name: 文档标识（文件名），用于 metadata.source 与父块 id
        semantic_threshold: 语义切分的相似度阈值（0~1，越大切得越碎）

    Returns:
        (子块列表, 父块列表)：
        - 子块（正文/表格/图片，带 parent_id）→ 写入向量库用于检索
        - 父块（章节完整内容）→ 检索命中子块后，反查父块喂给模型
    """
    # 1. 识别元素（标题/段落/表格/图片）
    elements = parse_elements(text)

    # 2. 结构切分：按标题分节
    sections = split_by_structure(elements)

    # 3. 逐节处理：不同元素走不同切分策略
    all_child_docs: List[Document] = []
    all_parent_docs: List[Document] = []
    table_count = 0
    image_count = 0

    for sec_index, section in enumerate(sections):
        section_title = section["title"]
        section_children: List[Document] = []

        for el in section["elements"]:
            etype = el["type"]
            if etype == "paragraph":
                # 段落 → 语义切分
                for sub in semantic_split(el["content"], threshold=semantic_threshold):
                    section_children.append(Document(
                        page_content=sub,
                        metadata={"source": source_name, "type": "text", "section": section_title},
                    ))
            elif etype == "table":
                # 表格 → 表格切分（保留表头）
                section_children.append(table_to_chunk(el, source_name, section_title, table_count))
                table_count += 1
            elif etype == "image":
                # 图片 → 多模态（描述）
                section_children.append(image_to_chunk(el, source_name, section_title, image_count))
                image_count += 1

        if not section_children:
            continue

        # 4. 父子切分：章节=父块，章节内元素块=子块
        children, parent = build_parent_child(
            source_name, section_title, sec_index, section_children
        )
        all_child_docs.extend(children)
        all_parent_docs.append(parent)

    return all_child_docs, all_parent_docs
