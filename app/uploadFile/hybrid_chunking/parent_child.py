"""
父子切分模块
============
建立"父块（大块，喂模型）"与"子块（小块，检索）"的映射。

【核心思想】
- 子块：小块，embedding 更纯，用于向量检索（找得准）
- 父块：大块，上下文完整，检索命中后返回（看得全）

检索流程：query → 命中子块 → 返回子块所属父块（完整上下文）。

【本项目落点】
父块 = 章节（结构切分产物，含章节标题 + 该章节全部内容）
子块 = 章节内的语义块 / 表格 / 图片
子块 metadata 里记 parent_id，检索命中子块后可反查父块。
"""
from typing import List, Tuple

from langchain_core.documents import Document


def build_parent_child(
    source_name: str,
    section_title: str,
    section_index: int,
    child_docs: List[Document],
) -> Tuple[List[Document], Document]:
    """
    为一个章节建立父子关系。

    Args:
        source_name: 文档标识
        section_title: 章节标题
        section_index: 章节序号
        child_docs: 该章节的子块（语义块/表格/图片）

    Returns:
        (子块列表, 父块)：子块已带上 parent_id；父块为完整章节内容
    """
    parent_id = f"{source_name}:sec_{section_index}"

    # 父块正文 = 章节标题 + 该章节所有子块正文拼接
    parent_content = section_title + "\n" + "\n\n".join(d.page_content for d in child_docs)

    # 给每个子块打上 parent_id（检索命中子块后可反查父块）
    for d in child_docs:
        d.metadata["parent_id"] = parent_id
        d.metadata["section_index"] = section_index

    parent_doc = Document(
        page_content=parent_content,
        metadata={
            "source": source_name,
            "type": "parent",
            "section": section_title,
            "parent_id": parent_id,
            "section_index": section_index,
        },
    )
    return child_docs, parent_doc
