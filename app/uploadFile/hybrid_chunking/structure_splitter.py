"""
结构切分模块
============
按标题（# / ## / ###）把元素列表切分成"章节（section）"。

每个 section 携带：
- title：章节标题
- level：标题层级（1~6）
- elements：该章节下的所有元素（段落/表格/图片）

这是"父子切分"里"父块"的天然来源：
一个章节 = 一个父块（上下文完整），章节内的语义块/表格/图片 = 子块（检索精准）。
"""
from typing import Dict, List, Optional


def split_by_structure(elements: List[Dict]) -> List[Dict]:
    """
    把元素列表按标题切分成章节。

    Args:
        elements: parse_elements 的输出

    Returns:
        List[Dict]: 章节列表，每个：
            {"title": str, "level": int, "elements": [元素...]}
        没有标题的元素（文档开头正文）归入 title="" 的"前言"章节。
    """
    sections: List[Dict] = []
    current: Optional[Dict] = None

    for el in elements:
        if el["type"] == "heading":
            # 遇到标题 → 开新章节
            current = {"title": el["content"], "level": el["level"], "elements": []}
            sections.append(current)
        else:
            # 非标题元素 → 归入当前章节；没有章节则先建一个"前言"
            if current is None:
                current = {"title": "", "level": 0, "elements": []}
                sections.append(current)
            current["elements"].append(el)

    return sections
