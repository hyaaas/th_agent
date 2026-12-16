"""
文档元素识别模块
================
把 Markdown / 纯文本解析成"元素列表"，识别出文档中的：
- 标题（# / ## / ### ...）
- 段落（普通文本块）
- 表格（| ... | 语法）
- 图片（![alt](url) 语法）

这是"多策略协同切分"的第一步：先识别文档里有哪些元素，
再对每种元素用对应的切分策略（见 orchestrator.hybrid_chunk）。

【为什么研报适合按元素识别】
金融研报结构固定：标题（章节）→ 段落（正文论证）→ 表格（财务数据）→ 图片（图表）。
按元素识别后，标题走结构切分、段落走语义切分、表格走表格切分、
图片走多模态处理，各取所长，而不是一刀切。
"""
import re
from typing import Dict, List, Optional

# 标题行：行首 1~6 个 # 加空格
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")
# 表格行：以 | 开头、以 | 结尾（兼容行首尾空格）
_TABLE_ROW_RE = re.compile(r"^\s*\|.*\|\s*$")
# 表格分隔行：|---|:---:|... 用于识别表头与数据行的分界
_TABLE_SEP_RE = re.compile(r"^\s*\|[\s:\-|]+\|\s*$")
# 图片：![alt 文本](url)
_IMAGE_RE = re.compile(r"!\[([^\]]*)\]\(([^)]+)\)")


def parse_elements(text: str) -> List[Dict]:
    """
    把文档文本解析成元素列表。

    Args:
        text: 文档全文（Markdown 或纯文本）

    Returns:
        List[Dict]: 元素列表，各元素字段：
            - type: "heading" | "paragraph" | "table" | "image"
            - heading 额外: level(int), content(str)
            - paragraph 额外: content(str)
            - table 额外: content(str 原始), headers(List[str]), rows(List[List[str]])
            - image 额外: content(str 原始), alt(str), url(str)
    """
    elements: List[Dict] = []
    lines = text.split("\n")
    n = len(lines)
    i = 0
    paragraph_buf: List[str] = []

    def flush_paragraph() -> None:
        """把累积的普通行合并成一个段落元素（段落内嵌图片会先拆出来）。"""
        if not paragraph_buf:
            return
        content = "\n".join(paragraph_buf).strip()
        paragraph_buf.clear()
        if not content:
            return
        _append_text_with_images(elements, content)

    while i < n:
        line = lines[i]
        stripped = line.strip()

        # 1) 标题行
        m = _HEADING_RE.match(line)
        if m:
            flush_paragraph()
            elements.append({
                "type": "heading",
                "level": len(m.group(1)),
                "content": m.group(2).strip(),
            })
            i += 1
            continue

        # 2) 表格块：连续的表格行
        if _TABLE_ROW_RE.match(stripped):
            flush_paragraph()
            table_lines: List[str] = []
            while i < n and _TABLE_ROW_RE.match(lines[i].strip()):
                table_lines.append(lines[i].strip())
                i += 1
            table = _parse_table(table_lines)
            if table is not None:
                elements.append({"type": "table", **table})
            continue

        # 3) 普通行：累积到段落缓冲区
        paragraph_buf.append(line)
        i += 1

    flush_paragraph()
    return elements


def _append_text_with_images(elements: List[Dict], content: str) -> None:
    """把一段文本里的图片拆成 image 元素，剩余文字作为 paragraph 元素。"""
    matches = list(_IMAGE_RE.finditer(content))
    if not matches:
        elements.append({"type": "paragraph", "content": content})
        return

    cursor = 0
    for m in matches:
        text_part = content[cursor:m.start()].strip()
        if text_part:
            elements.append({"type": "paragraph", "content": text_part})
        elements.append({
            "type": "image",
            "content": m.group(0),
            "alt": m.group(1).strip(),
            "url": m.group(2).strip(),
        })
        cursor = m.end()

    tail = content[cursor:].strip()
    if tail:
        elements.append({"type": "paragraph", "content": tail})


def _parse_table(table_lines: List[str]) -> Optional[Dict]:
    """
    解析 markdown 表格行列表，返回 headers + rows。

    表格结构：
        | 指标 | 2023 | 2024 |          ← headers
        | ---- | ---- | ---- |          ← 分隔行（跳过）
        | 营收 | 1500 | 1700 |          ← rows
    """
    if len(table_lines) < 2:
        return None

    def split_row(line: str) -> List[str]:
        # 去掉首尾的 |，再按 | 切分，去首尾空白
        inner = line.strip().strip("|")
        return [c.strip() for c in inner.split("|")]

    headers = split_row(table_lines[0])
    # 找到分隔行（|----|----|），它之后才是数据行
    data_start = 1
    if _TABLE_SEP_RE.match(table_lines[1]):
        data_start = 2

    rows = [split_row(l) for l in table_lines[data_start:]]
    # 过滤掉全是空字符串的行
    rows = [r for r in rows if any(c for c in r)]

    if not headers or not rows:
        return None

    return {
        "content": "\n".join(table_lines),
        "headers": headers,
        "rows": rows,
    }
