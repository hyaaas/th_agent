"""
多模态切分模块
==============
把图片元素转成 chunk，内容为图片的语义描述。

【真实项目做法】
图片本身不能直接进向量库，标准做法是用多模态模型（GPT-4V / Qwen-VL / 豆包视觉）
对图片生成文字描述，再把描述作为文本参与向量检索。

【本项目示例】
用图片的 alt 文本 + url 生成占位描述；真实接多模态模型时，
把 _describe_image 里的占位逻辑替换成调用视觉模型即可。
"""
from typing import Dict

from langchain_core.documents import Document


def _describe_image(alt: str, url: str) -> str:
    """
    生成图片的文字描述。

    示例：占位描述（alt + url）。
    真实：调用多模态模型生成语义描述，例如
        "这是一张贵州茅台 2024 年营收趋势图，营收从 1500 亿增长到 1700 亿"。
    """
    if alt:
        return f"[图片描述] {alt}（图片地址：{url}）"
    return f"[图片]（图片地址：{url}）"


def image_to_chunk(image: Dict, source_name: str, section_title: str, index: int) -> Document:
    """把图片元素转成 Document chunk。"""
    desc = _describe_image(image.get("alt", ""), image.get("url", ""))

    return Document(
        page_content=desc,
        metadata={
            "source": source_name,
            "type": "image",
            "section": section_title,
            "alt": image.get("alt", ""),
            "url": image.get("url", ""),
            "chunk_index": index,
        },
    )
