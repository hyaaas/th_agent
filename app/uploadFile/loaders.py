"""
文档加载器模块
=============
根据文件后缀选择合适的加载器，把文件内容解析成纯文本。

支持的类型（按后缀）：
- .txt / .md  直接按文本读取
- .pdf        用 PyPDFLoader 解析
- .docx       用 Docx2txtLoader 解析
无对应加载器的后缀 → 抛 ValueError（调用方返回"类型不支持"）。

【注意】PDF/Word 的解析依赖 langchain-community，只在真正解析时才延迟 import，
避免 Mock 模式（未装相关依赖）也能正常 import 本模块。
"""
import os
from typing import List

# 支持的扩展名（统一小写，不含点）
SUPPORTED_EXTENSIONS: List[str] = [".txt", ".md", ".pdf", ".docx"]


def load_file(file_path: str) -> str:
    """
    根据文件后缀解析文件，返回纯文本内容。

    Args:
        file_path: 文件路径（含后缀）

    Returns:
        str: 解析出的纯文本

    Raises:
        ValueError: 文件不存在，或后缀无对应加载器
    """
    if not os.path.exists(file_path):
        raise ValueError(f"文件不存在：{file_path}")

    ext = os.path.splitext(file_path)[1].lower()

    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"不支持的文件类型：{ext or '无后缀'}")

    if ext in (".txt", ".md"):
        return _load_text(file_path)
    if ext == ".pdf":
        return _load_pdf(file_path)
    if ext == ".docx":
        return _load_docx(file_path)

    raise ValueError(f"不支持的文件类型：{ext}")


def _load_text(file_path: str) -> str:
    """读取纯文本（utf-8，失败回退 gbk，兼容中文 Windows 环境）。"""
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            return f.read()
    except UnicodeDecodeError:
        with open(file_path, "r", encoding="gbk", errors="ignore") as f:
            return f.read()


def _load_pdf(file_path: str) -> str:
    """用 PyPDFLoader 解析 PDF，返回各页文本拼接。"""
    from langchain_community.document_loaders import PyPDFLoader

    pages = PyPDFLoader(file_path).load()
    return "\n".join(p.page_content for p in pages)


def _load_docx(file_path: str) -> str:
    """用 Docx2txtLoader 解析 Word，返回全文。"""
    from langchain_community.document_loaders import Docx2txtLoader

    docs = Docx2txtLoader(file_path).load()
    return "\n".join(d.page_content for d in docs)
