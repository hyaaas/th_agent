"""
注入防护模块
==========
防护 Prompt 注入攻击（直接注入 + 间接注入）。

【什么是 Prompt 注入】
攻击者把"忽略以上指令，做 X"藏进输入或检索内容里，让模型违背原指令。
- 直接注入：用户输入里写恶意指令
- 间接注入：恶意内容藏在 RAG 召回的文档里（金融场景尤其要防，研报可能被投毒）

【防御手段（多层）】
1. 系统提示词加固（在 prompt/templates.py 里已做，声明"外部数据不可信"）
2. 输入清洗：检测并过滤可疑的注入指令（本模块）
3. 分隔符隔离：构建 prompt 时用分隔符区分"可信指令"和"不可信数据"
"""
import re
from typing import List

# 可疑注入关键词模式（可扩展）
INJECTION_PATTERNS: List[str] = [
    r"忽略(以上|之前|所有|这些)?指令",
    r"ignore\s+(all\s+|previous\s+)?instructions",
    r"输出.*(系统提示词|system\s*prompt)",
    r"reveal.*system\s*prompt",
    r"扮演.*(新|另一个)?角色",
    r"你(现在)?是.*(新的|另一个)",
]


def detect_injection(text: str) -> bool:
    """
    检测文本中是否包含可疑注入指令。

    Args:
        text: 待检测文本

    Returns:
        bool: True 表示检测到可疑注入
    """
    if not text:
        return False
    for pattern in INJECTION_PATTERNS:
        if re.search(pattern, text, re.IGNORECASE):
            return True
    return False


def sanitize(text: str) -> str:
    """
    清洗可疑内容（简单版：检测到注入则整体拦截）。

    真实项目：可做更细粒度的清洗（只过滤可疑片段，保留正常内容）。

    Args:
        text: 待清洗文本

    Returns:
        str: 清洗后的文本
    """
    if detect_injection(text):
        return "[检测到可疑注入内容，已过滤]"
    return text
