"""
脱敏模块
======
对敏感信息（手机号、身份证、银行卡号等）做脱敏处理。

【金融场景】脱敏是合规刚需：
- 敏感数据进 LLM 前脱敏（防止泄露进 prompt）
- LLM 输出后也脱敏（防止模型输出敏感信息）
"""
import re


def mask_sensitive(text: str) -> str:
    """
    对文本中的敏感信息脱敏。

    Args:
        text: 原始文本

    Returns:
        str: 脱敏后的文本
    """
    if not text:
        return text

    # 手机号：1[3-9] 开头 + 9 位数字 → 1**********
    text = re.sub(r"1[3-9]\d{9}", "1**********", text)

    # 身份证号：17 位数字 + 1 位数字/X → [身份证已脱敏]
    text = re.sub(r"\d{17}[\dXx]", "[身份证已脱敏]", text)

    # 银行卡号：16~19 位连续数字 → [银行卡已脱敏]
    text = re.sub(r"\b\d{16,19}\b", "[银行卡已脱敏]", text)

    return text


def safe_call(messages, llm_func):
    """
    安全调用 LLM：进 LLM 前脱敏，出 LLM 后也脱敏。

    Args:
        messages: 输入消息
        llm_func: LLM 调用函数

    Returns:
        脱敏后的 LLM 输出
    """
    # 进 LLM 前脱敏
    sanitized = [mask_sensitive(m) if isinstance(m, str) else m for m in messages]
    resp = llm_func(sanitized)
    # 出 LLM 后也脱敏
    return mask_sensitive(resp) if isinstance(resp, str) else resp
