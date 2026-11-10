"""
可观测模块
========
Agent 的可观测性：trace（链路追踪）、日志、token 用量统计。

【为什么 Agent 尤其需要可观测】
Agent 是非确定性的（同一问题可能走不同路径），
所以比普通服务更需要追踪"它到底做了什么、调了什么工具、花了多少 token"。

【真实项目】用 LangSmith / Langfuse / Phoenix 等平台。
【本项目】用 logging + 内存 trace 记录，演示可观测性的核心思路。
"""
import logging
import time
from typing import List, Dict

# 配置日志
logger = logging.getLogger("th_agent")

# 内存 trace 记录（真实项目：上报到 LangSmith/Langfuse）
trace_records: List[Dict] = []


def record_tool_call(tool_name: str, args, duration_ms: float) -> None:
    """
    记录一次工具调用（trace）。

    Args:
        tool_name: 工具名
        args: 工具入参
        duration_ms: 耗时（毫秒）
    """
    record = {
        "tool": tool_name,
        "args": args,
        "duration_ms": round(duration_ms, 2),
    }
    trace_records.append(record)
    logger.info(f"[trace] 工具调用：{tool_name} 耗时 {duration_ms:.2f}ms")


def record_llm_call(tokens: int, duration_ms: float) -> None:
    """
    记录一次 LLM 调用。

    Args:
        tokens: 消耗的 token 数
        duration_ms: 耗时（毫秒）
    """
    record = {"type": "llm", "tokens": tokens, "duration_ms": round(duration_ms, 2)}
    trace_records.append(record)
    logger.info(f"[trace] LLM 调用：{tokens} tokens 耗时 {duration_ms:.2f}ms")


def get_trace_summary() -> Dict:
    """
    获取 trace 汇总（工具调用次数、LLM 调用次数、总 token 等）。

    Returns:
        Dict: 汇总统计
    """
    tool_calls = [r for r in trace_records if "tool" in r]
    llm_calls = [r for r in trace_records if r.get("type") == "llm"]
    total_tokens = sum(r.get("tokens", 0) for r in llm_calls)
    return {
        "tool_call_count": len(tool_calls),
        "llm_call_count": len(llm_calls),
        "total_tokens": total_tokens,
    }
