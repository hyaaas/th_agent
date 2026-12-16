"""LangChain Agent 中间件：工具治理、调用观测和上下文注入。"""
from typing import Callable
import time

from langchain.agents import AgentState
from langchain.agents.middleware import wrap_tool_call, before_model, dynamic_prompt, ModelRequest
from langchain.tools.tool_node import ToolCallRequest
from langchain_core.messages import ToolMessage
from langgraph.runtime import Runtime
from langgraph.types import Command

from app.prompt.templates import SYSTEM_PROMPT, REPORT_PROMPT
from app.context.context_manager import context_manager
from app.observability.tracer import logger, tracer
from app.security.permission import check_permission

TOOL_PERMISSIONS = {
    "get_stock_abnormal": ("stock_abnormal", "query"),
    "get_fund_info": ("fund_info", "query"),
    "generate_abnormal_report_data": ("stock_abnormal", "query"),
    "search_knowledge": ("research_docs", "search"),
}


@wrap_tool_call
def monitor_tool(
    request: ToolCallRequest,
    handler: Callable[[ToolCallRequest], ToolMessage | Command],
) -> ToolMessage | Command:
    tool_name = request.tool_call["name"]
    args = request.tool_call["args"]
    if tool_name in TOOL_PERMISSIONS:
        table, op = TOOL_PERMISSIONS[tool_name]
        user_id = request.runtime.context.get("user_id", "default")
        if not check_permission(user_id, table, op):
            logger.warning("[security] user=%s tool=%s permission denied", user_id, tool_name)
            return ToolMessage(
                content=f"权限校验失败：当前用户无权访问资源 {table}，操作已被拒绝。",
                tool_call_id=request.tool_call["id"],
            )

    # 不记录原始参数，避免把用户输入或业务数据写入普通日志。
    logger.info("[tool] name=%s", tool_name)
    if tool_name == "generate_abnormal_report_data":
        request.runtime.context["report"] = True

    started = time.time()
    try:
        result = handler(request)
        tracer.record_tool_call(tool_name, args, (time.time() - started) * 1000)
        if isinstance(result, ToolMessage):
            limited = context_manager.truncate_tool_output(result.content)
            if limited != result.content:
                logger.warning(
                    "[context] tool output truncated name=%s chars=%s->%s",
                    tool_name, len(str(result.content)), len(str(limited)),
                )
                return result.model_copy(update={"content": limited})
        return result
    except Exception:
        logger.exception("[tool] execution failed name=%s", tool_name)
        raise


@before_model
def log_before_model(state: AgentState, runtime: Runtime):
    logger.info("[before_model] message_count=%s", len(state["messages"]))
    return None


def _content_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(p.get("text", "") for p in content if isinstance(p, dict))
    return ""


def _get_latest_user_query(messages) -> str:
    for message in reversed(messages):
        if getattr(message, "type", "") == "human":
            return _content_text(getattr(message, "content", ""))
    return ""


@dynamic_prompt
def report_prompt_switch(request: ModelRequest):
    runtime_context = request.runtime.context or {}
    is_report = runtime_context.get("report", False)
    base_prompt = REPORT_PROMPT if is_report else SYSTEM_PROMPT
    if is_report:
        logger.info("[dynamic_prompt] report prompt enabled")
    return context_manager.build_system_prompt(
        base_prompt=base_prompt,
        messages=list(request.messages),
        user_id=runtime_context.get("user_id", "default"),
        query=_get_latest_user_query(request.messages),
        runtime_context=runtime_context,
    )
