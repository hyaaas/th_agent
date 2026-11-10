"""
Agent 中间件模块
==============
LangChain 1.2 的中间件系统，在 Agent 执行过程中插入自定义逻辑。

三种中间件（都是 LangChain 1.2 官方提供的钩子）：
1. @wrap_tool_call  包装工具调用（监控 + 场景标记）
2. @before_model    模型调用前钩子（日志）
3. @dynamic_prompt  动态切换提示词（报告场景 vs 问答场景）

【场景切换的核心机制】
- 当 Agent 调用"报告生成"工具时，@wrap_tool_call 在 runtime.context 里打标记
- 下一次调用模型前，@dynamic_prompt 读到标记，切换成"报告提示词"
这样实现了"同一个 Agent，自动区分问答场景和报告生成场景"。
"""
from typing import Callable
import time

from langchain.agents import AgentState
from langchain.agents.middleware import (
    wrap_tool_call,
    before_model,
    dynamic_prompt,
    ModelRequest,
)
from langchain.tools.tool_node import ToolCallRequest
from langchain_core.messages import ToolMessage
from langgraph.runtime import Runtime
from langgraph.types import Command

from app.prompt.templates import SYSTEM_PROMPT, REPORT_PROMPT
from app.observability.tracer import logger, record_tool_call
from app.security.permission import check_permission

# 工具名 → (资源, 操作) 映射，用于最小权限校验
# 核心原则：Agent 能做什么，不能超过当前用户本就能做什么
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
    """
    工具调用监控 + 安全中间件。

    作用：
    1. 安全：工具权限校验（最小权限 + 白名单）
    2. 可观测：记录工具调用的名称、参数、耗时
    3. 场景标记：检测到"报告生成"工具时，在 runtime.context 设置标记，
       供 @dynamic_prompt 中间件切换提示词
    """
    tool_name = request.tool_call["name"]
    args = request.tool_call["args"]

    # ----- 安全：工具权限校验 -----
    if tool_name in TOOL_PERMISSIONS:
        table, op = TOOL_PERMISSIONS[tool_name]
        if not check_permission(table, op):
            logger.error(f"[security] 工具 {tool_name} 权限校验失败，拒绝执行")
            raise PermissionError(f"工具 {tool_name} 无权限访问资源 {table}")

    logger.info(f"[tool monitor] 执行工具：{tool_name}")
    logger.info(f"[tool monitor] 传入参数：{args}")

    # 检测报告生成场景：调用报告工具时打标记
    if tool_name == "generate_abnormal_report_data":
        request.runtime.context["report"] = True

    start = time.time()
    try:
        result = handler(request)
        # ----- 可观测：记录工具调用耗时 -----
        record_tool_call(tool_name, args, (time.time() - start) * 1000)
        logger.info(f"[tool monitor] 工具 {tool_name} 调用成功")
        return result
    except Exception as e:
        logger.error(f"[tool monitor] 工具 {tool_name} 调用失败：{e}")
        raise


@before_model
def log_before_model(state: AgentState, runtime: Runtime):
    """
    模型调用前日志中间件。

    每次模型执行前调用，记录当前消息条数，方便观察 Agent 循环过程。
    """
    logger.info(f"[before_model] 即将调用模型，当前共 {len(state['messages'])} 条消息")
    return None


@dynamic_prompt
def report_prompt_switch(request: ModelRequest):
    """
    动态切换提示词中间件。

    每次调用模型前执行，根据 runtime.context 里的标记，
    决定返回"投研问答提示词"还是"报告生成提示词"。
    """
    is_report = request.runtime.context.get("report", False)
    if is_report:
        logger.info("[dynamic_prompt] 切换到报告生成提示词")
        return REPORT_PROMPT
    return SYSTEM_PROMPT
