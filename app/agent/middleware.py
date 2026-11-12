"""
Agent 中间件模块
==============
LangChain 1.2 的中间件系统，在 Agent 执行过程中插入自定义逻辑。

三种自定义中间件（都是 LangChain 1.2 官方提供的钩子）：
1. @wrap_tool_call   包装工具调用（监控 + 权限校验 + 场景标记）
2. @before_model     模型调用前钩子（日志）
3. @dynamic_prompt   动态构建系统提示词（场景切换 + 长期记忆注入）

【上下文治理】已改用官方 SummarizationMiddleware（在 react_agent.py 注册），
超 token 阈值自动摘要压缩旧消息，替代原来的"滑窗丢弃"。

【场景切换的核心机制】
- 当 Agent 调用"报告生成"工具时，@wrap_tool_call 在 runtime.context 里打标记
- 下一次调用模型前，@dynamic_prompt 读到标记，切换成"报告提示词"
这样实现了"同一个 Agent，自动区分问答场景和报告生成场景"。

【数据级权限】@wrap_tool_call 从 runtime.context 读 user_id，做数据级权限校验
（见 app/security/permission.py 的 USER_PERMISSIONS），真实项目查 RBAC 配置表。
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
from app.memory.long_term import long_term_memory
from app.observability.tracer import logger, tracer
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

    # ----- 安全：数据级权限校验（按 user_id 隔离） -----
    if tool_name in TOOL_PERMISSIONS:
        table, op = TOOL_PERMISSIONS[tool_name]
        # 从 runtime.context 取当前用户，做数据级权限判断（真实项目查 RBAC 配置表）
        user_id = request.runtime.context.get("user_id", "default")
        if not check_permission(user_id, table, op):
            logger.error(f"[security] 用户 {user_id} 调用工具 {tool_name} 权限校验失败，拒绝执行")
            # 不 raise（会冒泡导致整个 run 崩掉、HTTP 500），
            # 而是返回 ToolMessage 把"被拒绝"告诉模型，让模型改写（换工具/换参数）
            return ToolMessage(
                content=f"权限校验失败：当前用户无权访问资源 {table}，操作已被拒绝。请改用其他方式。",
                tool_call_id=request.tool_call["id"],
            )

    logger.info(f"[tool monitor] 执行工具：{tool_name}")
    logger.info(f"[tool monitor] 传入参数：{args}")

    # 检测报告生成场景：调用报告工具时打标记
    if tool_name == "generate_abnormal_report_data":
        request.runtime.context["report"] = True

    start = time.time()
    try:
        result = handler(request)
        # ----- 可观测：记录工具调用耗时 -----
        tracer.record_tool_call(tool_name, args, (time.time() - start) * 1000)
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


def _get_latest_user_query(messages) -> str:
    """
    从消息列表里取最近一条用户消息，作为长期记忆检索的 query。

    Agent 循环中模型会被多次调用，request.messages 里最后一条可能是
    ToolMessage / AIMessage，所以从后往前找 HumanMessage，保证检索用的
    是"用户本轮真正说的话"，而不是工具输出或模型回答。
    """
    for m in reversed(messages):
        if getattr(m, "type", "") == "human":
            content = getattr(m, "content", "")
            return content if isinstance(content, str) else ""
    return ""


@dynamic_prompt
def report_prompt_switch(request: ModelRequest):
    """
    动态构建系统提示词：场景切换 + 长期记忆注入。

    每次调用模型前执行，做两件事：
    1. 场景切换：根据 runtime.context 的 report 标记，选"报告提示词"或"问答提示词"
    2. 长期记忆注入：按 user_id 检索与当前 query 相关的长期记忆，拼进系统提示词

    【为什么放这里，而不是拼进 user 消息】
    dynamic_prompt 返回的是"系统提示词"，由 wrap_model_call 用
    request.override(system_message=...) 注入——它只作用于本次模型调用，
    不属于 state["messages"]，因此 checkpointer 不会持久化它。
    若把记忆拼进 user 消息（旧做法），那条"记忆 + 用户问题"会被 checkpointer
    永久存档，导致：历史里每轮躺一份重复记忆、记忆过期后新旧矛盾并存、
    会话结束全量提炼时又把注入的记忆当对话内容再提炼一遍。
    """
    # 1. 场景切换
    is_report = request.runtime.context.get("report", False)
    base_prompt = REPORT_PROMPT if is_report else SYSTEM_PROMPT
    if is_report:
        logger.info("[dynamic_prompt] 切换到报告生成提示词")

    # 2. 长期记忆注入：取当前 user 最近一条消息作为检索 query
    user_id = request.runtime.context.get("user_id", "default")
    query = _get_latest_user_query(request.messages)
    memory_ctx = long_term_memory.build_memory_context(query, user_id) if query else ""

    if memory_ctx:
        logger.info("[dynamic_prompt] 已注入用户长期记忆到系统提示词")
        return f"{base_prompt}\n\n{memory_ctx}"
    return base_prompt
