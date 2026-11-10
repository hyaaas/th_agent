"""
Agent 路由
========
FastAPI 路由，对外暴露 Agent 的 HTTP 接口。

接口：
- POST /api/chat     非流式问答（走完整组件链路）
- GET  /api/trace    查看可观测 trace 汇总
- GET  /api/memory   查看记忆（短期 + 长期）

前端 Streamlit 通过 HTTP 调用这里，实现前后端分离。
"""
from fastapi import APIRouter
from pydantic import BaseModel

from app.agent.react_agent import agent
from app.observability.tracer import get_trace_summary
from app.memory.short_term import short_term_memory
from app.memory.long_term import long_term_memory

router = APIRouter(prefix="/api", tags=["agent"])


class ChatRequest(BaseModel):
    """聊天请求体"""
    query: str  # 用户问题


class ChatResponse(BaseModel):
    """聊天响应体"""
    answer: str  # 回答内容


@router.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    """
    非流式问答接口。

    内部走完整链路：安全 → 查询重写 → 记忆 → 上下文 → Agent → 后处理。

    Args:
        request: 聊天请求（含 query）

    Returns:
        ChatResponse: 回答内容
    """
    answer = agent.execute(request.query)
    return ChatResponse(answer=answer)


@router.get("/trace")
def trace():
    """
    查看可观测 trace 汇总。

    展示本次运行过程中的：工具调用次数、LLM 调用次数、总 token 数，
    证明"可观测性"组件在真实记录 Agent 的执行过程。
    """
    return get_trace_summary()


@router.get("/memory")
def memory():
    """
    查看记忆（短期 + 长期）。

    短期记忆：当前会话的消息历史（in-memory）。
    长期记忆：跨会话的用户画像（本项目内存模拟）。
    证明"记忆"组件在真实记录和检索。
    """
    return {
        "short_term": short_term_memory.get_all(),
        "long_term": long_term_memory.get_all(),
    }
