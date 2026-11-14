"""
LLM 客户端模块
=============
封装 DeepSeek 大模型的创建逻辑，支持两种模式：

1. 真实模式：配置了 DEEPSEEK_API_KEY 时，返回 ChatOpenAI（指向 DeepSeek）
2. Mock 模式：未配置 Key 时，返回 FakeListChatModel（返回预设假回复，不真正调用模型）

这样保证面试演示时，无论有没有 Key 都能跑通完整流程。
"""
from typing import Any, Optional

from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_openai import ChatOpenAI

from app.core.config import config


class FakeToolChatModel(FakeListChatModel):
    """带 bind_tools 能力的 Fake 模型。

    FakeListChatModel 未实现 bind_tools，而 create_agent 要求模型支持
    工具绑定，因此包装一层：bind_tools 直接返回自身。
    注意：Fake 模式下模型不会真正产生 tool_calls，Agent 只会输出预设回复。
    """

    def bind_tools(
        self,
        tools: Any,
        *,
        tool_choice: Optional[Any] = None,
        **kwargs: Any,
    ) -> "FakeToolChatModel":
        return self


def create_chat_model():
    """
    创建聊天模型（DeepSeek）。

    Returns:
        BaseChatModel: 聊天模型实例
    """
    if config.use_mock:
        # ---------- Mock 模式 ----------
        # 说明：FakeListChatModel 按顺序返回 responses 列表里的预设内容。
        # 它不会真正调用 DeepSeek，只用于在没有 Key 时跑通流程。
        # 真实效果需配置 DEEPSEEK_API_KEY 后走下方 ChatOpenAI。
        return FakeToolChatModel(
            responses=[
                "（Mock 模式）您好，我是天弘智能投研助手。"
                "已收到您的请求，配置 DEEPSEEK_API_KEY 后即可获得真实模型回答。"
            ]
        )

    # ---------- 真实模式 ----------
    # DeepSeek 提供 OpenAI 兼容接口，因此用 langchain-openai 的 ChatOpenAI
    return ChatOpenAI(
        model=config.DEEPSEEK_MODEL,        # 模型名：deepseek-chat
        base_url=config.DEEPSEEK_BASE_URL,  # 接口地址：https://api.deepseek.com
        api_key=config.DEEPSEEK_API_KEY,    # API Key
        temperature=0.7,                    # 温度：0.7 兼顾准确性与多样性
        timeout=20,                         # 单次请求超时；配 max_retries=2，最坏重试窗口 ~63s，对齐前端 60s 空闲超时
    )


# 全局共享的模型实例，其他模块直接 import 使用
chat_model = create_chat_model()
