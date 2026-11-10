"""
Agent 主类
=========
单 Agent，把项目里所有组件串联进一条完整执行链路。

【执行链路】（execute 方法）
输入 → ①注入防护 → ②脱敏 → ③查询重写 → ④长期记忆检索注入
     → ⑤短期记忆记录 → ⑥上下文预算检查 → ⑦Agent 执行（ReAct 循环）
     → ⑧输出脱敏 → ⑨短期记忆记录 → ⑩可观测记录 → 返回

用 LangChain 1.2 的 create_agent 创建单 Agent：
一个模型 + 一组工具 + 中间件，模型在 ReAct 循环中自主决定调哪些工具。

两个业务场景（通过中间件自动切换）：
1. 投研问答：用户问股票/基金问题 → 查数据 + 检索研报 → 回答
2. 报告生成：用户要异动报告 → 查异动数据 → 用报告模板生成正式报告
"""
import time

from langchain.agents import create_agent

from app.core.config import config
from app.core.llm_client import chat_model
from app.prompt.templates import SYSTEM_PROMPT, build_rewrite_prompt
from app.tools.data_tool import get_stock_abnormal, get_fund_info
from app.tools.report_tool import generate_abnormal_report_data
from app.tools.rag_tool import search_knowledge
from app.agent.middleware import monitor_tool, log_before_model, report_prompt_switch
from app.memory.short_term import short_term_memory
from app.memory.long_term import long_term_memory
from app.context.context_manager import context_manager
from app.security.guard import sanitize
from app.security.mask import mask_sensitive
from app.observability.tracer import logger, record_llm_call


class ThAgent:
    """天弘智能投研 Agent（单 Agent，串联所有组件）"""

    def __init__(self):
        """
        创建 Agent：模型 + 工具 + 中间件。

        工具列表：
        - get_stock_abnormal          查询股票异动记录
        - get_fund_info               查询基金/股票基础信息
        - generate_abnormal_report_data  组装异动报告数据
        - search_knowledge            知识库检索（RAG）
        """
        self.agent = create_agent(
            model=chat_model,                       # DeepSeek（可 mock）
            system_prompt=SYSTEM_PROMPT,            # 系统提示词
            tools=[
                get_stock_abnormal,
                get_fund_info,
                generate_abnormal_report_data,
                search_knowledge,
            ],
            middleware=[
                monitor_tool,          # 工具监控 + 场景标记
                log_before_model,      # 模型调用前日志
                report_prompt_switch,  # 动态切换提示词
            ],
        )

    # ==================== 私有方法：各组件接入点 ====================

    def _rewrite_query(self, query: str) -> str:
        """
        ③ 查询重写（查询处理中间层）。

        把口语化、指代不明的 query 改写成独立完整的检索式，提升检索召回质量。

        Args:
            query: 用户原始问题

        Returns:
            str: 重写后的查询
        """
        if config.use_mock:
            # Mock 模式下 LLM 返回假回复，跳过重写（避免 query 被污染）
            return query
        # 真实模式：构造重写提示词，调 LLM 重写
        prompt = build_rewrite_prompt(query)
        rewritten = chat_model.invoke(prompt).content.strip()
        logger.info(f"[query rewrite] {query} -> {rewritten}")
        return rewritten

    def _inject_long_term_memory(self, query: str) -> str:
        """
        ④ 长期记忆检索注入（读取路径）。

        检索与当前 query 相关的长期记忆（用户画像/偏好），拼到 query 前面，
        让模型了解用户背景。

        Args:
            query: 当前查询

        Returns:
            str: 注入记忆后的查询
        """
        memory_ctx = long_term_memory.build_memory_context(query)
        if memory_ctx:
            logger.info("[long term memory] 检索到相关记忆，已注入上下文")
            return f"{memory_ctx}\n\n用户问题：{query}"
        return query

    def _check_context_budget(self) -> None:
        """
        ⑥ 上下文工程：预算检查。

        检查短期记忆是否超出预算，超出则告警（并裁剪）。
        真实项目：这里会重置 Agent 状态 + 用摘要继续，本项目做裁剪告警。

        Returns:
            None
        """
        history = short_term_memory.get_all()
        trimmed = context_manager.trim_history(history)
        if len(trimmed) < len(history):
            logger.warning(
                f"[context] 历史 {len(history)} 条超出预算，裁剪至最近 {len(trimmed)} 条"
            )

    def _preprocess(self, query: str) -> str:
        """
        输入侧预处理：安全 → 重写 → 长期记忆 → 短期记忆 → 上下文检查。

        Args:
            query: 用户原始问题

        Returns:
            str: 处理后的查询
        """
        query = sanitize(query)                       # ① 注入防护
        query = mask_sensitive(query)                 # ② 脱敏
        query = self._rewrite_query(query)            # ③ 查询重写
        query = self._inject_long_term_memory(query)  # ④ 长期记忆注入
        short_term_memory.add("user", query)          # ⑤ 短期记忆记录
        self._check_context_budget()                  # ⑥ 上下文预算检查
        return query

    def _postprocess(self, answer: str) -> str:
        """
        输出侧处理：脱敏 + 短期记忆记录。

        Args:
            answer: Agent 原始回答

        Returns:
            str: 处理后的回答
        """
        answer = mask_sensitive(answer)               # ⑧ 输出脱敏
        short_term_memory.add("assistant", answer)    # ⑨ 短期记忆记录
        return answer

    # ==================== 对外接口 ====================

    def execute(self, query: str) -> str:
        """
        同步执行，返回最终回答（非流式）。

        走完整链路：预处理 → Agent 执行 → 后处理。

        Args:
            query: 用户问题

        Returns:
            str: Agent 的最终回答
        """
        # 输入侧预处理
        query = self._preprocess(query)

        # ⑦ Agent 执行（计时用于可观测）
        start = time.time()
        result = self.agent.invoke(
            {"messages": [{"role": "user", "content": query}]},
            context={"report": False},
        )
        duration_ms = (time.time() - start) * 1000

        # 取最后一条消息作为最终回答
        answer = result["messages"][-1].content

        # ⑩ 可观测：记录 LLM 调用（token 粗略估算 + 耗时）
        record_llm_call(tokens=len(query) + len(answer), duration_ms=duration_ms)

        # 输出侧处理
        return self._postprocess(answer)

    def execute_stream(self, query: str):
        """
        流式执行，逐段返回（适合前端打字机效果）。

        输入侧走完整预处理；输出侧流式返回（脱敏与记忆记录在非流式 execute 中已完整演示）。

        Args:
            query: 用户问题

        Yields:
            str: 回答内容片段
        """
        # 输入侧预处理（与 execute 一致）
        query = self._preprocess(query)

        # stream_mode="values"：每次状态更新时返回完整状态
        for chunk in self.agent.stream(
            {"messages": [{"role": "user", "content": query}]},
            stream_mode="values",
            context={"report": False},
        ):
            latest = chunk["messages"][-1]
            if latest.content:
                yield latest.content.strip() + "\n"


# 全局 Agent 实例（供 API 层和前端使用）
agent = ThAgent()


if __name__ == "__main__":
    # 简单命令行测试
    print("=== 天弘智能投研 Agent 测试 ===")
    print("问题：帮我生成贵州茅台的异动报告\n")
    for chunk in agent.execute_stream("帮我生成贵州茅台的异动报告"):
        print(chunk, end="", flush=True)
