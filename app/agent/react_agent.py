"""
Agent 主类
=========
单 Agent，把项目里所有组件串联进一条完整执行链路。

【执行链路】（execute 方法）
输入 → ①注入防护（命中直接短路拦截：不进模型、不写会话历史）→ ②脱敏 → ③查询重写（按需触发）
     → ④Agent 执行（ReAct 循环，含工具权限校验 + 上下文压缩 + 动态提示词 + 长期记忆注入）
     → ⑤输出脱敏 → 返回

【长期记忆提炼时机】不在每轮对话后提炼（每条消息省 1 次提炼 LLM 调用），
改为"会话结束"时由 API 层 DELETE /api/session 挂 FastAPI BackgroundTasks
对该会话全量历史提炼一次（见 extract_session_memory）；
"每轮 / 每 N 轮"的备选方案见 execute 内注释。

【短期记忆】用 LangGraph 的 checkpointer（InMemorySaver）实现：
- checkpointer 按 thread_id 自动累积每次会话的 messages，多轮历史自动进 prompt
- thread_id = f"{user_id}:{session_id}"，实现"会话级"隔离：
  同一用户不同会话各自累积历史，新会话从头开始（session_id 由后端生成）
- InMemorySaver 是内存版、进程重启即丢；生产换 SqliteSaver/RedisSaver 即可持久化

【长期记忆】两条路径，按 user_id 隔离：
- 写路径：会话结束时从该会话全量历史提炼稳定事实，写入持久化库（Chroma）
- 读路径：每次调模型前，由 @dynamic_prompt 中间件检索该用户相关记忆，
  拼进系统提示词（临时、不写回 state，见 app/agent/middleware.py）

【身份】user_id 由 API 层从 JWT token 解析而来（见 app/core/auth.py），
session_id 由后端生成并校验（见 app/core/session_store.py），
前端不直接伪造这两个标识，防止串号越权。

用 LangChain 1.2 的 create_agent 创建单 Agent：
一个模型 + 一组工具 + 中间件，模型在 ReAct 循环中自主决定调哪些工具。

两个业务场景（通过中间件自动切换）：
1. 投研问答：用户问股票/基金问题 → 查数据 + 检索研报 → 回答
2. 报告生成：用户要异动报告 → 查异动数据 → 用报告模板生成正式报告
"""
import re
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

from langchain.agents import create_agent
from langchain.agents.middleware import (
    HumanInTheLoopMiddleware,
    ModelCallLimitMiddleware,
    ModelFallbackMiddleware,
    ModelRetryMiddleware,
    SummarizationMiddleware,
    ToolCallLimitMiddleware,
    ToolRetryMiddleware,
)
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from openai import APIConnectionError, APITimeoutError, RateLimitError

from app.core.config import config
from app.core.llm_client import chat_model
from app.prompt.templates import SYSTEM_PROMPT, SUMMARY_PROMPT, build_rewrite_prompt
from app.tools.data_tool import get_stock_abnormal, get_fund_info
from app.tools.report_tool import generate_abnormal_report_data
from app.tools.rag_tool import search_knowledge
from app.agent.middleware import (
    monitor_tool,
    log_before_model,
    report_prompt_switch,
)
from app.memory.long_term import long_term_memory
from app.security.guard import detect_injection, detect_output_leak, INJECTION_BLOCK_REPLY
from app.security.mask import mask_sensitive
from app.observability.tracer import logger, tracer


# 长期记忆提炼的后台执行器：单线程串行，避免并发提炼打爆 LLM / 影响主流程。
# 生产可替换为独立异步任务框架（Celery / 消息队列）或 FastAPI BackgroundTasks。
_memory_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="memory-extract")


# ==================== 查询重写的按需触发（降本设计）====================
# 【设计原则】重写的价值在"指代消解"：完整明确的问题（如"帮我生成贵州茅台的
# 异动报告"）重写前后几乎无差别，不值得每条消息都多付一次重写 LLM 调用。
# 大厂更激进的做法：重写只用于"检索 query"（RAG 召回用），主模型靠
# checkpointer 历史自行消解指代；本项目保留重写后的 query 进主链路，但按需触发。
REWRITE_TRIGGERS = re.compile(
    r"(它|他|她|这个|那个|这些|那些|刚才|前面|上面|之前说|上述|以上|接着|继续|然后呢)"
)
REWRITE_MIN_LEN = 10  # 过短残句（如"那现在呢？"）大概率依赖上文，需要补全


def _needs_rewrite(query: str) -> bool:
    """判断是否需要查询重写：含指代词/续聊词，或过短。"""
    if len(query) < REWRITE_MIN_LEN:
        return True
    return bool(REWRITE_TRIGGERS.search(query))


def _to_text(content) -> str:
    """
    把消息 content 归一成 str。

    纯文本模型 content 恒为 str；多模态模型可能是 list（如
    [{"type": "text", "text": "..."}]），此时取其中 text 段拼接，
    避免下游 re.sub / join 对 list 崩溃。
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(p.get("text", "") for p in content if isinstance(p, dict))
    return ""


class ThAgent:
    """天弘智能投研 Agent（单 Agent，串联所有组件）"""

    def __init__(self):
        """
        创建 Agent：模型 + 工具 + 中间件 + checkpointer。

        工具列表：
        - get_stock_abnormal          查询股票异动记录
        - get_fund_info               查询基金/股票基础信息
        - generate_abnormal_report_data  组装异动报告数据
        - search_knowledge            知识库检索（RAG）

        checkpointer：短期记忆的实现，按 thread_id 累积会话消息。
        """
        # 短期记忆：InMemorySaver（内存版 checkpointer，进程重启即丢）
        # 生产环境换成 SqliteSaver / RedisSaver / PostgresSaver 即可持久化（只改这一行）
        self.checkpointer = InMemorySaver()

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
                monitor_tool,             # 工具监控 + 权限校验 + 场景标记
                ToolRetryMiddleware(max_retries=2, on_failure="continue"),  # 工具失败重试（只读工具，安全）
                log_before_model,         # 模型调用前日志
                ModelRetryMiddleware(     # 模型失败重试（只重试网络/超时/限流，不重试 4xx）
                    max_retries=2,
                    retry_on=(APIConnectionError, APITimeoutError, RateLimitError),
                    on_failure="continue",
                ),
                # 模型切换：自己项目暂无第二家模型，回退同一模型占位（配第二个 key 后替换）
                ModelFallbackMiddleware(chat_model),
                report_prompt_switch,     # 动态切换提示词
                # 人工审批：生成正式报告等关键操作，需人工 approve/reject 后才继续
                HumanInTheLoopMiddleware(
                    interrupt_on={"generate_abnormal_report_data": True},
                ),
                # 上下文治理：超 token 阈值自动摘要压缩旧消息（替代滑窗丢弃）
                SummarizationMiddleware(
                    model=chat_model,
                    trigger=("tokens", 4000),   # 累计超 4000 token 触发摘要
                    keep=("messages", 20),      # 摘要后保留最近 20 条不摘要
                    summary_prompt=SUMMARY_PROMPT,
                ),
                ToolCallLimitMiddleware(run_limit=10, exit_behavior="continue"),  # 防死循环：单轮工具调用上限
                ModelCallLimitMiddleware(run_limit=20, exit_behavior="end"),      # 防死循环：单轮模型调用上限
            ],
            checkpointer=self.checkpointer,  # 短期记忆：按 thread_id 累积消息
        )

    # ==================== 私有方法：各组件接入点 ====================

    def _rewrite_query(self, query: str, thread_id: str) -> str:
        """
        ③ 查询重写（查询处理中间层）。

        把口语化、指代不明的 query 改写成独立完整的检索式，提升检索召回质量。
        结合最近几轮对话历史做"指代消解"（把"它""这个"还原成具体对象）。

        【按需触发（降本设计）】完整明确的问题直接透传，只有疑似需要
        指代消解的 query（含指代词/续聊词，或过短残句）才花一次重写 LLM 调用，
        判定逻辑见 _needs_rewrite。

        Args:
            query: 用户原始问题
            thread_id: 会话线程标识（user_id:session_id，用于取该会话的历史）

        Returns:
            str: 重写后的查询
        """
        if config.use_mock:
            # Mock 模式下 LLM 返回假回复，跳过重写（避免 query 被污染）
            return query
        # 【降本关键】明确完整的问题跳过重写，不为无差别的转换付费
        if not _needs_rewrite(query):
            logger.debug(f"[query rewrite] query 完整，跳过重写：{query}")
            return query
        # 真实模式：取最近几轮历史做指代消解，再调 LLM 重写
        history = self._get_recent_history(thread_id)
        prompt = build_rewrite_prompt(query, history)
        rewritten = chat_model.invoke(prompt).content.strip()
        logger.info(f"[query rewrite] {query} -> {rewritten}")
        return rewritten

    def _get_recent_history(self, thread_id: str, max_turns: int = 3) -> str:
        """
        从 checkpointer 取该会话最近几轮对话历史（用于查询重写的指代消解）。

        只取 user/assistant 消息（跳过 tool 消息等噪音），
        拼接成"用户：xxx\n助手：xxx"的文本。

        Args:
            thread_id: 会话线程标识（对应 checkpointer 的 thread_id）
            max_turns: 取最近几轮（每轮约 user + assistant 两条）

        Returns:
            str: 历史文本（无历史或读取失败时返回空串）
        """
        try:
            snapshot = self.agent.get_state({"configurable": {"thread_id": thread_id}})
            messages = snapshot.values.get("messages", [])
        except Exception:
            # 读取失败（如 thread 不存在）时兜底为空，不影响主流程
            return ""
        lines = []
        for m in messages:
            if m.type == "human":
                lines.append(f"用户：{m.content}")
            elif m.type == "ai":
                lines.append(f"助手：{m.content}")
        # 只保留最近 max_turns 轮（约 2*max_turns 条）
        return "\n".join(lines[-2 * max_turns:])

    def _count_history(self, thread_id: str) -> int:
        """
        取 checkpointer 里该会话当前累积的消息数。

        用途：在 invoke 前记录消息数，invoke 后用 result["messages"][prev_count:]
        切出"本轮新增"的消息，避免长期记忆提炼时把整个累积历史都重新提炼一遍
        （token 成本会随轮数膨胀，注入的记忆文本还会被反复再提炼）。

        Args:
            thread_id: 会话线程标识（对应 checkpointer 的 thread_id）

        Returns:
            int: 当前累积消息数（读取失败返回 0）
        """
        try:
            snapshot = self.agent.get_state({"configurable": {"thread_id": thread_id}})
            return len(snapshot.values.get("messages", []))
        except Exception:
            # 读取失败（如 thread 不存在）时按 0 处理
            return 0

    def _calc_total_tokens(self, messages) -> int:
        """
        累加所有 AIMessage 的 usage_metadata，得到整个 Agent run 的真实 token 用量。

        关键：Agent 循环会多次调用 LLM（决策 + 生成），每条 AIMessage 都带一次
        调用的 usage_metadata，所以总 token 是【累加所有 AIMessage】，不是取最后一条。

        Args:
            messages: Agent run 的完整消息列表

        Returns:
            int: 真实 token 总量（无 usage_metadata 时返回 0，调用方需兜底）
        """
        total = 0
        for m in messages:
            um = getattr(m, "usage_metadata", None)
            if um:
                total += um.get("total_tokens", 0)
        return total

    def _extract_long_term_memory(self, messages, user_id: str) -> None:
        """
        ⑥ 长期记忆提炼（写路径，异步 fire-and-forget）。

        从本次会话累积的消息中，调用 LLM 提炼"值得长期记住的用户信息"，
        写入持久化库（Chroma），让长期记忆自动生长，并归属到 user_id。

        【异步化】提炼要调 LLM（毫秒~秒级），若同步执行会拖慢 execute 返回。
        因此这里只在主线程做"拼接文本"这种廉价操作，把真正调 LLM 的提炼
        提交到后台线程池异步执行，不阻塞主流程（fire-and-forget）。
        线程安全：传入后台线程的是拼接后的纯字符串（不可变），不跨线程共享
        消息对象；executor 单线程串行，避免并发打爆 LLM。

        Args:
            messages: 本次会话累积的消息列表（BaseMessage 对象）
            user_id: 用户标识（记忆归属）
        """
        # 主线程只拼文本（廉价），跳过空消息（多模态 content 用 _to_text 归一成 str）
        lines = [l for l in (_to_text(m.content) for m in messages) if l]
        if not lines:
            return
        text = "\n".join(lines)
        # 异步提交：真正调 LLM 的提炼放到后台线程，不阻塞主流程返回
        _memory_executor.submit(long_term_memory.extract_from_history, text, user_id)

    def _preprocess(self, query: str, thread_id: str) -> Optional[str]:
        """
        输入侧预处理：注入检测（命中短路）→ 脱敏 → 重写。

        【注】长期记忆注入不在这里做：它由 @dynamic_prompt 中间件在每次
        调模型前检索并拼进系统提示词（临时、不写回 state），避免把记忆
        拼进 user 消息后随 checkpointer 永久存档。

        Args:
            query: 用户原始问题
            thread_id: 会话线程标识（短期历史，用于查询重写的指代消解）

        Returns:
            Optional[str]: 处理后的查询；检测到注入攻击时返回 None（调用方应短路返回）
        """
        if detect_injection(query):                        # ① 注入防护：命中直接终止
            logger.warning("[security] 检测到提示词注入，已短路拦截")
            return None
        query = mask_sensitive(query)                     # ② 脱敏
        query = self._rewrite_query(query, thread_id)     # ③ 查询重写（含指代消解，用会话历史）
        return query

    def _postprocess(self, answer: str) -> str:
        """
        输出侧处理：脱敏 + 输出防护。

        Args:
            answer: Agent 原始回答

        Returns:
            str: 处理后的回答
        """
        answer = mask_sensitive(answer)               # ⑦ 输出脱敏
        if detect_output_leak(answer):                # 输出防护：检测系统提示词泄露
            logger.warning("[security] 检测到输出泄露系统提示词，已拦截")
            answer = "[检测到敏感内容泄露，已拦截]"
        return answer

    # ==================== 对外接口 ====================

    def extract_session_memory(self, user_id: str, session_id: str) -> None:
        """
        会话结束时的长期记忆提炼（写路径入口，全量提炼）。

        从 checkpointer 取该会话（thread_id = user_id:session_id）的完整历史，
        一次性提交后台提炼。每轮对话不再触发任何提炼 LLM 调用，
        只在会话结束时按"会话"计费一次，且全量上下文在手、提炼质量更高。

        由 API 层 DELETE /api/session 用 FastAPI BackgroundTasks 调起：
        响应先返回、提炼在响应之后执行，不阻塞"结束会话"接口；
        内部再经 _memory_executor 单线程串行，避免并发提炼打爆 LLM。

        Args:
            user_id: 用户标识（记忆归属这个用户）
            session_id: 会话标识（thread_id = user_id:session_id）
        """
        thread_id = f"{user_id}:{session_id}"
        try:
            snapshot = self.agent.get_state({"configurable": {"thread_id": thread_id}})
            messages = snapshot.values.get("messages", [])
        except Exception:
            logger.warning(f"[long term memory] 读取会话历史失败：{thread_id}")
            return
        if not messages:
            return
        logger.info(f"[long term memory] 会话结束，开始全量提炼（{len(messages)} 条消息）")
        self._extract_long_term_memory(messages, user_id)

    def execute(self, query: str, user_id: str = "default", session_id: str = "default") -> dict:
        """
        同步执行（非流式）。

        走完整链路：预处理 → Agent 执行 → 长期记忆提炼 → 后处理。
        命中人工审批时（中间件 interrupt() 暂停），返回 pending_approval 而非最终回答。

        Args:
            query: 用户问题
            user_id: 用户标识（长期记忆隔离维度）
            session_id: 会话标识（短期记忆隔离维度，thread_id = user_id:session_id）

        Returns:
            dict: 两种形态
                {"status": "done", "answer": str}                      正常完成
                {"status": "pending_approval", "interrupts": [...]}    命中人工审批，已暂停
        """
        # 组合会话线程标识：user_id + session_id，实现"会话级"短期记忆隔离
        # （同一用户不同会话各自累积历史，新会话从头开始）
        thread_id = f"{user_id}:{session_id}"

        # 输入侧预处理（检测到注入攻击时短路返回：不进模型、不写入会话历史）
        query = self._preprocess(query, thread_id)
        if query is None:
            return {"status": "done", "answer": INJECTION_BLOCK_REPLY}

        # 记录本轮开始前的消息数（"只提炼本轮增量"的备选方案 A/B 会用到，现行方案不需要）
        # prev_count = self._count_history(thread_id)

        # ⑤ Agent 执行（计时用于可观测）
        # 关键：只传"当前一条新消息"，checkpointer 按 thread_id 自动拼上历史
        start = time.time()
        result = self.agent.invoke(
            {"messages": [{"role": "user", "content": query}]},
            context={"report": False, "user_id": user_id},                           # 运行时上下文（中间件用）
            config={"configurable": {"thread_id": thread_id}},   # thread_id 累积短期记忆
        )
        duration_ms = (time.time() - start) * 1000

        # 人工审批：中间件 interrupt() 暂停了图，invoke 返回带 __interrupt__ 的状态。
        # 此时 messages 最后一条是"要调工具的决策"（不是最终回答），不能当回答返回。
        if "__interrupt__" in result:
            interrupts = [i.value for i in result["__interrupt__"]]
            logger.info("[hitl] Agent 命中人工审批，暂停待决策")
            return {"status": "pending_approval", "interrupts": interrupts}

        # 取最后一条消息作为最终回答
        answer = _to_text(result["messages"][-1].content)

        # 可观测：记录 LLM 调用（真实 token 用量；mock 模式无 usage_metadata 时回退字符数估算）
        tokens = self._calc_total_tokens(result["messages"]) or (len(query) + len(answer))
        tracer.record_llm_call(tokens=tokens, duration_ms=duration_ms)

        # ==================== 长期记忆提炼（写路径）====================
        # 【现行方案：会话结束提炼】每轮对话不提炼，改为会话结束时由 API 层
        # DELETE /api/session 挂 FastAPI BackgroundTasks 对该会话全量历史跑一次提炼
        # （见 extract_session_memory）。优点：每条消息省 1 次提炼 LLM 调用，
        # 费用按"会话"而非"消息"计，且全量上下文在手，提炼质量更高。
        #
        # 【备选方案A：每轮提炼】已停用——恢复时需同时取消 prev_count 赋值的注释
        # self._extract_long_term_memory(result["messages"][prev_count:], user_id)
        #
        # 【备选方案B：每 N 轮提炼】长会话防止遗漏——恢复时同样需先恢复 prev_count：
        # if prev_count >= 10 and prev_count % 10 == 0:  # 每约 5 轮（10 条消息）提炼一次
        #     self._extract_long_term_memory(result["messages"][prev_count:], user_id)

        # 输出侧处理
        return {"status": "done", "answer": self._postprocess(answer)}

    def resume(self, user_id: str, session_id: str, decisions: list) -> dict:
        """
        人工审批后恢复执行（续跑被 interrupt() 暂停的 Agent）。

        用 Command(resume=...) 把审批结果传回给 HumanInTheLoopMiddleware 的
        interrupt()，中间件据此路由：approve 继续执行工具、reject 注入拒绝理由
        让模型向用户解释。恢复需带同一个 thread_id（checkpointer 里存着暂停态）。

        Args:
            user_id: 用户标识
            session_id: 会话标识
            decisions: 审批结果列表，形如 [{"type": "approve"}] 或
                       [{"type": "reject", "message": "..."}]

        Returns:
            dict: 同 execute 的返回（done / 可能再次 pending_approval）
        """
        thread_id = f"{user_id}:{session_id}"

        result = self.agent.invoke(
            Command(resume={"decisions": decisions}),
            context={"report": False, "user_id": user_id},
            config={"configurable": {"thread_id": thread_id}},
        )

        # 理论上一次审批就够，但保留防御：若又命中其它待审批工具，再次返回 pending
        if "__interrupt__" in result:
            interrupts = [i.value for i in result["__interrupt__"]]
            logger.info("[hitl] 恢复后再次命中人工审批，继续等待决策")
            return {"status": "pending_approval", "interrupts": interrupts}

        answer = _to_text(result["messages"][-1].content)
        return {"status": "done", "answer": self._postprocess(answer)}

    def execute_stream(self, query: str, user_id: str = "default", session_id: str = "default"):
        """
        流式执行，逐 token 返回模型生成内容（前端打字机效果）。

        同样按 thread_id=user_id:session_id 做会话级短期记忆隔离。

        Args:
            query: 用户问题
            user_id: 用户标识（长期记忆隔离维度）
            session_id: 会话标识（短期记忆隔离维度）

        Yields:
            str: 模型生成的回答增量（不含工具原始输出）
        """
        # 组合会话线程标识（与 execute 一致）
        thread_id = f"{user_id}:{session_id}"

        # 输入侧预处理（检测到注入攻击时短路返回，与 execute 一致）
        query = self._preprocess(query, thread_id)
        if query is None:
            yield INJECTION_BLOCK_REPLY
            return

        # stream_mode="messages"：逐 token 增量返回模型生成内容。
        # 对比旧版 "values"（返回每步完整状态）——那会把工具节点的 ToolMessage
        # 原始输出也 yield 给用户。messages 模式只推模型 token，但仍需过滤
        # 掉带 tool_calls 的 AIMessage（那是"决定调工具"，内容为空、不是给人看的话）。
        for chunk in self.agent.stream(
            {"messages": [{"role": "user", "content": query}]},
            stream_mode="messages",
            context={"report": False, "user_id": user_id},                           # 运行时上下文
            config={"configurable": {"thread_id": thread_id}},   # thread_id 累积短期记忆
        ):
            # messages 模式产出 (message_chunk, metadata) 元组，取第一个元素
            msg = chunk[0] if isinstance(chunk, tuple) else chunk
            if isinstance(msg, AIMessage) and not msg.tool_calls:
                delta = msg.content if isinstance(msg.content, str) else ""
                if delta:
                    yield delta


# 全局 Agent 实例（供 API 层和前端使用）
agent = ThAgent()


if __name__ == "__main__":
    # 简单命令行测试（多轮对话演示短期记忆累积）
    print("=== 天弘智能投研 Agent 测试 ===")
    print("第一轮：帮我生成贵州茅台的异动报告\n")
    for chunk in agent.execute_stream("帮我生成贵州茅台的异动报告", user_id="test-user"):
        print(chunk, end="", flush=True)
    print("\n\n第二轮：它现在是什么情况？（同一 user，验证短期记忆）\n")
    for chunk in agent.execute_stream("它现在是什么情况？", user_id="test-user"):
        print(chunk, end="", flush=True)
