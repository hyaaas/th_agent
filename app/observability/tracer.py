"""
可观测模块
=========
基于 OpenTelemetry + LangSmith 的可观测，通过"抽象 + 工厂 + 配置开关"实现。

【设计模式】门面 + 依赖倒置
- Tracer 抽象接口：record_tool_call / record_llm_call / get_summary
- NoopTracer：不上报（开关关闭，空实现，仅本地 debug 日志）
- LangSmithTracer：真实上报（延迟 import langsmith，未安装则降级日志）

外部代码只 import 全局 tracer 实例，调 tracer.record_xxx(...)，
完全不感知"是否上报"——开关判断只在 create_tracer 工厂里出现一次，
埋点代码里没有任何 if-else。

【为什么这样设计】
1. 埋点调用点（中间件/Agent）零 if-else，开关收敛到工厂一处
2. 不装 langsmith 也能跑（默认 NoopTracer 零依赖）
3. 将来换后端（Langfuse 等）加一个类即可，外部代码零改动

【真实项目】用 OpenTelemetry 埋点 + LangSmith/Langfuse 平台存储展示，
Agent 主流程只负责"产生 trace 数据"，数据链路是剥离的（异步上报）。
"""
import logging
from abc import ABC, abstractmethod
from typing import Any, Dict

from app.core.config import config

# 全局日志（供其他模块复用）
logger = logging.getLogger("th_agent")


class Tracer(ABC):
    """可观测抽象接口：定义埋点的统一方法"""

    @abstractmethod
    def record_tool_call(self, tool_name: str, args: Any, duration_ms: float) -> None:
        """记录一次工具调用"""

    @abstractmethod
    def record_llm_call(self, tokens: int, duration_ms: float) -> None:
        """记录一次 LLM 调用"""

    @abstractmethod
    def get_summary(self) -> Dict:
        """获取 trace 汇总（供 /api/trace 展示）"""


class NoopTracer(Tracer):
    """
    不上报实现（开关关闭时的默认值）。

    方法为空实现，仅打印 debug 日志；不存任何 trace 数据，
    零依赖、零开销、也不会出现"全局单例串数据"。
    """

    def record_tool_call(self, tool_name: str, args: Any, duration_ms: float) -> None:
        # 空实现：不存储、不上报，仅 debug 日志便于本地调试
        logger.debug(f"[tracer] 工具调用（未上报）: {tool_name} {duration_ms:.2f}ms")

    def record_llm_call(self, tokens: int, duration_ms: float) -> None:
        # 空实现：不存储、不上报
        logger.debug(f"[tracer] LLM 调用（未上报）: {tokens} tokens {duration_ms:.2f}ms")

    def get_summary(self) -> Dict:
        # 未开启上报，本地无 trace 数据
        return {"tracing": "disabled"}


class LangSmithTracer(Tracer):
    """
    真实上报实现（开关打开时启用，本项目默认不用）。

    延迟 import langsmith：只有实例化本类时才加载依赖，
    未安装则降级为本地日志（不崩溃）。
    """

    def __init__(self):
        # 延迟 import + try-except：没装 langsmith 就降级
        self._client = self._init_client()

    def _init_client(self):
        """初始化 LangSmith 客户端；未安装则返回 None 降级"""
        try:
            from langsmith import Client
            return Client()
        except ImportError:
            logger.warning("[tracer] langsmith 未安装，降级为本地日志")
            return None

    def record_tool_call(self, tool_name: str, args: Any, duration_ms: float) -> None:
        # 真实上报：创建 run/span 上报到 LangSmith（此处为示意）
        if self._client:
            logger.info(f"[tracer] 工具调用上报 LangSmith: {tool_name}")
            # 真实实现：self._client.create_run(...) 或 OpenTelemetry span
        else:
            logger.debug(f"[tracer] 工具调用（降级日志）: {tool_name}")

    def record_llm_call(self, tokens: int, duration_ms: float) -> None:
        if self._client:
            logger.info(f"[tracer] LLM 调用上报 LangSmith: {tokens} tokens")
        else:
            logger.debug(f"[tracer] LLM 调用（降级日志）: {tokens} tokens")

    def get_summary(self) -> Dict:
        # 数据已上报到 LangSmith 平台，本地不存 trace
        return {"tracing": "langsmith"}


def create_tracer() -> Tracer:
    """
    工厂函数：根据配置返回 LangSmith 或 Noop 实现。

    ★ 这是唯一的 if 开关，埋点代码里没有任何 if-else。

    Returns:
        Tracer: 可观测实例
    """
    if config.ENABLE_TRACING:
        return LangSmithTracer()
    return NoopTracer()


# 全局 tracer 实例，其他模块直接 import 使用
tracer = create_tracer()
