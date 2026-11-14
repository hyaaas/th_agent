"""
长期记忆模块
============
长期记忆 = 跨会话的用户画像/偏好，存持久化向量库（Chroma）。

【存储】通过 memory_store.py 的工厂创建，按 user_id 隔离：
- 每条记忆 = content(fact) + metadata(user_id / type / created_at)
- 检索时按 user_id 过滤，防止 A 用户偏好被 B 用户召回

完整闭环（两条路径，缺一不可）：
1. 提炼（写路径）：从对话历史提炼稳定事实，写入长期记忆 —— extract_from_history
2. 检索注入（读路径）：新会话时检索相关记忆，注入 prompt —— search / build_memory_context

【提炼时机】（真实项目三选一，本项目采用"会话结束"方案：
由 DELETE /api/session 挂 FastAPI BackgroundTasks 调 extract_session_memory
对该会话全量历史提炼一次；每轮/每 N 轮的备选方案见 react_agent.py execute 内注释）
- 会话结束：离线异步提炼，最经典、最可靠 ← 本项目采用
- 每 N 轮：固定间隔增量提炼，防止长会话遗漏
- 流式实时：边聊边提炼（Mem0 / ChatGPT 记忆的做法）
"""
from typing import List, Dict

from pydantic import BaseModel, Field

from app.core.config import config
from app.core.llm_client import chat_model
from app.prompt.templates import build_extract_memory_prompt
from app.observability.tracer import logger
from app.memory.memory_store import create_memory_store

# 去重判断的距离阈值：距离小于它，视为"已存在相似记忆"，不再重复写入
# 说明：Mock 模式下完全相同距离=0、不同距离=1，此阈值只能识别"完全相同"；
# 真实 embedding 下，需按实际距离函数（余弦距离 0~2）调小阈值实现语义去重
SIMILARITY_THRESHOLD = 0.1


class MemoryFact(BaseModel):
    """一条从对话历史中提炼出的长期记忆"""

    fact: str = Field(description="值得长期记住的、关于用户的稳定信息，一句话陈述")
    type: str = Field(default="偏好", description="记忆类型：偏好/事实/决策")


class MemoryExtraction(BaseModel):
    """长期记忆提炼的结构化输出（with_structured_output 用）"""

    facts: list[MemoryFact] = Field(description="从对话历史中提炼出的记忆列表，没有则返回空列表")


class LongTermMemory:
    """
    长期记忆：跨会话的用户画像/偏好。

    特点：持久、跨会话、按 user_id 隔离、按需检索注入（对应"长期"的语义）。
    """

    def __init__(self):
        # 通过工厂创建存储（Chroma 或 Mock），统一接口
        self._store = create_memory_store()

    # ==================== 写路径：提炼写入 ====================

    def add(self, fact: str, fact_type: str = "偏好", user_id: str = "default") -> bool:
        """
        写入一条长期记忆（带去重），对外的唯一写入入口。

        流程：先检索该用户"最相似的已有记忆"，距离小于阈值说明已存在（重复），
        跳过不写；否则作为新记忆写入持久化库。

        【注意】self._store.add 是【存储层】的原始写库方法
        （Mock 内存 append / Chroma add_texts），与本类的 add 不是同一个方法，
        这里不存在循环调用。

        Args:
            fact: 记忆内容
            fact_type: 记忆类型（偏好/事实/决策）
            user_id: 用户标识（隔离维度）

        Returns:
            bool: True 表示写入了一条新记忆，False 表示重复被跳过
        """
        # 去重判断：检索该用户最相似的已有记忆
        scored = self._store.search_with_score(fact, user_id, k=1)
        if scored:
            _, distance = scored[0]
            # 距离小于阈值 → 已存在相似记忆，去重跳过（不重复写）
            if distance < SIMILARITY_THRESHOLD:
                return False
        # 全新记忆：调用【存储层】真正写入持久化库
        self._store.add(fact, user_id, fact_type)
        return True

    def extract_from_history(self, messages_text: str, user_id: str = "default") -> List[Dict]:
        """
        长期记忆"写路径"：从对话历史提炼稳定事实并写入持久化库。

        调用 LLM，让模型从对话中挑出"值得长期记住的用户信息"，
        输出若干条 {fact, type}，再逐条去重合并写入长期库。
        这是让长期记忆"自动生长"的关键动作（否则只能手动 add）。

        Args:
            messages_text: 拼接后的对话历史文本
            user_id: 用户标识（记忆归属这个用户）

        Returns:
            List[Dict]: 本次提炼出的"新记忆"列表（已存在的重复项不计入）
        """
        # Mock 模式下 LLM 返回假数据，无法真正提炼，直接跳过
        if config.use_mock:
            logger.info("[long term memory] Mock 模式，跳过提炼")
            return []

        # 结构化提炼：Pydantic schema 硬约束输出格式，框架自动解析+校验，
        # 替代旧版"json.loads 容错"（模型套 markdown/前后废话/字段错都会静默丢失）
        prompt = build_extract_memory_prompt(messages_text)
        structured_llm = chat_model.with_structured_output(MemoryExtraction)
        try:
            result = structured_llm.invoke(prompt)
        except Exception as e:
            logger.warning(f"[long term memory] 结构化提炼失败：{e}")
            return []

        # 逐条去重合并写入，记录真正新增的记忆
        new_facts: List[Dict] = []
        for item in result.facts:
            fact = item.fact.strip()
            fact_type = item.type or "偏好"
            if not fact:
                continue
            if self.add(fact, fact_type, user_id):
                new_facts.append({"fact": fact, "type": fact_type})

        if new_facts:
            logger.info(f"[long term memory] 提炼出 {len(new_facts)} 条新记忆")
        return new_facts

    # ==================== 读路径：检索注入 ====================

    def get_all(self, user_id: str = "default") -> List[Dict]:
        """获取某用户全部长期记忆（供 /api/memory 展示）"""
        return self._store.get_all(user_id)

    def build_memory_context(self, query: str, user_id: str = "default", top_k: int = 3) -> str:
        """
        构建"记忆注入文本"（读路径：检索注入）。

        直接检索存储层、拼成注入文本：把相关记忆拼成一段"已知用户信息"，
        供 react_agent 注入到 query 前面，让模型了解用户长期背景/偏好。

        Args:
            query: 当前查询
            user_id: 用户标识
            top_k: 召回条数

        Returns:
            str: 记忆注入文本（无相关记忆时返回空串）
        """
        memories = self._store.search(query, user_id, k=top_k)
        if not memories:
            return ""
        return "已知用户信息：\n" + "\n".join(m["fact"] for m in memories)


# 全局共享的长期记忆实例
long_term_memory = LongTermMemory()
