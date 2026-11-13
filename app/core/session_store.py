"""
会话存储模块
===========
管理"会话"（session）的创建与列表，实现会话级隔离。

【为什么需要会话】
如果 thread_id 直接用 user_id，同一用户的所有对话共用一条历史，
没有"开新会话"的能力，历史只增不减。引入 session_id 后：
thread_id = f"{user_id}:{session_id}"，每个会话独立累积历史，新会话从头开始。

【会话的职责】
- session_id 由后端生成（UUID），前端不自己编，避免伪造
- 一个用户可有多个会话（多开窗口 / 不同话题）
- 会话列表供前端展示"历史会话"，用户可切换、新建

【存储】本项目用内存 dict 模拟（与 InMemorySaver 一致，进程重启即丢）。
真实项目：会话元数据存数据库（session 表：session_id/user_id/title/created_at），
checkpointer 存 messages，两者按 thread_id 关联。
"""
import uuid
from datetime import datetime
from typing import Dict, List


class SessionStore:
    """会话存储（内存模拟）"""

    def __init__(self):
        # user_id -> [{"session_id":..., "created_at":...}, ...]
        # 真实项目：这里换成数据库查询
        self._sessions: Dict[str, List[Dict]] = {}

    def create(self, user_id: str) -> Dict:
        """
        创建一个新会话。

        Args:
            user_id: 用户标识

        Returns:
            Dict: 会话信息（含 session_id、created_at）
        """
        session = {
            "session_id": str(uuid.uuid4()),  # 后端生成 UUID，前端不自己编
            "user_id": user_id,
            "created_at": datetime.now().isoformat(),
        }
        self._sessions.setdefault(user_id, []).append(session)
        return session

    def list(self, user_id: str) -> List[Dict]:
        """
        列出某用户的全部会话。

        Args:
            user_id: 用户标识

        Returns:
            List[Dict]: 会话列表（按创建顺序）
        """
        return self._sessions.get(user_id, [])

    def exists(self, user_id: str, session_id: str) -> bool:
        """
        校验会话是否存在（验证前端传的 session_id 合法性，防止伪造/越权）。

        Args:
            user_id: 用户标识
            session_id: 会话标识

        Returns:
            bool: True 表示该会话属于该用户
        """
        return any(s["session_id"] == session_id for s in self._sessions.get(user_id, []))


# 全局会话存储实例
session_store = SessionStore()
