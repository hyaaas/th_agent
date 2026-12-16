"""
工具权限模块
==========
工具调用的最小权限控制 + 数据级隔离。

【核心原则】Agent 能做什么，不能超过"当前用户本就能做什么"。

【防御手段】
1. 操作白名单：只允许查询等安全操作，禁止写/删
2. 数据级权限：按 user_id 区分"该用户能访问哪些资源"（最小权限）
3. 只读校验：SQL 只允许 select

【数据级权限说明】
本项目用 dict 预置 user_id → 资源集合，演示数据级隔离；
真实项目应查询 RBAC 权限配置表（DB / 配置中心），而非硬编码。
未知用户采用"默认拒绝（fail-closed）"，即不在表中的用户无任何资源访问权。
"""
from typing import Set, Dict

# 允许的操作（操作白名单）
ALLOWED_OPS: Set[str] = {"query", "search"}

# 数据级权限表：user_id -> 允许访问的资源集合（最小权限）
# 真实项目：查 RBAC 权限配置表，这里用 dict 预置演示
USER_PERMISSIONS: Dict[str, Set[str]] = {
    "default": {"stock_abnormal", "fund_info", "research_docs"},   # 默认用户：全量只读
    "demo": {"stock_abnormal", "fund_info", "research_docs"},      # 前端默认登录用户：全量只读
    "restricted-user": {"research_docs"},                          # 受限用户：仅研报
    "test-user": {"stock_abnormal", "fund_info", "research_docs"}, # 命令行测试用户：全量
}


def check_permission(user_id: str, table: str, op: str) -> bool:
    """
    检查工具调用的数据级权限。

    两层校验：
    1. 操作白名单：拒绝写/删等危险操作（全局）
    2. 数据级权限：该用户是否有权访问该资源（按 user_id 隔离）

    Args:
        user_id: 用户标识（从 JWT 解析，数据隔离维度）
        table: 要访问的资源名（如表名）
        op: 操作类型（如 query / delete）

    Returns:
        bool: True 表示允许，False 表示拒绝
    """
    # 操作白名单：拒绝写/删等危险操作
    if op not in ALLOWED_OPS:
        return False
    # 数据级权限：该用户可访问的资源集合。
    # 未知用户 fail-closed：.get(user_id, set()) 返回空集合，拒绝一切访问
    allowed_tables = USER_PERMISSIONS.get(user_id, set())
    return table in allowed_tables


def check_sql_readonly(sql: str) -> bool:
    """
    校验 SQL 是否为只读查询。

    真实项目：应使用 SQL 解析器做严格校验，这里做简单的前缀判断。

    Args:
        sql: SQL 语句

    Returns:
        bool: True 表示只读，False 表示含写操作
    """
    # 只允许 select 开头（去掉首尾空白、转小写判断）
    return sql.strip().lower().startswith("select")
