"""
工具权限模块
==========
工具调用的最小权限控制。

【核心原则】Agent 能做什么，不能超过"当前用户本就能做什么"。

【防御手段】
1. 操作白名单：只允许查询等安全操作，禁止写/删
2. 资源白名单：只能访问指定的表/资源
3. 只读校验：SQL 只允许 select
"""
from typing import Set

# 允许访问的资源（资源白名单）
ALLOWED_TABLES: Set[str] = {"stock_abnormal", "fund_info", "research_docs"}

# 允许的操作（操作白名单）
ALLOWED_OPS: Set[str] = {"query", "search"}


def check_permission(table: str, op: str) -> bool:
    """
    检查工具调用权限。

    Args:
        table: 要访问的资源名（如表名）
        op: 操作类型（如 query / delete）

    Returns:
        bool: True 表示允许，False 表示拒绝
    """
    # 操作白名单：拒绝写/删等危险操作
    if op not in ALLOWED_OPS:
        return False
    # 资源白名单：拒绝访问未授权资源
    if table not in ALLOWED_TABLES:
        return False
    return True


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
