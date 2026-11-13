"""
JWT 认证模块
===========
实现"身份从 token 里取"的企业级认证链路，对应 Java 里从 JWT 解析 user_id 的做法。

【为什么不能前端直接传 user_id / session_id】
前端传的任意业务字段都可被篡改，导致串号越权（改成别人的 id 读到别人的会话）。
正确做法：身份来自"可信凭证"（服务端签发的 JWT），后端从 token 解析 user_id。

【完整链路】
1. 登录：POST /api/login 验证用户 → 签发 JWT（sub=user_id）
2. 请求：前端带 Authorization: Bearer <jwt>
3. 解析：FastAPI Depends(get_current_user) 从 header 解出 user_id
4. 隔离：用 user_id 作为 checkpointer 的 thread_id 和长期记忆的隔离 key

【框架对应】
- FastAPI 的依赖注入（Depends）—— 相当于 Java 的拦截器/Filter
- fastapi.security.HTTPBearer —— 从 Authorization header 取 Bearer token
- PyJWT —— 签发/校验 token（FastAPI 官方教程也常用 python-jose，二者等价）
"""
from datetime import datetime, timedelta, timezone

import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.core.config import config

# Bearer 认证方案：从 Authorization: Bearer <token> 里取 token
# auto_error=False：不自动抛 401，由 get_current_user 手动处理，错误信息更友好
bearer_scheme = HTTPBearer(auto_error=False)


def create_access_token(user_id: str) -> str:
    """
    签发 JWT token。

    Args:
        user_id: 用户标识（写入 JWT 的 sub 字段）

    Returns:
        str: JWT token 字符串
    """
    now = datetime.now(timezone.utc)
    payload = {
        "sub": user_id,   # subject：JWT 标准字段，存用户唯一标识
        "iat": now,       # issued at：签发时间
        "exp": now + timedelta(minutes=config.JWT_EXPIRE_MINUTES),  # 过期时间
    }
    return jwt.encode(payload, config.JWT_SECRET, algorithm=config.JWT_ALGORITHM)


def decode_token(token: str) -> str:
    """
    解析 JWT token，返回 user_id。

    校验签名和过期时间，非法/过期 token 抛 401。

    Args:
        token: JWT 字符串

    Returns:
        str: 用户标识（user_id）

    Raises:
        HTTPException: token 无效或过期时抛 401
    """
    try:
        payload = jwt.decode(token, config.JWT_SECRET, algorithms=[config.JWT_ALGORITHM])
        return payload.get("sub", "")
    except jwt.ExpiredSignatureError:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="token 已过期")
    except jwt.InvalidTokenError:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="token 无效")


def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
) -> str:
    """
    FastAPI 依赖：从 Authorization header 解析 token，返回 user_id。

    用法：在路由函数参数里加 `user_id: str = Depends(get_current_user)`，
    FastAPI 会在进入函数前自动执行本依赖，完成身份解析。

    Args:
        credentials: Bearer 认证凭据（由 HTTPBearer 自动解析）

    Returns:
        str: 用户标识（user_id）

    Raises:
        HTTPException: 未提供 token 或 token 无效时抛 401
    """
    if credentials is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="未提供认证 token，请先登录",
        )
    return decode_token(credentials.credentials)
