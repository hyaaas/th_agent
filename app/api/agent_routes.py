"""
Agent 路由
========
FastAPI 路由，对外暴露 Agent 的 HTTP 接口。

接口：
- POST /api/login    登录，签发 JWT（返回 access_token）
- POST /api/session  创建会话（后端生成 session_id）
- GET  /api/sessions 列出当前用户的历史会话
- DELETE /api/session 结束会话（挂后台任务：全量提炼该会话的长期记忆）
- POST /api/upload   批量上传知识库文档（异步摄入向量库，幂等去重）
- POST /api/chat     非流式问答（需认证，按 user_id + session_id 做会话级隔离）
- POST /api/chat/stream 流式问答（SSE，打字机效果）
- POST /api/chat/approve 人工审批（approve/reject 后恢复 Agent 继续执行）
- GET  /api/trace    查看可观测状态
- GET  /api/memory   查看记忆（需认证，按 user_id 隔离长期记忆、session 隔离短期记忆）

【身份与隔离】
- user_id：从 JWT token 解析（Depends get_current_user），长期记忆隔离维度
- session_id：后端生成（POST /api/session），短期记忆隔离维度
- thread_id = f"{user_id}:{session_id}"，同一用户不同会话各自累积历史
- 前端不直接伪造这两个标识，chat 时会校验 session_id 归属，防止串号越权
"""
import json
import uuid
from pathlib import Path

from fastapi import APIRouter, BackgroundTasks, Depends, File, HTTPException, UploadFile, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from app.agent.react_agent import agent
from app.core.auth import get_current_user, create_access_token
from app.core.config import config
from app.core.session_store import session_store
from app.observability.tracer import tracer
from app.memory.long_term import long_term_memory
from app.uploadFile.ingest import ingest_document
from app.uploadFile.loaders import SUPPORTED_EXTENSIONS

router = APIRouter(prefix="/api", tags=["agent"])


class LoginRequest(BaseModel):
    """登录请求体"""
    username: str  # 用户名（真实项目还需 password，本项目 mock 简化）
    password: str  # 密码（mock 模式下不校验）


class ChatRequest(BaseModel):
    """聊天请求体"""
    query: str       # 用户问题
    session_id: str  # 会话标识（由后端 /api/session 生成，前端持有）


class EndSessionRequest(BaseModel):
    """结束会话请求体"""
    session_id: str  # 要结束的会话标识（触发该会话的长期记忆全量提炼）


class ChatResponse(BaseModel):
    """聊天响应体（含人工审批状态）"""
    status: str = "done"            # "done" | "pending_approval"
    answer: str | None = None       # status="done" 时的回答
    interrupts: list | None = None  # status="pending_approval" 时的待审批内容


class ApproveRequest(BaseModel):
    """人工审批请求体"""
    session_id: str             # 会话标识
    decision: str               # "approve" | "reject"
    message: str | None = None  # reject 时的拒绝理由


@router.post("/login")
def login(request: LoginRequest):
    """
    登录接口：验证用户后签发 JWT。

    真实项目：查数据库验证用户名+密码（密码加盐哈希），失败返回 401。
    本项目 mock：不校验密码，直接用 username 作为 user_id 签发 token，
    保证面试演示无需建用户表也能跑通认证链路。

    Args:
        request: 登录请求（含 username/password）

    Returns:
        dict: access_token 和 token_type
    """
    if config.APP_ENV == "production":
        raise HTTPException(
            status_code=status.HTTP_501_NOT_IMPLEMENTED,
            detail="演示登录未实现真实凭据校验，生产环境必须接入身份提供方",
        )
    if not request.username.strip() or not request.password:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="用户名和密码不能为空")
    token = create_access_token(request.username.strip())
    return {"access_token": token, "token_type": "bearer"}


@router.post("/session")
def create_session(user_id: str = Depends(get_current_user)):
    """
    创建会话：后端生成 session_id，返回给前端。

    前端"新建会话"时调用，拿到 session_id 后，之后的 /api/chat 带它，
    实现会话级短期记忆隔离（thread_id = user_id:session_id）。

    Args:
        user_id: 用户标识（由 get_current_user 从 JWT 解析）

    Returns:
        dict: 会话信息（session_id、user_id、created_at）
    """
    return session_store.create(user_id)


@router.delete("/session")
def end_session(
    request: EndSessionRequest,
    background_tasks: BackgroundTasks,
    user_id: str = Depends(get_current_user),
):
    """
    结束会话：把该会话的长期记忆提炼挂到后台任务。

    每轮对话不做提炼（省 LLM 调用），会话结束时用 FastAPI BackgroundTasks
    对该会话全量历史跑一次提炼：响应先返回，提炼在响应之后执行，不阻塞本接口。

    前端在"新建会话"和"退出登录"前调用（见 frontend/app.py 的 _end_session）。

    Args:
        request: 结束请求（含 session_id）
        background_tasks: FastAPI 后台任务队列
        user_id: 用户标识（由 get_current_user 从 JWT 解析）

    Returns:
        dict: 状态（memory_extraction=queued 表示提炼已入队）
    """
    # 校验会话归属：防止对他人会话触发提炼（越权）
    if not session_store.exists(user_id, request.session_id):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="会话不存在")
    # 标记结束保持幂等，重复 DELETE 不会重复触发长期记忆提炼。
    if not session_store.mark_ended(user_id, request.session_id):
        return {"status": "session_ended", "memory_extraction": "already_queued_or_ended"}
    background_tasks.add_task(agent.extract_session_memory, user_id, request.session_id)
    return {"status": "session_ended", "memory_extraction": "queued"}


@router.post("/upload")
def upload_documents(
    background_tasks: BackgroundTasks,
    files: list[UploadFile] = File(...),
    user_id: str = Depends(get_current_user),
):
    """
    批量上传公司知识库文档。

    接收一个或多个文件，按后缀选择加载器（.txt/.md/.pdf/.docx），
    保存到本地 uploads 目录后，用 BackgroundTasks 异步摄入向量库
    （响应先返回，解析+分块+向量化在后台执行，不阻塞本接口）。

    去重：摄入时用 id = source + 分块序号 做幂等 upsert，重复上传同文档不会重复。

    Args:
        background_tasks: FastAPI 后台任务队列
        files: 上传的文件列表
        user_id: 用户标识（需登录）

    Returns:
        dict: 已受理 / 被拒绝的文件清单
    """
    upload_dir = Path(config.UPLOAD_DIR)
    upload_dir.mkdir(parents=True, exist_ok=True)

    accepted, rejected = [], []
    for f in files:
        original_name = Path((f.filename or "upload").replace("\\\\", "/")).name
        ext = Path(original_name).suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            rejected.append({"filename": original_name, "reason": "不支持的文件类型"})
            continue
        payload = f.file.read(config.MAX_UPLOAD_BYTES + 1)
        if len(payload) > config.MAX_UPLOAD_BYTES:
            rejected.append({
                "filename": original_name,
                "reason": f"文件超过 {config.MAX_UPLOAD_BYTES} 字节限制",
            })
            continue
        stored_name = f"{uuid.uuid4().hex}{ext}"
        dest = upload_dir / stored_name
        dest.write_bytes(payload)
        accepted.append(original_name)
        background_tasks.add_task(ingest_document, str(dest), original_name)

    return {
        "status": "uploading",
        "accepted": accepted,
        "rejected": rejected,
        "note": "文档已受理，正在后台解析入库（幂等去重）",
    }


@router.get("/sessions")
def list_sessions(user_id: str = Depends(get_current_user)):
    """
    列出当前用户的全部历史会话。

    Args:
        user_id: 用户标识

    Returns:
        list: 会话列表
    """
    return session_store.list(user_id)


@router.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest, user_id: str = Depends(get_current_user)):
    """
    非流式问答接口（需认证）。

    内部走完整链路：注入检测（命中短路返回）→ 脱敏 → 查询重写 → 长期记忆注入
    → Agent → 输出后处理。长期记忆提炼不在每轮做：会话结束时由
    DELETE /api/session 挂后台任务全量提炼。
    user_id 从 token 解析、session_id 从请求体来，两者组合成 thread_id 做会话隔离。

    Args:
        request: 聊天请求（含 query 和 session_id）
        user_id: 用户标识（由 get_current_user 从 JWT 解析）

    Returns:
        ChatResponse: status="done" 返回回答；status="pending_approval" 表示命中人工审批
    """
    # 校验 session_id 归属：防止伪造他人会话（越权）
    if not session_store.is_active(user_id, request.session_id):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="会话不存在或已结束")
    result = agent.execute(request.query, user_id=user_id, session_id=request.session_id)
    return ChatResponse(**result)


@router.post("/chat/approve", response_model=ChatResponse)
def approve(request: ApproveRequest, user_id: str = Depends(get_current_user)):
    """
    人工审批接口：对挂起的工具调用做 approve / reject，然后恢复 Agent 继续执行。

    approve → 工具照常执行，Agent 继续（如生成正式报告）
    reject  → 不执行工具，把拒绝理由喂回模型，由模型向用户解释

    Args:
        request: 审批请求（含 session_id 和 decision）
        user_id: 用户标识（由 get_current_user 从 JWT 解析）

    Returns:
        ChatResponse: 恢复执行后的结果
    """
    if not session_store.is_active(user_id, request.session_id):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="会话不存在或已结束")
    if request.decision not in ("approve", "reject"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="decision 只能是 approve 或 reject",
        )

    decision = {"type": request.decision}
    if request.decision == "reject":
        decision["message"] = request.message or "该操作已被人工拒绝"

    result = agent.resume(user_id, request.session_id, decisions=[decision])
    return ChatResponse(**result)


@router.post("/chat/stream")
def chat_stream(request: ChatRequest, user_id: str = Depends(get_current_user)):
    """
    流式问答接口（SSE）。

    与 /api/chat 的区别：返回 text/event-stream，逐段推回答文本，
    前端打字机效果。每条事件格式：`data: {"delta": "..."}`，
    结束发 `data: [DONE]` 供前端判断收尾。

    Args:
        request: 聊天请求（含 query 和 session_id）
        user_id: 用户标识（由 get_current_user 从 JWT 解析）

    Returns:
        StreamingResponse: SSE 流
    """
    if not session_store.is_active(user_id, request.session_id):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="会话不存在或已结束")

    def event_gen():
        for delta in agent.execute_stream(request.query, user_id=user_id, session_id=request.session_id):
            yield f"data: {json.dumps({'delta': delta}, ensure_ascii=False)}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(event_gen(), media_type="text/event-stream")


@router.get("/trace")
def trace():
    """
    查看可观测状态（运维诊断接口）。

    返回当前可观测模块的状态：enabled 表示已上报 LangSmith，
    disabled 表示 Noop 空实现（本地不存 trace）。
    """
    return tracer.get_summary()


@router.get("/memory")
def memory(user_id: str = Depends(get_current_user), session_id: str = "default"):
    """
    查看当前用户的记忆（长期 + 短期）。

    短期记忆：从 checkpointer 读该会话（thread_id = user_id:session_id）的 messages。
    长期记忆：从持久化库（Chroma）读该用户的画像/偏好。

    证明"记忆"组件真实记录、检索，并按 user_id（长期）/ session（短期）隔离。
    """
    # 短期记忆：从 checkpointer 读该会话的累积消息
    thread_id = f"{user_id}:{session_id}"
    try:
        snapshot = agent.agent.get_state({"configurable": {"thread_id": thread_id}})
        messages = snapshot.values.get("messages", [])
        short_term = [
            {"role": m.type, "content": m.content}
            for m in messages
            if getattr(m, "content", "")
        ]
    except Exception as e:
        # 兜底：checkpointer 读取异常时给出说明（不影响主流程）
        short_term = [{"note": f"读取短期记忆失败：{e}"}]

    return {
        "user_id": user_id,
        "session_id": session_id,
        "short_term": short_term,
        "long_term": long_term_memory.get_all(user_id),
    }


@router.delete("/memory/{memory_id}")
def delete_memory(memory_id: str, user_id: str = Depends(get_current_user)):
    """删除当前用户自己的指定长期记忆。"""
    if not long_term_memory.delete(memory_id, user_id):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="记忆不存在")
    return {"status": "deleted", "memory_id": memory_id}
