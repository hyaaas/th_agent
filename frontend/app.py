"""
天弘智能投研 Agent —— Streamlit 前端
==================================
通过 HTTP 调用 FastAPI 后端的接口。

【认证 + 会话链路】
1. 侧边栏登录 → 调 /api/login 拿 JWT token
2. 登录后自动创建一个会话（或点"新建会话"），拿到 session_id
3. 之后每次 /api/chat 请求带 Authorization + session_id
4. 后端按 user_id（token 解析）+ session_id 做会话级短期记忆隔离

启动方式（在项目根目录 th_agent/ 下执行）：
    streamlit run frontend/app.py

注意：需要先启动后端（uvicorn app.main:app --reload）。
"""
import json

import requests
import streamlit as st

# 后端地址（FastAPI 默认端口 8000）
BACKEND_URL = "http://127.0.0.1:8000"


def _headers():
    """构造带认证的请求头"""
    return {"Authorization": f"Bearer {st.session_state.get('token', '')}"}


def _end_session(session_id):
    """通知后端结束会话：触发该会话的长期记忆全量提炼（后台异步）。

    fire-and-forget：失败静默忽略，不阻塞"新建会话/退出登录"的主流程。
    """
    if not session_id or session_id == "default":
        return  # 后端未启动时的兜底会话，无需提炼
    try:
        requests.delete(
            f"{BACKEND_URL}/api/session",
            json={"session_id": session_id},
            headers=_headers(),
            timeout=10,
        )
    except Exception:
        pass


def _stream_chat(query: str, session_id: str):
    """
    流式调用后端 SSE 接口，逐段 yield 回答文本（供 st.write_stream 消费）。

    401 时清掉失效 token 并 yield 提示；其余错误码/异常 yield 错误文本。
    """
    try:
        resp = requests.post(
            f"{BACKEND_URL}/api/chat/stream",
            json={"query": query, "session_id": session_id},
            headers=_headers(),
            stream=True,
            timeout=60,
        )
    except Exception as e:
        yield f"调用后端失败：{e}\n\n请确认 FastAPI 已启动：`uvicorn app.main:app --reload`"
        return

    if resp.status_code == 401:
        # token 失效：清掉凭证回到登录页（外层据此 st.rerun），避免带着坏 token 无限 401
        st.session_state.pop("token", None)
        st.session_state.pop("session_id", None)
        st.session_state["messages"] = []
        yield "登录已过期，请重新登录"
        return
    if resp.status_code != 200:
        yield f"后端返回错误 {resp.status_code}：{resp.text[:200]}"
        return

    # 解析 SSE：`data: {...}` 行，空行结束一条事件；[DONE] 表示收尾
    for line in resp.iter_lines(decode_unicode=True):
        if not line or not line.startswith("data:"):
            continue
        payload = line[len("data:"):].strip()
        if payload == "[DONE]":
            break
        try:
            delta = json.loads(payload).get("delta", "")
        except json.JSONDecodeError:
            continue
        if delta:
            yield delta


# 页面标题
st.title("天弘智能投研 Agent")
st.caption("单 Agent · 支持报告生成 + 投研问答 · LangChain + LangGraph")

# ==================== 登录 ====================
with st.sidebar:
    st.header("登录")
    if "token" not in st.session_state:
        # 未登录：显示登录表单
        username = st.text_input("用户名", value="demo")
        if st.button("登录", type="primary"):
            try:
                resp = requests.post(
                    f"{BACKEND_URL}/api/login",
                    json={"username": username, "password": ""},  # mock 不校验密码
                    timeout=10,
                )
                st.session_state["token"] = resp.json()["access_token"]
                st.rerun()
            except Exception as e:
                st.error(f"登录失败：{e}\n请确认后端已启动")
    else:
        # 已登录：显示会话管理和退出按钮
        st.success("已登录")

        # 新建会话：创建新 session_id，清空本地消息，历史从头开始
        if st.button("＋ 新建会话", type="primary"):
            # 先结束当前会话：触发后端对该会话的全量长期记忆提炼（后台异步）
            _end_session(st.session_state.get("session_id"))
            try:
                resp = requests.post(f"{BACKEND_URL}/api/session", headers=_headers(), timeout=10)
                st.session_state["session_id"] = resp.json()["session_id"]
                st.session_state["messages"] = []  # 新会话清空本地展示
                st.rerun()
            except Exception as e:
                st.error(f"创建会话失败：{e}")

        # 历史会话列表（切换会话）
        try:
            sessions = requests.get(f"{BACKEND_URL}/api/sessions", headers=_headers(), timeout=10).json()
            if sessions:
                ids = [s["session_id"] for s in sessions]
                current = st.session_state.get("session_id")
                idx = ids.index(current) if current in ids else 0
                chosen = st.selectbox(
                    "历史会话",
                    range(len(ids)),
                    index=idx,
                    format_func=lambda i: f"会话 {ids[i][:8]}…",
                )
                if ids[chosen] != current:
                    st.session_state["session_id"] = ids[chosen]
                    st.session_state["messages"] = []
                    st.rerun()
        except Exception:
            pass

        if st.button("退出登录"):
            # 先结束当前会话（触发长期记忆提炼），再清理本地登录态
            _end_session(st.session_state.get("session_id"))
            for k in ("token", "session_id", "messages"):
                st.session_state.pop(k, None)
            st.rerun()


# ==================== 确保已登录时有当前会话 ====================
# 登录后首次进入，自动创建一个会话
if "token" in st.session_state and "session_id" not in st.session_state:
    try:
        resp = requests.post(f"{BACKEND_URL}/api/session", headers=_headers(), timeout=10)
        st.session_state["session_id"] = resp.json()["session_id"]
    except Exception:
        st.session_state["session_id"] = "default"  # 后端未启动时兜底


# ==================== 会话消息（前端本地展示用） ====================
if "messages" not in st.session_state:
    st.session_state["messages"] = []

# 显示历史消息
for msg in st.session_state["messages"]:
    st.chat_message(msg["role"]).write(msg["content"])

# 用户输入框
query = st.chat_input("输入你的问题，例如：帮我生成贵州茅台的异动报告")

if query:
    # 未登录提示
    if "token" not in st.session_state:
        st.warning("请先在左侧登录")
    else:
        # 显示用户消息
        st.chat_message("user").write(query)
        st.session_state["messages"].append({"role": "user", "content": query})

        # 流式调用后端（SSE，打字机效果）
        with st.chat_message("assistant"):
            try:
                answer = st.write_stream(_stream_chat(query, st.session_state["session_id"]))
            except Exception as e:
                answer = (
                    f"调用后端失败：{e}\n\n"
                    f"请确认 FastAPI 已启动：`uvicorn app.main:app --reload`"
                )
                st.write(answer)

        # 流式过程中若 401（token 过期），生成器已清掉 token，这里直接回登录页
        if "token" not in st.session_state:
            st.rerun()

        st.session_state["messages"].append({"role": "assistant", "content": answer})
