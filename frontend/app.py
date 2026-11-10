"""
天弘智能投研 Agent —— Streamlit 前端
==================================
通过 HTTP 调用 FastAPI 后端的 /api/chat 接口。

启动方式（在项目根目录 th_agent/ 下执行）：
    streamlit run frontend/app.py

注意：需要先启动后端（uvicorn app.main:app --reload）。
"""
import requests
import streamlit as st

# 后端地址（FastAPI 默认端口 8000）
BACKEND_URL = "http://127.0.0.1:8000"

# 页面标题
st.title("天弘智能投研 Agent")
st.caption("单 Agent · 支持报告生成 + 投研问答 · LangChain + LangGraph")

# 初始化会话消息（Streamlit 的会话状态，类似短期记忆）
if "messages" not in st.session_state:
    st.session_state["messages"] = []

# 显示历史消息
for msg in st.session_state["messages"]:
    st.chat_message(msg["role"]).write(msg["content"])

# 用户输入框
query = st.chat_input("输入你的问题，例如：帮我生成贵州茅台的异动报告")

if query:
    # 显示用户消息
    st.chat_message("user").write(query)
    st.session_state["messages"].append({"role": "user", "content": query})

    # 调用后端 Agent
    with st.spinner("智能投研助手思考中..."):
        try:
            resp = requests.post(
                f"{BACKEND_URL}/api/chat",
                json={"query": query},
                timeout=60,
            )
            answer = resp.json()["answer"]
        except Exception as e:
            # 后端未启动时给出友好提示
            answer = (
                f"调用后端失败：{e}\n\n"
                f"请确认 FastAPI 已启动：`uvicorn app.main:app --reload`"
            )

    # 显示助手回答
    st.chat_message("assistant").write(answer)
    st.session_state["messages"].append({"role": "assistant", "content": answer})
