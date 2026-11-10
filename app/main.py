"""
FastAPI 应用入口
==============
天弘智能投研 Agent 的后端服务。

【两种启动方式，任选其一】
1. 命令行（在项目根目录 th_agent/ 下执行）：
       uvicorn app.main:app --reload --port 8000
2. PyCharm 直接运行本文件（右键 Run 或点小三角）：
       依赖下方的 __main__ 代码块
"""
from fastapi import FastAPI

from app.api.agent_routes import router

# 创建 FastAPI 应用
app = FastAPI(
    title="天弘智能投研 Agent",
    description="基于 LangChain + LangGraph 的单 Agent，支持报告生成与投研问答",
    version="1.0.0",
)

# 注册 Agent 路由
app.include_router(router)


@app.get("/")
def root():
    """健康检查接口"""
    return {"status": "ok", "message": "天弘智能投研 Agent 运行中"}


# ============================================================
# 脚本入口：让 main.py 可以直接在 PyCharm 里"点小三角"启动
# （等价于 Java 里的 main 方法）
# ============================================================
if __name__ == "__main__":
    import uvicorn

    # 注意：reload=True 在 PyCharm 调试(Debug)模式下会失效，
    # 若需调试，把 reload 改成 False
    uvicorn.run("app.main:app", host="127.0.0.1", port=8000, reload=True)
