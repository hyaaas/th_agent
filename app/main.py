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
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.api.agent_routes import router
from app.observability.tracer import logger

# 创建 FastAPI 应用
app = FastAPI(
    title="天弘智能投研 Agent",
    description="基于 LangChain + LangGraph 的单 Agent，支持报告生成与投研问答",
    version="1.0.0",
)

# 注册 Agent 路由
app.include_router(router)


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """
    全局异常兜底：完整 traceback 只进服务端日志，前端只拿到友好 JSON，
    不泄漏内部错误细节。HTTPException 走它自己的默认处理器，不受影响。
    """
    logger.exception(f"未处理异常 {request.method} {request.url.path}: {exc}")
    return JSONResponse(
        status_code=500,
        content={"status": "error", "detail": "服务器内部错误，请稍后重试"},
    )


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
