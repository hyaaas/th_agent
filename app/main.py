"""FastAPI 应用入口。"""
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.core.config import config

# 在导入 Agent 及其单例前完成配置校验，避免以错误配置启动服务。
config.validate()

from app.agent.react_agent import agent
from app.api.agent_routes import router
from app.observability.tracer import logger


@asynccontextmanager
async def lifespan(app: FastAPI):
    yield
    agent.close()


app = FastAPI(
    title="天弘智能投研 Agent",
    description="基于 LangChain + LangGraph 的投研问答与报告 Agent",
    version="1.1.0",
    lifespan=lifespan,
)
app.include_router(router)


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.exception("未处理异常 %s %s: %s", request.method, request.url.path, exc)
    return JSONResponse(
        status_code=500,
        content={"status": "error", "detail": "服务器内部错误，请稍后重试"},
    )


@app.get("/", tags=["health"])
def root():
    return {"status": "ok", "message": "天弘智能投研 Agent 运行中"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host="127.0.0.1", port=8000, reload=True)
