# 天弘智能投研 Agent

基于 LangChain 1.2 与 LangGraph 的单 Agent 示例项目，提供投研问答、知识库检索、股票异动报告生成、MCP 搜索接入、会话记忆和人工审批流程。

本仓库采用分层设计，默认可在本地 Mock/SQLite 模式启动；真实模型、向量库和 PostgreSQL Checkpointer 均通过环境配置启用。

## 1. 架构概览

```text
FastAPI / Streamlit
        |
API、JWT、会话校验、文件上传
        |
Agent Orchestrator (LangGraph create_agent)
        |-- Middleware: 工具权限、重试、摘要压缩、人工审批
        |-- ContextManager: 上下文组装与 Token 预算
        |-- Query Rewriter: 仅生成检索专用查询，不覆盖用户原始输入
        |
能力层
  |-- Tools: 业务数据 / 报告 / RAG / MCP
  |-- RAG: 文档加载、混合检索、RRF、重排、向量库
  |-- Memory: 短期会话检查点 / 结构化长期记忆
        |
存储层
  |-- LangGraph Checkpointer: SQLite 或 PostgreSQL
  |-- Session Store: SQLite
  |-- Long-term Memory: SQLite，或可选 Chroma
  |-- Document Vector Store: Mock 或 Chroma
```

### 关键模块

| 模块 | 责任 |
|---|---|
| `app/agent/` | Agent 编排、中间件、工具调用策略 |
| `app/context/` | Token 预算、上下文组装、上下文管理入口 |
| `app/memory/` | 长期记忆提炼、检索、持久化和删除 |
| `app/core/session_store.py` | SQLite 会话元数据、用户隔离与生命周期 |
| `app/rag/` | 向量库、混合检索、重排 |
| `app/security/` | 注入检测、敏感信息脱敏、工具权限 |
| `app/api/` | FastAPI 接口 |
| `tests/` | 上下文预算、会话和记忆隔离测试 |

## 2. 上下文治理

上下文治理由多个职责清晰的组件协作完成，而不是简单截断整个对话：

1. **TokenBudgetManager**：优先使用 tiktoken 计数；不可用或模型不受支持时采用保守的中英混合估算。预算会预留输出 Token 和安全余量。
2. **ContextAssembler**：按优先级分配动态上下文预算，决定哪些可选上下文进入系统提示词。
3. **ContextManager**：统一组装当前任务状态、检索专用查询和相关长期记忆。
4. **SummarizationMiddleware**：负责压缩较早的对话消息，保留最近消息；阈值通过环境变量配置。
5. **工具结果治理**：对经过工具中间件返回的 ToolMessage 执行长度限制，避免超长搜索结果挤占上下文。
6. **查询重写**：重写结果只用于检索上下文，用户真实输入仍保留在会话历史中，避免多轮对话语义被改写污染。

Token 计数属于预算估算，供应商响应中的 usage 才是实际用量。上下文窗口配置应与正在使用的模型能力匹配。

## 3. 记忆与持久化

### 短期记忆和会话

会话元数据由 SQLite 保存，进程重启后不会丢失。LangGraph Checkpointer 默认使用 SQLite：
- `CHECKPOINTER_BACKEND=sqlite`：适合单机或单实例部署。
- `CHECKPOINTER_BACKEND=postgres`：适合多实例部署，需设置 `DATABASE_URL`。
- `CHECKPOINTER_BACKEND=inmemory`：仅用于测试或明确接受重启丢失数据的演示场景。
- 检查点统一使用严格 MsgPack 反序列化白名单，降低数据库内容被篡改时的反序列化风险。SQLite 文件本身仍未加密，需保护磁盘访问权限并配置加密备份。

同一会话的 Agent 操作按 `user_id:session_id` 串行化，避免并发请求竞争同一个 Checkpointer thread。

### 长期记忆

长期记忆默认使用 SQLite 结构化存储：
- 每条记忆具有稳定 key、类型、置信度、更新时间和来源会话。
- 同一用户、同一 key 的新事实执行 upsert，避免旧值与新值长期并存。
- 检索按用户隔离，且只向模型注入命中当前查询的相关记忆。
- 提炼只根据用户明确表达的消息，不把助手推断或工具输出当成用户事实。
- 提供删除接口：`DELETE /api/memory/{memory_id}`。

可通过 `MEMORY_STORE_BACKEND=chroma` 切换 Chroma 语义检索，但必须启用真实 Embedding 并配置对应 API Key。Mock 内存存储只用于测试。

## 4. 环境要求

- Python 3.10 或更高版本
- 建议使用独立虚拟环境
- 使用真实模型时需要兼容 OpenAI API 的 DeepSeek Key
- PostgreSQL Checkpointer 需要可访问的 PostgreSQL 服务

## 5. 安装与启动

### Windows PowerShell

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
```

编辑 `.env`，至少在本地运行时可保留空的 `DEEPSEEK_API_KEY`，Agent 会使用 Mock LLM。默认 Checkpointer 和长期记忆使用 SQLite。

启动 API：

```powershell
uvicorn app.main:app --reload --port 8000
```

另开终端启动前端：

```powershell
streamlit run frontend/app.py
```

健康检查：`http://127.0.0.1:8000/`
接口文档：`http://127.0.0.1:8000/docs`

## 6. 常用配置

| 变量 | 默认值 | 说明 |
|---|---|---|
| `APP_ENV` | development | production 时拒绝演示登录 |
| `CHECKPOINTER_BACKEND` | sqlite | inmemory / sqlite / postgres |
| `DATABASE_URL` | 空 | PostgreSQL Checkpointer 连接串 |
| `MEMORY_STORE_BACKEND` | sqlite | sqlite / chroma / memory |
| `ENABLE_LONG_TERM_MEMORY` | true | 是否检索和注入长期记忆 |
| `CONTEXT_WINDOW_TOKENS` | 32768 | 模型上下文窗口配置 |
| `MAX_OUTPUT_TOKENS` | 4096 | 输出 Token 预留/限制 |
| `CONTEXT_RESERVE_TOKENS` | 1024 | 安全余量 |
| `MAX_TOOL_RESULT_TOKENS` | 3000 | 单个工具结果上限 |
| `SUMMARY_TRIGGER_TOKENS` | 12000 | 对话摘要触发阈值 |
| `SUMMARY_KEEP_MESSAGES` | 12 | 摘要后保留最近消息数 |
| `MAX_UPLOAD_BYTES` | 20971520 | 单文件上传大小上限 |

启用 Chroma 文档向量库时，同时设置：

```dotenv
USE_REAL_VECTOR_STORE=true
USE_REAL_EMBEDDING=true
EMBEDDING_BASE_URL=https://your-embedding-provider.example/v1
EMBEDDING_MODEL=your-embedding-model
EMBEDDING_API_KEY=your-embedding-key
```

如使用 Chroma 作为长期记忆后端，还需设置 `MEMORY_STORE_BACKEND=chroma`。

启用 PostgreSQL Checkpointer：

```dotenv
CHECKPOINTER_BACKEND=postgres
DATABASE_URL=postgresql://user:password@host:5432/database?sslmode=require
```

## 7. API 主要接口

| 方法 | 路径 | 说明 |
|---|---|---|
| POST | `/api/login` | 本地演示登录，生产环境拒绝启用 |
| POST | `/api/session` | 创建会话 |
| GET | `/api/sessions` | 当前用户会话列表 |
| DELETE | `/api/session` | 结束会话并触发长期记忆提炼 |
| POST | `/api/chat` | 非流式问答 |
| POST | `/api/chat/stream` | SSE 流式问答 |
| POST | `/api/chat/approve` | 人工审批后恢复 |
| POST | `/api/upload` | 上传知识库文件 |
| GET | `/api/memory` | 查看当前用户记忆 |
| DELETE | `/api/memory/{memory_id}` | 删除当前用户的一条长期记忆 |
| GET | `/api/trace` | 可观测状态 |

除健康检查外，业务 API 需要使用 Bearer Token。当前登录是演示用途，不是生产认证方案；部署前必须接入真实身份提供方，并配置足够强度的 JWT Secret。

## 8. 测试

```bash
python -m compileall -q app tests
pytest -q
```

## 9. 安全与部署说明

- 不要提交 `.env`、真实 API Key、JWT Secret、数据库文件或向量库目录。
- Checkpointer 保存完整对话历史；默认数据库不做字段级加密，生产环境应限制文件/数据库访问，并使用受控备份和传输加密。
- 如果曾经把真实凭证提交到公开仓库，应立即轮换对应密钥；仅从最新版本删除文件并不能清除 Git 历史中的旧内容。
- 生产环境必须设置强随机 `JWT_SECRET`、启用真实身份认证，并建议使用 PostgreSQL Checkpointer。
- 当前 Mock 业务数据、演示登录、Mock Reranker 不是生产业务服务；实际投研数据源和模型质量需在目标环境中验证。
- SQLite 默认适用于单机单实例；多 worker/多实例请使用 PostgreSQL Checkpointer 和外部共享基础设施。
