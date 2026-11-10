# 天弘智能投研 Agent

基于 **LangChain 1.2 + LangGraph** 的单 Agent 项目，结合天弘基金风险中心业务，支持**报告生成**和**投研问答**两大场景。项目采用**分层架构**，涵盖 Agent 的完整组件体系，适合作为面试作品展示。

> 本项目复用黑马项目环境（解释器名 `langchain1.2`，Python 3.10），**数据库不真实建表**（用假数据返回，格式对齐真实返回）；**向量库支持 Chroma**，通过配置 `USE_REAL_VECTOR_STORE` 一键切换真实向量库 / 内存 Mock。

---

## 一、架构总览

```
交互层      用户输入（自然语言）
   ↓
查询处理层   查询重写 · 意图识别 · 路由
   ↓
编排层      单 Agent 循环 + LangGraph 中间件（动态切换提示词）
   ↓
能力层      RAG（混合检索+重排）· Tools 工具
   ↓
模型层      DeepSeek（可 mock）· Embedding（mock）
   ↓
记忆层      短期（会话）· 长期（用户画像）

横切关注点（贯穿所有层）：安全 · 可观测 · 评估 · 上下文工程
```

## 二、目录结构

```
th_agent/
├── app/
│   ├── main.py               # FastAPI 入口
│   ├── api/agent_routes.py   # 路由层（/api/chat）
│   ├── core/                 # 配置 + LLM 客户端 + Embedding
│   ├── agent/                # 编排层：create_agent + 中间件
│   ├── prompt/               # 提示词工程（含查询重写）
│   ├── tools/                # 工具层：报告/数据/RAG 工具
│   ├── rag/                  # RAG：向量库(Chroma/Mock)+混合检索+重排
│   ├── memory/               # 记忆层：短期 + 长期
│   ├── context/              # 上下文工程：预算/窗口/组装
│   ├── security/             # 安全：注入防护/脱敏/权限
│   ├── observability/        # 可观测：trace/日志
│   └── eval/                 # 评估：Evals 骨架
├── data/mock_data.py         # 假数据（对齐真实格式）
├── frontend/app.py           # Streamlit 前端
├── requirements.txt
├── .env.example
└── README.md
```

## 三、组件清单

| 组件 | 位置 | 说明 |
|---|---|---|
| LLM | app/core/llm_client.py | DeepSeek（OpenAI 兼容），无 key 自动 mock |
| Embedding | app/core/embedding.py | Mock（hash 伪向量，可换真实模型） |
| 提示词 | app/prompt/ | 系统提示词 + 报告提示词 + 查询重写 |
| 工具 | app/tools/ | 数据查询、报告生成、RAG 检索 |
| RAG | app/rag/ | 混合检索（关键词+向量+RRF）+ 重排，向量库支持 Chroma/Mock |
| 记忆 | app/memory/ | 短期（会话）+ 长期（画像） |
| 上下文工程 | app/context/ | 预算/窗口/组装 |
| 安全 | app/security/ | 注入防护/脱敏/工具权限 |
| 可观测 | app/observability/ | trace/日志/token 统计 |
| 评估 | app/eval/ | RAG 评估 + 答案评估骨架 |
| 编排 | app/agent/ | create_agent + 3 种中间件 |

## 四、两个业务场景

1. **投研问答**：问"贵州茅台基本面怎么样" → Agent 查数据 + 检索研报 → 回答
2. **报告生成**：说"帮我生成贵州茅台的异动报告" → Agent 查异动数据 → 中间件自动切换报告提示词 → 生成正式报告

场景切换靠 `@dynamic_prompt` 中间件：工具调用时打标记，下次调模型前自动切换提示词。

## 五、启动方式

### 1. 安装依赖（黑马环境基础上新增）

```bash
pip install fastapi "uvicorn[standard]" langchain-openai python-dotenv
```

### 2. 配置 DeepSeek（可选）

复制 `.env.example` 为 `.env`，填入 API Key：

```
DEEPSEEK_API_KEY=你的key
```

> 不配 key 也能跑（自动 Mock 模式，返回预设假回复，流程完整可演示）。

### 3. 启动后端

```bash
uvicorn app.main:app --reload --port 8000
```

### 4. 启动前端（另开一个终端）

```bash
streamlit run frontend/app.py
```

浏览器打开 Streamlit 地址即可对话。

## 六、向量库 / Mock 切换

| 环节 | 默认（Mock） | 真实模式 |
|---|---|---|
| LLM | 无 key 时 FakeListChatModel 返回预设回复 | 配 `DEEPSEEK_API_KEY` 后调 DeepSeek |
| 数据库 | data/mock_data.py 返回假数据 | （本项目不建表，可自行替换） |
| 向量库 | MockVectorStore 内存检索 | 配 `USE_REAL_VECTOR_STORE=true` 后走 Chroma |
| Embedding/Rerank | 假向量/假分数 | 换真实 Embedding / Rerank 模型 |

**切换到 Chroma**：在 `.env` 中设置 `USE_REAL_VECTOR_STORE=true` 即可，文档会自动写入并持久化到 `chroma_db/` 目录。

将来替换真实实现时，只需改对应模块内部，**下游调用方无需改动**。
