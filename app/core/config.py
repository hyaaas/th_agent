"""
配置模块
=======
集中管理整个项目的配置项，从环境变量读取。

DeepSeek 的 API Key 通过 .env 文件或环境变量配置。
使用方式：
    from app.core.config import config
    config.DEEPSEEK_MODEL   # 获取模型名
    config.use_mock         # 判断是否处于 Mock 模式
"""
import os
from pathlib import Path

from dotenv import load_dotenv

# 项目根目录（th_agent/）
# Path(__file__).resolve().parents[2]：
#   config.py 位于 app/core/ 下，向上两级即项目根目录
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# 加载项目根目录下的 .env 文件
# 若文件不存在则静默跳过（不影响无 .env 时使用环境变量）
load_dotenv(PROJECT_ROOT / ".env")


class Config:
    """全局配置类：所有配置项集中在这里，方便统一管理"""

    # ---------- DeepSeek 大模型配置 ----------
    # API Key：从环境变量读取，未配置则为空字符串
    DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")
    # DeepSeek 的 OpenAI 兼容接口地址
    DEEPSEEK_BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
    # 模型名称
    DEEPSEEK_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")

    # ---------- 向量库配置 ----------
    # 是否使用真实向量库（Chroma）。
    # true  → 使用 Chroma（需已安装 langchain-chroma，黑马环境已装）
    # false → 使用内存 Mock 向量库（默认，无需任何依赖）
    USE_REAL_VECTOR_STORE = os.getenv("USE_REAL_VECTOR_STORE", "false").lower() in ("true", "1", "yes")

    # Chroma 持久化目录（相对项目根目录）
    CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "chroma_db")

    # Chroma 集合名（一个集合相当于一张"向量表"）
    CHROMA_COLLECTION_NAME = os.getenv("CHROMA_COLLECTION_NAME", "th_agent")

    # 长期记忆集合名（与文档集合分开，避免知识文档和用户记忆混在一起）
    CHROMA_MEMORY_COLLECTION_NAME = os.getenv("CHROMA_MEMORY_COLLECTION_NAME", "th_agent_memory")

    # ---------- Embedding 向量模型配置 ----------
    # 是否使用真实 Embedding 模型。
    # true  → 使用 OpenAI 兼容的 Embedding 接口（需配 EMBEDDING_API_KEY）
    # false → 使用 MockEmbeddings（MD5 伪向量，无需 key，默认）
    USE_REAL_EMBEDDING = os.getenv("USE_REAL_EMBEDDING", "false").lower() in ("true", "1", "yes")

    # OpenAI 兼容的 Embedding 接口地址（如 SiliconFlow / 智谱 / Qwen，留空走 OpenAI 默认）
    EMBEDDING_BASE_URL = os.getenv("EMBEDDING_BASE_URL", "")

    # Embedding 模型名（按所用服务商填，如 text-embedding-3-small / BAAI/bge-large-zh-v1.5）
    EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")

    # Embedding API Key（与 DEEPSEEK_API_KEY 可不同；DeepSeek 本身不提供 embedding 接口）
    EMBEDDING_API_KEY = os.getenv("EMBEDDING_API_KEY", "")

    # ---------- 文档上传配置 ----------
    # 上传文档的落盘目录（绝对路径）
    UPLOAD_DIR = os.getenv("UPLOAD_DIR", str(PROJECT_ROOT / "uploads"))

    # ---------- MCP 搜索引擎配置 ----------
    # 是否启用 MCP 搜索（true 才加载，避免无 server 时启动失败）
    ENABLE_MCP_SEARCH = os.getenv("ENABLE_MCP_SEARCH", "false").lower() in ("true", "1", "yes")

    # 传输方式：http（远程托管 server，默认）或 stdio（本地子进程）
    MCP_SEARCH_TRANSPORT = os.getenv("MCP_SEARCH_TRANSPORT", "http")

    # http 方式：远程 MCP server 地址 + 鉴权头（如百度搜索 MCP）
    MCP_SEARCH_URL = os.getenv("MCP_SEARCH_URL", "")
    MCP_SEARCH_API_KEY = os.getenv("MCP_SEARCH_API_KEY", "")

    # stdio 方式（备用）：本地子进程启动命令和参数
    MCP_SEARCH_COMMAND = os.getenv("MCP_SEARCH_COMMAND", "npx")
    MCP_SEARCH_ARGS = [a for a in os.getenv("MCP_SEARCH_ARGS", "").split(",") if a]

    # ---------- JWT 认证配置 ----------
    # 签名密钥：真实项目从密钥管理系统（如 Vault/KMS）读取，绝不能硬编码
    JWT_SECRET = os.getenv("JWT_SECRET", "change-me-in-production")
    # 签名算法（HS256 为对称加密，生产常用 RS256 非对称）
    JWT_ALGORITHM = os.getenv("JWT_ALGORITHM", "HS256")
    # token 有效期（分钟）
    JWT_EXPIRE_MINUTES = int(os.getenv("JWT_EXPIRE_MINUTES", "60"))

    # ---------- 可观测配置 ----------
    # 是否启用真实上报（LangSmith）。
    # true  → 上报到 LangSmith（需安装 langsmith 包）
    # false → 使用 NoopTracer（空实现，零依赖，默认）
    ENABLE_TRACING = os.getenv("ENABLE_TRACING", "false").lower() in ("true", "1", "yes")

    # ---------- 是否启用 Mock 模式 ----------
    @property
    def use_mock(self) -> bool:
        """
        判断是否使用 Mock 模式。

        当未配置 API Key 时自动切换为 Mock 模式：
        整个 Agent 流程用假数据跑通，不真正调用 DeepSeek，
        这样面试演示时即使没有 Key 也能稳定运行。

        Returns:
            bool: True 表示 Mock 模式，False 表示真实调用
        """
        return not bool(self.DEEPSEEK_API_KEY)


# 全局唯一的配置实例，其他模块直接 import 使用
config = Config()
