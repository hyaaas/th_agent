"""集中管理应用配置。"""
import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")


def _bool(name: str, default: str = "false") -> bool:
    return os.getenv(name, default).strip().lower() in {"1", "true", "yes", "on"}


class Config:
    APP_ENV = os.getenv("APP_ENV", "development").strip().lower()

    DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")
    DEEPSEEK_BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
    DEEPSEEK_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")

    # Agent checkpoint：development 默认 SQLite 持久化；生产多实例推荐 PostgreSQL。
    CHECKPOINTER_BACKEND = os.getenv(
        "CHECKPOINTER_BACKEND", "sqlite" if APP_ENV != "test" else "inmemory"
    ).strip().lower()
    DATABASE_URL = os.getenv("DATABASE_URL", "")
    SQLITE_DB_PATH = Path(os.getenv("SQLITE_DB_PATH", str(PROJECT_ROOT / "data" / "th_agent.sqlite3")))
    SESSION_DB_PATH = Path(os.getenv("SESSION_DB_PATH", str(PROJECT_ROOT / "data" / "sessions.sqlite3")))

    USE_REAL_VECTOR_STORE = _bool("USE_REAL_VECTOR_STORE")
    CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", str(PROJECT_ROOT / "chroma_db"))
    CHROMA_COLLECTION_NAME = os.getenv("CHROMA_COLLECTION_NAME", "th_agent")
    CHROMA_MEMORY_COLLECTION_NAME = os.getenv("CHROMA_MEMORY_COLLECTION_NAME", "th_agent_memory")

    USE_REAL_EMBEDDING = _bool("USE_REAL_EMBEDDING")
    EMBEDDING_BASE_URL = os.getenv("EMBEDDING_BASE_URL", "")
    EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3")
    EMBEDDING_API_KEY = os.getenv("EMBEDDING_API_KEY", "")

    MEMORY_STORE_BACKEND = os.getenv("MEMORY_STORE_BACKEND", "sqlite").strip().lower()
    MEMORY_DB_PATH = Path(os.getenv("MEMORY_DB_PATH", str(PROJECT_ROOT / "data" / "memories.sqlite3")))
    ENABLE_LONG_TERM_MEMORY = _bool("ENABLE_LONG_TERM_MEMORY", "true")
    MEMORY_TOP_K = max(1, int(os.getenv("MEMORY_TOP_K", "5")))
    MEMORY_SIMILARITY_THRESHOLD = float(os.getenv("MEMORY_SIMILARITY_THRESHOLD", "0.88"))

    CONTEXT_WINDOW_TOKENS = max(2048, int(os.getenv("CONTEXT_WINDOW_TOKENS", "32768")))
    MAX_OUTPUT_TOKENS = max(256, int(os.getenv("MAX_OUTPUT_TOKENS", "4096")))
    CONTEXT_RESERVE_TOKENS = max(128, int(os.getenv("CONTEXT_RESERVE_TOKENS", "1024")))
    TOKENIZER_MODEL = os.getenv("TOKENIZER_MODEL", "gpt-4o")
    MAX_TOOL_RESULT_TOKENS = max(256, int(os.getenv("MAX_TOOL_RESULT_TOKENS", "3000")))
    SUMMARY_TRIGGER_TOKENS = max(512, int(os.getenv("SUMMARY_TRIGGER_TOKENS", "12000")))
    SUMMARY_KEEP_MESSAGES = max(4, int(os.getenv("SUMMARY_KEEP_MESSAGES", "12")))

    UPLOAD_DIR = Path(os.getenv("UPLOAD_DIR", str(PROJECT_ROOT / "uploads")))
    MAX_UPLOAD_BYTES = max(1024, int(os.getenv("MAX_UPLOAD_BYTES", str(20 * 1024 * 1024))))

    ENABLE_MCP_SEARCH = _bool("ENABLE_MCP_SEARCH")
    MCP_SEARCH_TRANSPORT = os.getenv("MCP_SEARCH_TRANSPORT", "http")
    MCP_SEARCH_URL = os.getenv("MCP_SEARCH_URL", "")
    MCP_SEARCH_API_KEY = os.getenv("MCP_SEARCH_API_KEY", "")
    MCP_SEARCH_COMMAND = os.getenv("MCP_SEARCH_COMMAND", "npx")
    MCP_SEARCH_ARGS = [a for a in os.getenv("MCP_SEARCH_ARGS", "").split(",") if a]

    JWT_SECRET = os.getenv("JWT_SECRET", "change-me-in-production")
    JWT_ALGORITHM = os.getenv("JWT_ALGORITHM", "HS256")
    JWT_EXPIRE_MINUTES = int(os.getenv("JWT_EXPIRE_MINUTES", "60"))

    ENABLE_TRACING = _bool("ENABLE_TRACING")

    @property
    def use_mock(self) -> bool:
        return not bool(self.DEEPSEEK_API_KEY)

    def validate(self) -> None:
        if self.CHECKPOINTER_BACKEND not in {"inmemory", "sqlite", "postgres"}:
            raise ValueError("CHECKPOINTER_BACKEND 仅支持 inmemory/sqlite/postgres")
        if self.CHECKPOINTER_BACKEND == "postgres" and not self.DATABASE_URL:
            raise ValueError("使用 postgres Checkpointer 时必须配置 DATABASE_URL")
        if self.MEMORY_STORE_BACKEND not in {"sqlite", "chroma", "memory"}:
            raise ValueError("MEMORY_STORE_BACKEND 仅支持 sqlite/chroma/memory")
        if self.JWT_ALGORITHM not in {"HS256", "HS384", "HS512"}:
            raise ValueError("当前实现仅支持 HMAC JWT 算法：HS256/HS384/HS512")
        if (self.MEMORY_STORE_BACKEND == "chroma" or self.USE_REAL_VECTOR_STORE) and (
            not self.USE_REAL_EMBEDDING or not self.EMBEDDING_API_KEY
        ):
            raise ValueError("Chroma 向量存储必须启用真实 Embedding 并配置 EMBEDDING_API_KEY")
        if self.CONTEXT_RESERVE_TOKENS + self.MAX_OUTPUT_TOKENS >= self.CONTEXT_WINDOW_TOKENS:
            raise ValueError("MAX_OUTPUT_TOKENS + CONTEXT_RESERVE_TOKENS 必须小于 CONTEXT_WINDOW_TOKENS")
        if self.JWT_ALGORITHM not in {"HS256", "HS384", "HS512"}:
            raise ValueError("当前实现仅支持 HMAC JWT 算法：HS256/HS384/HS512")
        if self.APP_ENV == "production" and (
            self.JWT_SECRET.startswith("replace-with-") or len(self.JWT_SECRET) < 32
        ):
            raise ValueError("生产环境 JWT_SECRET 必须是至少 32 个字符的强随机密钥")


config = Config()
