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
