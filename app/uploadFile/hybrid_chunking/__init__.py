"""多策略协同切分包。

把"结构切分 + 语义切分 + 表格切分 + 多模态 + 父子切分"五种策略
协同起来，处理含标题/段落/表格/图片的文档（如金融研报）。

对外统一入口：hybrid_chunk()
"""
from app.uploadFile.hybrid_chunking.orchestrator import hybrid_chunk

__all__ = ["hybrid_chunk"]
