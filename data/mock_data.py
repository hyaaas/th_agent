"""
假数据模块（Mock Data）
======================
模拟"数据库查询"和"向量库检索"的返回结果。

【为什么需要这个模块】
本项目不真实建表、不装向量库（如 Chroma / Milvus），
所以所有"需要查数据库 / 查向量库"的地方，都用这里的假数据返回。
这样整个 Agent 流程能跑通，又不需要真实的数据源。

【关键约定】
返回的数据格式，必须对齐真实数据库/向量库的标准返回格式，
将来替换成真实实现时，下游调用方无需任何改动。

本模块包含三类假数据：
1. 股票异动数据      —— 模拟"风险中心数据库"查询结果（对应【报告生成】场景）
2. 基金/股票基础信息 —— 模拟"投研数据"查询结果（对应【投研问答】场景）
3. 研报文档          —— 模拟"向量库"检索结果（对应【RAG】场景）
"""
from typing import List, Dict, Optional


# =====================================================================
# 一、股票异动数据（模拟数据库表：stock_abnormal 股票异动表）
# 字段说明：
#   code          股票代码
#   name          股票名称
#   change_pct    涨跌幅（%）
#   volume_ratio  量比
#   turnover      换手率（%）
#   amount        成交额（亿元）
#   reason        异动原因
#   date          异动日期
# =====================================================================
STOCK_ABNORMAL_DATA: List[Dict] = [
    {
        "code": "600519",
        "name": "贵州茅台",
        "change_pct": 3.25,
        "volume_ratio": 1.82,
        "turnover": 0.91,
        "amount": 85.6,
        "reason": "三季报业绩超预期，机构上调目标价",
        "date": "2026-11-10",
    },
    {
        "code": "300750",
        "name": "宁德时代",
        "change_pct": -2.15,
        "volume_ratio": 0.68,
        "turnover": 1.45,
        "amount": 62.3,
        "reason": "锂价下跌叠加行业竞争加剧，资金流出",
        "date": "2026-11-10",
    },
    {
        "code": "601318",
        "name": "中国平安",
        "change_pct": 5.08,
        "volume_ratio": 2.35,
        "turnover": 1.12,
        "amount": 95.8,
        "reason": "保险板块整体走强，公司回购股份提振信心",
        "date": "2026-11-10",
    },
]


# =====================================================================
# 二、基金/股票基础信息（模拟投研数据表）
# 字段说明：
#   code        股票代码
#   name        股票名称
#   industry    所属行业
#   pe          市盈率
#   pb          市净率
#   market_cap  总市值（亿元）
#   summary     一句话简介
# =====================================================================
FUND_INFO_DATA: Dict[str, Dict] = {
    "600519": {
        "code": "600519",
        "name": "贵州茅台",
        "industry": "食品饮料",
        "pe": 28.5,
        "pb": 8.2,
        "market_cap": 21000,
        "summary": "白酒行业龙头，高端白酒市占率第一，盈利能力强，现金流充沛。",
    },
    "300750": {
        "code": "300750",
        "name": "宁德时代",
        "industry": "电力设备",
        "pe": 22.1,
        "pb": 4.5,
        "market_cap": 9800,
        "summary": "动力电池全球龙头，市占率连续多年第一，技术壁垒高。",
    },
    "601318": {
        "code": "601318",
        "name": "中国平安",
        "industry": "非银金融",
        "pe": 9.8,
        "pb": 1.1,
        "market_cap": 11500,
        "summary": "综合金融集团龙头，保险+银行+资管多业务协同。",
    },
}


# =====================================================================
# 三、研报文档（模拟向量库中的知识库文档）
# 每条文档含 content（正文）+ metadata（元数据），
# 模拟向量库检索返回的标准格式。
# =====================================================================
RESEARCH_DOCS: List[Dict] = [
    {
        "content": "贵州茅台2026年三季报显示，营收同比增长15%，净利润同比增长18%，"
                   "超出市场预期。机构普遍上调目标价至2200元。",
        "metadata": {"code": "600519", "source": "券商研报", "date": "2026-10-30"},
    },
    {
        "content": "动力电池行业进入产能出清阶段，龙头集中度进一步提升。"
                   "宁德时代凭借成本和技术优势，市占率有望继续提升。",
        "metadata": {"code": "300750", "source": "行业报告", "date": "2026-11-01"},
    },
    {
        "content": "保险行业负债端持续改善，资产端受益于权益市场回暖。"
                   "中国平安作为行业龙头，NBV增速转正。",
        "metadata": {"code": "601318", "source": "券商研报", "date": "2026-11-05"},
    },
]


# =====================================================================
# 以下函数模拟"数据库查询"和"向量库检索"的真实接口
# 返回格式对齐真实实现，将来替换时下游调用方无需改动
# =====================================================================

def query_stock_abnormal(code: Optional[str] = None) -> List[Dict]:
    """
    模拟数据库查询：查询股票异动记录。

    Args:
        code: 股票代码，None 表示查询全部异动记录

    Returns:
        List[Dict]: 异动记录列表（对齐真实 DB 返回格式：list[dict]）
    """
    if code is None:
        # 查询全部
        return STOCK_ABNORMAL_DATA
    # 按代码过滤
    return [row for row in STOCK_ABNORMAL_DATA if row["code"] == code]


def query_fund_info(code: str) -> Optional[Dict]:
    """
    模拟数据库查询：查询基金/股票基础信息。

    Args:
        code: 股票代码

    Returns:
        Dict: 基础信息；查询不到返回 None
    """
    return FUND_INFO_DATA.get(code)


def search_research_docs(query: str, top_k: int = 3) -> List[Dict]:
    """
    模拟向量库检索：根据 query 检索相关研报文档。

    【说明】真实实现应该是：
        1. query 向量化（embed_query）
        2. 在向量库中做相似度检索
        3. 返回 top_k 条最相似的文档
    本项目把"向量检索"这一步 mock 掉，用简单关键词匹配模拟"语义检索"效果。

    Args:
        query: 查询文本
        top_k: 返回条数

    Returns:
        List[Dict]: 文档列表，每条含 content + metadata（对齐真实向量库返回格式）
    """
    # 简单关键词匹配，模拟"语义检索"的效果
    results = []
    for doc in RESEARCH_DOCS:
        # 用股票代码或名称做简单匹配（真实场景是向量相似度）
        if doc["metadata"]["code"] in query or doc["content"][:4] in query:
            results.append(doc)
    # 匹配不到就返回前 top_k 条（模拟兜底）
    return results[:top_k] if results else RESEARCH_DOCS[:top_k]
