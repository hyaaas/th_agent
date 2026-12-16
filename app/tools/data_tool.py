"""
数据查询工具
==========
封装"数据库查询"能力，供 Agent 调用。

【真实项目】这里应调用真实的数据库接口（如 JDBC / MyBatis / SQLAlchemy）。
【本项目】调用 data/mock_data.py 里的假数据函数，格式对齐真实返回。

将来替换成真实数据库时，只需修改本文件的查询实现，
工具签名（工具名、入参、返回格式）保持不变，Agent 无需改动。
"""
from langchain_core.tools import tool

from data.mock_data import query_stock_abnormal, query_fund_info


@tool(description="查询股票异动记录。入参 code 为股票代码（如 600519），不传则查询全部异动记录。")
def get_stock_abnormal(code: str = "") -> str:
    """
    查询股票异动记录工具。

    Args:
        code: 股票代码，空字符串表示查询全部

    Returns:
        str: 异动记录的可读文本（方便 LLM 理解）
    """
    # 调用假数据查询（真实项目：调用数据库）
    rows = query_stock_abnormal(code if code else None)

    if not rows:
        return "未查询到相关异动记录"

    # 把结果 dict 列表转成可读字符串，返回给 LLM
    lines = []
    for r in rows:
        lines.append(
            f"{r['name']}({r['code']}) 涨跌幅{r['change_pct']}% "
            f"量比{r['volume_ratio']} 换手率{r['turnover']}% "
            f"成交额{r['amount']}亿 异动原因:{r['reason']}"
        )
    return "\n".join(lines)


@tool(description="查询基金/股票基础信息。入参 code 为股票代码（如 600519）。")
def get_stock_abnormal(code: str) -> str:
    """
    查询基金/股票基础信息工具。

    Args:
        code: 股票代码

    Returns:
        str: 基础信息的可读文本
    """
    # 调用假数据查询（真实项目：调用数据库）
    info = query_fund_info(code)

    if not info:
        return f"未查询到股票 {code} 的基础信息"

    return (
        f"{info['name']}({info['code']}) 行业:{info['industry']} "
        f"市盈率{info['pe']} 市净率{info['pb']} 总市值{info['market_cap']}亿\n"
        f"简介:{info['summary']}"
    )
