"""
报告生成工具
==========
封装"报告生成"场景需要的数据组装能力。

【真实项目】这里应组装报告需要的完整数据（异动数据、行情、归因、研报等）。
【本项目】调用假数据，返回组装好的报告数据。

【场景切换】
调用本工具后，middleware 的 @dynamic_prompt 中间件会检测到
"报告生成"场景，自动把系统提示词切换成"报告生成提示词"，
让 LLM 用报告模板生成正式报告。
"""
from langchain_core.tools import tool

from data.mock_data import query_stock_abnormal, query_fund_info


@tool(description="生成股票异动分析报告所需的完整数据。入参 code 为股票代码（如 600519）。")
def generate_abnormal_report_data(code: str) -> str:
    """
    组装股票异动报告的数据。

    Args:
        code: 股票代码

    Returns:
        str: 报告所需的完整数据（供 LLM 用报告提示词生成正式报告）
    """
    # 查询异动记录
    abnormal_rows = query_stock_abnormal(code)
    if not abnormal_rows:
        return f"未查询到股票 {code} 的异动记录，无法生成报告"

    # 取最新一条异动记录
    row = abnormal_rows[0]

    # 查询基础信息（可选）
    info = query_fund_info(code)
    info_str = ""
    if info:
        info_str = f"\n股票简介：{info['summary']}"

    # 组装报告数据
    return (
        f"股票：{row['name']}({row['code']})\n"
        f"涨跌幅：{row['change_pct']}%\n"
        f"量比：{row['volume_ratio']}\n"
        f"换手率：{row['turnover']}%\n"
        f"成交额：{row['amount']}亿元\n"
        f"异动原因：{row['reason']}\n"
        f"日期：{row['date']}"
        f"{info_str}"
    )
