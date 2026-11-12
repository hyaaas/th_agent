"""
敏感信息脱敏（企业级）
====================
玩具级做法是三个写死的正则替换。企业级是：

1. 配置驱动的规则表：新增脱敏类型只需在表里加一行，不改主逻辑。
2. 多种脱敏方式：掩码（保留首尾）、整体替换、假名化等，按需选择。
3. 精确边界匹配：用负向前瞻/后瞻，避免把身份证的一部分误判成手机号。
4. 可插拔：预留接入专业脱敏引擎（微软 Presidio，金融/医疗常用）的接口，
   做 NER 级实体识别（人名/机构/金额/地址等），比正则覆盖更全。

金融场景脱敏是合规刚需：敏感数据进 LLM 前脱敏、出 LLM 后也脱敏。

【当前规则覆盖】手机号 / 身份证 / 银行卡 / 邮箱 / 统一社会信用代码 /
护照号 / 港澳台通行证 / 车牌号 / 资金账号 / 交易密码。
【正则无法覆盖】人名、机构名、精确地址、金额等需 NER 级实体识别，
留给 Presidio（USE_PRESIDIO=True 时启用）或专业脱敏引擎处理。
"""
import re
from typing import List, Dict, Callable


# ==================== 脱敏处理器（每种脱敏方式一个函数） ====================

def _mask_keep_edges(s: str, head: int, tail: int) -> str:
    """通用掩码：保留前 head 后 tail 位，中间打星"""
    return s[:head] + "*" * max(len(s) - head - tail, 4) + s[-tail:]


def _mask_phone(m: re.Match) -> str:
    """手机号：保留前3后4，中间打星（138****5678）"""
    return _mask_keep_edges(m.group(), 3, 4)


def _mask_id_card(m: re.Match) -> str:
    """身份证：保留前6后4，中间打星（110101********1234）"""
    return _mask_keep_edges(m.group(), 6, 4)


def _replace_all(replacement: str) -> Callable[[re.Match], str]:
    """整体替换：返回固定占位文本（如 [银行卡号]）"""
    return lambda m: replacement


def _mask_account(m: re.Match) -> str:
    """资金账号：保留关键词（group1），数字部分掩码保留首尾各 2 位（group2）"""
    keyword = m.group(1)
    digits = m.group(2)
    return f"{keyword}{_mask_keep_edges(digits, 2, 2)}"


def _mask_password(m: re.Match) -> str:
    """密码：保留关键词（group1），密码值整体替换（不泄露任何一位）"""
    return f"{m.group(1)}[密码]"


# ==================== 脱敏规则表（配置驱动，可扩展） ====================
# 每条规则：type(类型) + pattern(正则) + handler(脱敏处理器)
# 新增脱敏类型：在表里加一行即可，无需修改脱敏主逻辑
SENSITIVE_RULES: List[Dict] = [
    {
        "type": "手机号",
        # 负向前瞻/后瞻：确保 11 位是独立数字，不误伤更长数字串的一部分
        "pattern": r"(?<!\d)1[3-9]\d{9}(?!\d)",
        "handler": _mask_phone,
    },
    {
        "type": "身份证",
        "pattern": r"(?<!\d)\d{17}[\dXx](?!\d)",
        "handler": _mask_id_card,
    },
    {
        "type": "银行卡",
        "pattern": r"(?<!\d)\d{16,19}(?!\d)",
        "handler": _replace_all("[银行卡号]"),
    },
    {
        "type": "邮箱",
        "pattern": r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}",
        "handler": _replace_all("[邮箱]"),
    },
    {
        "type": "统一社会信用代码",
        # 18 位：数字 + 大写字母，剔除 I/O/S/V/Z（国标 GB 32100 字符集）
        "pattern": r"(?<![0-9A-Z])[0-9A-HJ-NPQRTUWXY]{18}(?![0-9A-Z])",
        "handler": _replace_all("[统一社会信用代码]"),
    },
    {
        "type": "护照号",
        # 中国护照：E/G 普通、D 外交、S 公务，前缀字母 + 8 位数字。
        # 注意不含 C/L：C 是港澳通行证、L 是台湾通行证，由下一条规则处理
        "pattern": r"(?<![A-Za-z0-9])[EGDS][0-9]{8}(?![0-9])",
        "handler": _replace_all("[护照号]"),
    },
    {
        "type": "港澳台通行证",
        # C 港澳通行证、L 台湾通行证，前缀字母 + 8 位数字
        "pattern": r"(?<![A-Za-z0-9])[CL][0-9]{8}(?![0-9])",
        "handler": _replace_all("[通行证号]"),
    },
    {
        "type": "车牌号",
        # 省简称 + 字母 + 5~6 位字母数字（覆盖普通牌与新能源牌）
        "pattern": r"[京津沪渝冀豫云辽黑湘皖鲁新苏浙赣鄂桂甘晋蒙陕吉闽贵粤青藏川宁琼使领][A-Z][A-Z0-9]{5,6}",
        "handler": _replace_all("[车牌号]"),
    },
    {
        "type": "资金账号",
        # 关键词引导：保留关键词，掩码其后 6~16 位数字（资金账号/证券账户/基金账号等）
        "pattern": r"(资金账号|证券账号|基金账号|股东账号|客户号|交易账号|TA账户|账户号)\s*[:：]?\s*(\d{6,16})",
        "handler": _mask_account,
    },
    {
        "type": "交易密码",
        # 关键词引导：保留关键词，密码值整体替换（密码绝不打星泄露任何一位）
        "pattern": r"(交易密码|登录密码|支付密码|查询密码|密码|password|pwd|pin)\s*[:：=是]?\s*([A-Za-z0-9]{6,20})",
        "handler": _mask_password,
    },
]


# ==================== 可选：专业脱敏引擎接口（微软 Presidio） ====================
# 设 True 后走 Presidio（NER 级实体识别），需 pip install presidio-analyzer presidio-anonymizer
USE_PRESIDIO = False


def _mask_with_presidio(text: str) -> str:
    """
    用 Presidio 做 NER 级脱敏。

    能识别正则难覆盖的实体：人名、机构名、金额、地址等。
    金融/医疗行业常用，需额外安装依赖。
    """
    from presidio_analyzer import AnalyzerEngine
    from presidio_anonymizer import AnonymizerEngine

    analyzer = AnalyzerEngine()
    anonymizer = AnonymizerEngine()
    results = analyzer.analyze(text=text, language="zh")
    return anonymizer.anonymize(text=text, analyzer_results=results).text


def mask_sensitive(text: str) -> str:
    """
    脱敏入口：遍历规则表，逐个脱敏。

    Args:
        text: 原始文本

    Returns:
        str: 脱敏后的文本
    """
    if not text:
        return text

    # 启用专业引擎则走 Presidio
    if USE_PRESIDIO:
        return _mask_with_presidio(text)

    # 默认走内置规则表
    for rule in SENSITIVE_RULES:
        text = re.sub(rule["pattern"], rule["handler"], text)
    return text
