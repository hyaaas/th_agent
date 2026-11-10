"""
评估模块
======
Agent / RAG 的评估：检索评估 + 答案评估。

【为什么需要评估】
没有评估，就无法量化"做到最精没有"；改了 prompt/模型后也无法判断是否退化。

【真实项目】用 RAGAS 等框架，建立评估集，量化：
- 检索召回率 / 准确率
- 答案的事实性 / 相关性
- 幻觉率

【本项目】提供评估框架骨架，演示核心指标的计算思路。
"""
from typing import List, Dict


def evaluate_retrieval(ground_truth_docs: List[str], retrieved_docs: List[str]) -> Dict:
    """
    检索评估：计算召回率和准确率。

    Args:
        ground_truth_docs: 标准答案文档（人工标注的相关文档）
        retrieved_docs: 实际检索返回的文档

    Returns:
        Dict: {"recall": 召回率, "precision": 准确率}
    """
    gt_set = set(ground_truth_docs)
    ret_set = set(retrieved_docs)

    # 命中的相关文档数
    hit = len(gt_set & ret_set)

    # 召回率 = 命中的相关文档 / 所有相关文档
    recall = hit / len(gt_set) if gt_set else 0.0
    # 准确率 = 命中的相关文档 / 检索返回的文档
    precision = hit / len(ret_set) if ret_set else 0.0

    return {"recall": round(recall, 3), "precision": round(precision, 3)}


def evaluate_answer_faithfulness(answer: str, context: str) -> bool:
    """
    答案事实性评估（简化版）：检查答案是否基于上下文（防幻觉）。

    真实项目：用 LLM 或专门的幻觉检测模型判断。
    本项目：简化演示，检查答案是否引用了上下文中的关键内容。

    Args:
        answer: 模型回答
        context: 参考资料

    Returns:
        bool: True 表示答案基本基于上下文（未明显幻觉）
    """
    # 简化：检查答案里是否出现了上下文的关键词
    # 真实项目：用 RAGAS 的 faithfulness 指标（LLM 判断）
    if not context:
        return True
    # 取上下文前 10 个字作为关键词（简化演示）
    keyword = context[:10]
    return keyword in answer


def run_evaluation(test_cases: List[Dict]) -> Dict:
    """
    运行评估：遍历测试用例，统计指标。

    Args:
        test_cases: 测试用例列表，每条含 question + ground_truth

    Returns:
        Dict: 汇总评估结果
    """
    results = []
    for case in test_cases:
        # 这里应调用实际的检索 + 生成，本项目留作骨架
        # retrieved = hybrid_retrieve(case["question"])
        # answer = agent.run(case["question"])
        results.append({"question": case["question"], "status": "pending"})

    return {"total": len(results), "results": results}
