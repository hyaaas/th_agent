"""
评估模块演示脚本
==============
演示评估（Evals）能力：检索评估 + 答案事实性评估。

运行方式（在项目根目录 th_agent/ 下）：
    python -m app.eval.eval_demo
"""
from app.eval.evaluator import evaluate_retrieval, evaluate_answer_faithfulness
from app.rag.retriever import hybrid_retrieve


def demo_retrieval_eval():
    """
    演示检索评估：计算召回率 + 准确率。

    说明：真实项目中，ground_truth 是人工标注的"标准相关文档"，
    通过对比"检索返回的文档"与"标准相关文档"，量化检索质量。
    """
    print("=" * 40)
    print("【演示一】检索评估（召回率 / 准确率）")

    # 人工标注的标准相关文档（真实项目从评估集读取）
    ground_truth = [
        "贵州茅台2026年三季报显示，营收同比增长15%，净利润同比增长18%，超出市场预期。机构普遍上调目标价至2200元。",
    ]

    # 实际检索结果（走完整混合检索：关键词+向量+RRF+重排）
    retrieved = hybrid_retrieve("贵州茅台业绩怎么样", top_k=3)
    retrieved_contents = [d["content"] for d in retrieved]

    metrics = evaluate_retrieval(ground_truth, retrieved_contents)
    print(f"召回率 recall    = {metrics['recall']}")
    print(f"准确率 precision  = {metrics['precision']}")
    print("=" * 40 + "\n")


def demo_answer_eval():
    """
    演示答案事实性评估（防幻觉）。

    说明：真实项目用 RAGAS 的 faithfulness 指标（LLM 判断答案是否基于上下文），
    本项目用简化规则演示思路。
    """
    print("【演示二】答案事实性评估（防幻觉）")
    context = "贵州茅台2026年三季报显示，营收同比增长15%"
    answer = "贵州茅台三季报营收增长15%，符合预期"

    faithful = evaluate_answer_faithfulness(answer, context)
    print(f"参考资料：{context}")
    print(f"模型回答：{answer}")
    print(f"事实性评估：{'✅ 基于上下文' if faithful else '❌ 疑似幻觉'}")
    print("=" * 40 + "\n")


if __name__ == "__main__":
    demo_retrieval_eval()
    demo_answer_eval()
    print("评估演示完成。")
