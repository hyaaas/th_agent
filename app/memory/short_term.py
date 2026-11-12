"""
短期记忆说明
===========
短期记忆 = 当前会话的消息列表，存内存，会话结束即清。

【本项目已改用 LangGraph checkpointer 实现，不再使用本文件的类】
- 短期记忆的本质就是 LangGraph 的 state["messages"]（会话的消息列表）
- 它天然就是 LLM 的 prompt 输入，不需要"单独存储 + 再取出融合"
- 由 react_agent.py 里的 InMemorySaver checkpointer 按 thread_id 自动累积维护

之前这里有一个 ShortTermMemory 类（add/get_all/get_recent/clear），
但它 add 进去的消息从没被传回给 LLM，是"孤岛"，已删除。

【真实项目的短期记忆选型】
- 单机单进程：进程内 list 或 InMemorySaver（本项目）
- 多实例 / 需重启不丢：Redis session store、SqliteSaver、PostgresSaver
- 注意：无论存哪，"喂 LLM 前"都要过上下文治理（超阈值自动摘要压缩，见 react_agent.py 注册的 SummarizationMiddleware）
"""
