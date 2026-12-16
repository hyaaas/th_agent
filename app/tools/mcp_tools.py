"""
MCP 工具加载模块
================
通过 langchain-mcp-adapters 把外部 MCP Server（如搜索引擎）的工具
加载成 LangChain 工具，供 create_agent 使用。

【为什么用 MCP】
搜索引擎、数据库、外部 API 等能力，各家都提供 MCP Server，
用统一协议接入，不用为每个厂商写一套对接代码。

【传输方式】
- http：远程托管的 MCP server（本项目默认，百度搜索走远程）
- stdio：本地子进程启动 MCP server（备用）

【异步说明】
client.get_tools() 是异步的（MCP 底层是异步 I/O），本函数保留 async，
由调用方决定 await 或 asyncio.run（见 react_agent.py 的 __init__）。
"""
from app.core.config import config
from app.observability.tracer import logger


async def load_search_tools():
    """
    加载搜索引擎 MCP 工具（百度搜索等，默认远程 http 方式）。

    Returns:
        LangChain 工具列表，可直接传给 create_agent(tools=[...])。
    """
    # 延迟 import：只有真正启用 MCP 搜索时才加载依赖（与项目其他可选依赖风格一致）
    from langchain_mcp_adapters.client import MultiServerMCPClient

    servers = {}

    if config.MCP_SEARCH_TRANSPORT == "http":
        # 远程托管的 MCP server（streamable http）
        server_config = {
            "transport": "http",
            "url": config.MCP_SEARCH_URL,
        }
        # 有鉴权 key 时带上请求头
        if config.MCP_SEARCH_API_KEY:
            server_config["headers"] = {"Authorization": f"Bearer {config.MCP_SEARCH_API_KEY}"}
        servers["baidu_search"] = server_config
    else:
        # 本地子进程方式（stdio），备用
        servers["baidu_search"] = {
            "transport": "stdio",
            "command": config.MCP_SEARCH_COMMAND,
            "args": config.MCP_SEARCH_ARGS,
        }

    client = MultiServerMCPClient(servers)
    tools = await client.get_tools()
    logger.info(f"[mcp] 加载搜索引擎工具完成，共 {len(tools)} 个")
    return tools
