import asyncio
import logging

from langchain_core.tools import BaseTool
from langchain_mcp_adapters.client import MultiServerMCPClient

logger = logging.getLogger(__name__)

_BANK_URL = "http://127.0.0.1:8000/mcp"


async def load_mcp_tools() -> list[BaseTool]:
    mcp_client = MultiServerMCPClient(
        {"bank": {"transport": "streamable_http", "url": _BANK_URL}}
    )
    try:
        async with asyncio.timeout(5):
            mcp_tools = await mcp_client.get_tools()
    except Exception as exc:
        logger.warning(
            "MCP недоступен (%s); доступен только rag_search", type(exc).__name__
        )
        return []
    return mcp_tools
