import asyncio
from contextlib import asynccontextmanager
from typing import Callable, List
import json

from mcp import ClientSession, StdioServerParameters
from mcp import types as mcp_types
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamablehttp_client

from agentsilex.function_tool import FunctionTool


def mcp_tool_as_function_tool(mcp_tool: mcp_types.Tool, func: Callable) -> FunctionTool:
    return FunctionTool(
        name=mcp_tool.name,
        description=mcp_tool.description,
        function=func,
        parameters_specification=mcp_tool.inputSchema,
    )


class MCPTools:
    """Tools from an MCP server over stdio or Streamable HTTP.

    Stdio servers are configured with ``command``/``args`` (as before);
    remote servers with ``url`` and optional ``headers``, e.g.::

        {"url": "https://api.getfloo.com/mcp",
         "headers": {"Authorization": "Bearer <api-key>"}}
    """

    def __init__(self, server_parameters: dict):
        if "url" in server_parameters:
            self.url = server_parameters["url"]
            self.headers = server_parameters.get("headers")
            self.server_params = None
        else:
            self.url = None
            self.headers = None
            self.server_params = StdioServerParameters(**server_parameters)
        self.tools = None

    @asynccontextmanager
    async def _session(self):
        if self.url is not None:
            async with streamablehttp_client(self.url, headers=self.headers) as (
                read,
                write,
                _,
            ):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    yield session
        else:
            async with stdio_client(self.server_params) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    yield session

    def get_tools(self) -> List[FunctionTool]:
        if not self.tools:
            mcp_tools = self._get_mcp_tools()
            self.tools = self._build_mcp_func(mcp_tools)

        return self.tools

    def _get_mcp_tools(self) -> List[mcp_types.Tool]:
        async def run():
            async with self._session() as session:
                tools = await session.list_tools()
                return tools.tools

        return asyncio.run(run())

    def _build_mcp_func(self, mcp_tools: List[mcp_types.Tool]) -> List[FunctionTool]:
        def func_maker(mcp_tool: mcp_types.Tool) -> FunctionTool:
            def wrapper(**kwargs):
                async def run():
                    async with self._session() as session:
                        result = await session.call_tool(mcp_tool.name, kwargs)
                        return result

                return asyncio.run(run())

            return mcp_tool_as_function_tool(mcp_tool, wrapper)

        return [func_maker(name) for name in mcp_tools]


def mcp_tools(server_params) -> List[FunctionTool]:
    mcp_tools_instance = MCPTools(server_params)
    return mcp_tools_instance.get_tools()


def mcp_tool_from_config(config_path: str):
    with open(config_path) as f:
        config = json.load(f)

    # Support both direct format and Claude Desktop format
    if "mcpServers" in config:
        config = config["mcpServers"]

    return mcp_tools(config)
