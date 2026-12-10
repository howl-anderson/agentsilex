"""Demo: use the hosted Floo MCP server over Streamable HTTP.

Floo builds and runs production web apps with your agent: hosting,
Postgres, auth, scheduled jobs and storage, managed through MCP.

Set FLOO_KEY to your Floo API key (see https://getfloo.com/docs/guides/mcp),
then run this file like demo/mcp_demo.py.
"""

import os

from agentsilex import Agent, Runner, Session
from agentsilex.mcp import mcp_tools
from agentsilex.utils import print_dialog_history

server_config = {
    "url": "https://api.getfloo.com/mcp",
    "headers": {"Authorization": f"Bearer {os.environ['FLOO_KEY']}"},
}

tools = mcp_tools(server_config)

print(f"Loaded {len(tools)} tools from Floo MCP server:")
for tool in tools:
    print(f"  - {tool.name}: {tool.description}")
print()

agent = Agent(
    name="Floo Agent",
    model="gemini/gemini-2.0-flash-exp",
    instructions="You are a helpful assistant. Use the provided tools to help the user.",
    tools=tools,  # just like normal tools
)

session = Session()
result = Runner(session).run(agent, "List my Floo apps, then tell me what you found.")

print("Final output:", result.final_output)

print_dialog_history(session)
