"""A minimal MCP stdio server used only by the MCP contract test."""

from mcp.server.mcpserver import MCPServer

server = MCPServer("polaris-test-echo", version="0.0.1")


@server.tool()
def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b


if __name__ == "__main__":
    server.run(transport="stdio")
