"""
Launch mcp_server.py as a subprocess over stdio, then act as an MCP client:
discover its tools and call them. This runs entirely locally with no API key --
it's the quickest way to confirm the MCP layer works end to end.

What it shows:
  - the handshake (initialize),
  - tool discovery (list_tools) -- the schemas the server advertises,
  - calling kb_sources and kb_search and reading the results back.

This is exactly the protocol an LLM client (Claude Desktop, etc.) speaks to the
same server; the only difference is that here a script drives it instead of a
model. The first call is slow because the server builds the embedding index on
demand.
"""

from __future__ import annotations

import asyncio
import os
import sys

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

HERE = os.path.dirname(os.path.abspath(__file__))


def _text(result) -> str:
    """Pull readable output out of a CallToolResult across SDK versions."""
    if getattr(result, "structuredContent", None):
        return str(result.structuredContent)
    parts = []
    for block in result.content:
        parts.append(getattr(block, "text", str(block)))
    return "\n".join(parts)


async def main() -> None:
    params = StdioServerParameters(
        command=sys.executable,
        args=[os.path.join(HERE, "mcp_server.py")],
        cwd=HERE,
        env={**os.environ, "HF_HUB_DISABLE_SYMLINKS_WARNING": "1",
             "TOKENIZERS_PARALLELISM": "false"},
    )

    print("Starting the MCP server over stdio and connecting...")
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            tools = await session.list_tools()
            print("\nTools the server advertises:")
            for t in tools.tools:
                print(f"  - {t.name}: {t.description.splitlines()[0]}")

            print("\ncall kb_sources():")
            print("  ", _text(await session.call_tool("kb_sources", {})))

            q = "how do I authenticate SqlSource after the 3.0 change?"
            print(f"\ncall kb_search({q!r}, k=2):")
            res = await session.call_tool("kb_search", {"query": q, "k": 2})
            # structuredContent is the clean path; fall back to text otherwise
            sc = getattr(res, "structuredContent", None)
            hits = sc.get("result", sc) if isinstance(sc, dict) else None
            if hits:
                for h in hits:
                    print(f"  {h['score']}  {h['chunk_id']}: {h['text'][:80]}...")
            else:
                print("  ", _text(res))

    print("\nServer shut down cleanly.")


if __name__ == "__main__":
    asyncio.run(main())
