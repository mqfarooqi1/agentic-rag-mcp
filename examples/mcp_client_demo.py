"""
Launch the server as a subprocess over stdio, then act as an MCP client:
discover its tools and call them. Runs entirely locally with no API key -- it's
the quickest way to confirm the MCP layer works end to end.

What it shows:
  - the handshake (initialize),
  - tool discovery (list_tools) -- the names and schemas the server advertises,
  - calling kb_sources and kb_search and reading the results back.

This is exactly the protocol an LLM client (Claude Code, Claude Desktop, ...)
speaks to the same server; the only difference is that a script drives it here
instead of a model. The first search is slow on a fresh machine because the
server downloads the embedding model and builds the index; run
`agentic-rag-mcp index` once and it's fast from then on.

    python examples/mcp_client_demo.py              # the bundled demo docs
    python examples/mcp_client_demo.py ./my-notes   # your own folder
"""

from __future__ import annotations

import asyncio
import json
import os
import sys

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


def payload(result) -> dict:
    """The structured result of a tool call, falling back to its JSON text."""
    structured = getattr(result, "structured_content", None)
    if isinstance(structured, dict):
        return structured
    for block in result.content:
        text = getattr(block, "text", None)
        if text:
            return json.loads(text)
    raise RuntimeError("the tool returned no readable content")


async def main(docs: str | None) -> None:
    args = ["-m", "agentic_rag_mcp", "serve"] + (["--docs", docs] if docs else [])
    params = StdioServerParameters(
        command=sys.executable,
        args=args,
        env={**os.environ, "HF_HUB_DISABLE_SYMLINKS_WARNING": "1"},
    )

    print("Starting the MCP server over stdio and connecting...")
    async with stdio_client(params) as (read, write), ClientSession(read, write) as session:
        init = await session.initialize()
        print(f"Connected to {init.server_info.name} {init.server_info.version}")

        tools = await session.list_tools()
        print("\nTools the server advertises:")
        for t in tools.tools:
            print(f"  - {t.name}: {(t.description or '').splitlines()[0]}")

        sources = payload(await session.call_tool("kb_sources", {}))
        print(f"\nkb_sources(): {sources['documents']} documents, "
              f"{sources['chunks']} chunks")
        for s in sources["sources"]:
            print(f"   {s}")

        q = "how do I authenticate SqlSource after the 3.0 change?"
        print(f"\nkb_search({q!r}, k=2):")
        found = payload(await session.call_tool("kb_search", {"query": q, "k": 2}))
        for hit in found["results"]:
            print(f"  {hit['score']:.3f}  {hit['chunk_id']}: {hit['text'][:70]}...")

    print("\nServer shut down cleanly.")


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1] if len(sys.argv) > 1 else None))
