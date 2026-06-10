"""
An MCP (Model Context Protocol) server that exposes the knowledge base as tools.

Why bother, when the agents in this repo could just import knowledge_base.py
directly? Because MCP is the "USB-C for tools" idea: instead of every app
hard-wiring its own retrieval, you run one server that speaks a standard protocol,
and any MCP-aware client -- Claude Desktop, an IDE, your own agent -- can discover
and call its tools without bespoke glue. The decoupling is the point: the retrieval
logic lives here, behind a stable interface, and consumers don't care how it works.

This uses the FastMCP helper from the official `mcp` SDK and serves over stdio
(the transport Claude Desktop and most local clients use). Three tools:
  - kb_search(query, k)   : semantic search, returns chunks with scores
  - kb_fetch(chunk_id)    : pull the full text of one chunk by id
  - kb_sources()          : list the source documents

Run it directly (`python mcp_server.py`) and it waits on stdio for a client.
`mcp_client_demo.py` launches it as a subprocess and calls these tools, which is
the easiest way to see it work without wiring up Claude Desktop.

The KB loads an embedding model on startup (downloads ~90 MB the first time), so
the server takes a few seconds to become ready.
"""

from __future__ import annotations

from mcp.server.fastmcp import FastMCP

from knowledge_base import KnowledgeBase

mcp = FastMCP("halyard-kb")
_kb: KnowledgeBase | None = None


def _kb_instance() -> KnowledgeBase:
    global _kb
    if _kb is None:
        _kb = KnowledgeBase()        # builds the index once, on first tool call
    return _kb


@mcp.tool()
def kb_search(query: str, k: int = 4) -> list[dict]:
    """Search the Halyard documentation. Returns the most relevant chunks with a
    similarity score and a chunk_id you can pass to kb_fetch for the full text."""
    hits = _kb_instance().search(query, k=k)
    return [
        {"chunk_id": h.chunk.chunk_id, "source": h.chunk.source,
         "score": round(h.score, 3), "text": h.chunk.text}
        for h in hits
    ]


@mcp.tool()
def kb_fetch(chunk_id: str) -> dict:
    """Fetch the full text of a single chunk by its chunk_id (e.g. 'faq.md#1')."""
    chunk = _kb_instance().fetch(chunk_id)
    if chunk is None:
        return {"error": f"no chunk with id {chunk_id!r}"}
    return {"chunk_id": chunk.chunk_id, "source": chunk.source, "text": chunk.text}


@mcp.tool()
def kb_sources() -> list[str]:
    """List the source documents available in the knowledge base."""
    return _kb_instance().sources()


if __name__ == "__main__":
    mcp.run()        # stdio transport by default
