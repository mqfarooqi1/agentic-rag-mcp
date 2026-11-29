"""
An MCP server that exposes a folder of documents as search tools.

Why bother, when the agents in this package could import the knowledge base
directly? Because MCP is the "USB-C for tools" idea: instead of every app
hard-wiring its own retrieval, one server speaks a standard protocol, and any
MCP client - Claude Code, Claude Desktop, an IDE, your own agent - can discover
and call its tools without bespoke glue. The retrieval logic lives here, behind
a stable interface, and the client does not care how it works.

It also means the client does the agentic part. Give Claude these tools and it
searches, notices a gap, and searches again on its own - the multi-hop
behaviour agentic.py implements by hand - with no API key on this side at all.

Three tools, all read-only:
  - kb_search(query, k)   semantic search, returns chunks with scores
  - kb_fetch(chunk_id)    the full text of one chunk
  - kb_sources()          the documents in the index

The index is built on the first tool call rather than at startup, so a client's
handshake never waits on embedding. Run `agentic-rag-mcp index` once and the
cache makes that first call fast as well.

Mistakes an agent can fix - an empty query, an unknown chunk id - are raised as
ToolError, whose message reaches the agent. Any other exception surfaces as a
bare "Error executing tool", which gives the model nothing to correct.
"""

from __future__ import annotations

import threading
from pathlib import Path

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import BaseModel, Field

from . import __version__
from .embedding import Embedder
from .knowledge_base import KnowledgeBase

MAX_K = 20


# Typed results give each tool an output schema, so clients receive validated
# structured content. A bare `-> dict` gets neither: only a JSON string.
class SearchResult(BaseModel):
    chunk_id: str = Field(description="Cite this, or pass it to kb_fetch")
    source: str = Field(description="Document path relative to the docs folder")
    score: float = Field(description="Cosine similarity to the query; higher is closer")
    text: str


class SearchResponse(BaseModel):
    query: str
    results: list[SearchResult]


class ChunkResponse(BaseModel):
    chunk_id: str
    source: str
    text: str


class SourcesResponse(BaseModel):
    sources: list[str]
    documents: int
    chunks: int
    embedding_model: str

READ_ONLY = ToolAnnotations(
    readOnlyHint=True,
    destructiveHint=False,
    idempotentHint=True,
    openWorldHint=False,
)

INSTRUCTIONS = """\
Search tools over a fixed set of documents.

- kb_search finds the chunks most similar in meaning to a query. If the results
  leave part of a question unanswered, search again with a more specific query:
  questions with two parts usually need two searches.
- kb_fetch returns one chunk by its chunk_id.
- kb_sources lists the documents in the index.

Answer from what the searches return and cite chunk_ids, e.g. (guide.md#2), so
the answer can be checked. If the documents do not cover something, say so.
"""


class RagServer:
    """Owns the MCP server and builds the knowledge base on first use."""

    def __init__(
        self,
        docs_dir: str | Path | None = None,
        *,
        embedder: Embedder | None = None,
    ) -> None:
        self.docs_dir = docs_dir
        self._embedder = embedder
        self._kb: KnowledgeBase | None = None
        self._lock = threading.Lock()
        self.mcp = MCPServer(
            "agentic-rag",
            version=__version__,
            instructions=INSTRUCTIONS,
            website_url="https://github.com/mqfarooqi1/agentic-rag-mcp",
        )
        self._register_tools()

    @property
    def kb(self) -> KnowledgeBase:
        # Double-checked so that two first calls arriving together build one
        # index between them, not two.
        if self._kb is None:
            with self._lock:
                if self._kb is None:
                    try:
                        self._kb = KnowledgeBase(self.docs_dir, embedder=self._embedder)
                    except (OSError, ValueError) as exc:
                        raise ToolError(f"could not build the index: {exc}") from exc
        return self._kb

    def _register_tools(self) -> None:
        @self.mcp.tool(name="kb_search", annotations=READ_ONLY)
        def kb_search(query: str, k: int = 4) -> SearchResponse:
            """Search the documents by meaning.

            Returns the best-matching chunks, each with a cosine similarity
            score (higher is closer), its source document, and a chunk_id to
            cite or pass to kb_fetch. Call again with a refined query if part
            of the question is still unanswered.
            """
            if not query.strip():
                raise ToolError("query must not be empty")
            if not 1 <= k <= MAX_K:
                raise ToolError(f"k must be between 1 and {MAX_K}")
            hits = self.kb.search(query, k=k)
            return SearchResponse(
                query=query,
                results=[
                    SearchResult(
                        chunk_id=h.chunk.chunk_id,
                        source=h.chunk.source,
                        score=round(h.score, 3),
                        text=h.chunk.text,
                    )
                    for h in hits
                ],
            )

        @self.mcp.tool(name="kb_fetch", annotations=READ_ONLY)
        def kb_fetch(chunk_id: str) -> ChunkResponse:
            """Fetch the full text of one chunk by its chunk_id, e.g. 'faq.md#1'."""
            chunk = self.kb.fetch(chunk_id)
            if chunk is None:
                raise ToolError(
                    f"no chunk with id {chunk_id!r}. Ids look like 'guide.md#0'; "
                    "use kb_search to find them."
                )
            return ChunkResponse(chunk_id=chunk.chunk_id, source=chunk.source, text=chunk.text)

        @self.mcp.tool(name="kb_sources", annotations=READ_ONLY)
        def kb_sources() -> SourcesResponse:
            """List the documents in the index and how many chunks it holds."""
            stats = self.kb.stats()
            return SourcesResponse(
                sources=self.kb.sources(),
                documents=stats["documents"],
                chunks=stats["chunks"],
                embedding_model=stats["embedding_model"],
            )

    def run(self) -> None:
        self.mcp.run("stdio")
