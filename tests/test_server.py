"""The MCP surface an agent actually sees, called in-process."""

from __future__ import annotations

import threading
from pathlib import Path

import pytest
from mcp.server.mcpserver.exceptions import ToolError

from agentic_rag_mcp.server import MAX_K, RagServer

from .conftest import HashEmbedder


@pytest.fixture
def server(docs: Path) -> RagServer:
    return RagServer(docs, embedder=HashEmbedder())


async def test_three_read_only_tools_with_output_schemas(server: RagServer) -> None:
    tools = {t.name: t for t in await server.mcp.list_tools()}
    assert set(tools) == {"kb_search", "kb_fetch", "kb_sources"}
    for tool in tools.values():
        assert tool.annotations.read_only_hint is True
        assert tool.annotations.destructive_hint is False
        assert tool.output_schema is not None
        for parameter in tool.input_schema.get("properties", {}).values():
            assert parameter.get("description")


async def test_search_returns_structured_results(server: RagServer) -> None:
    result = await server.mcp.call_tool("kb_search", {"query": "signing keys rotated", "k": 2})
    data = result.structured_content
    assert data["query"] == "signing keys rotated"
    assert data["results"][0]["source"] == "alpha.md"
    assert set(data["results"][0]) == {"chunk_id", "source", "score", "text"}


async def test_source_scoping_ranks_within_the_chosen_file(server: RagServer) -> None:
    # The same query ranks alpha.md first in a corpus-wide search. Filtering
    # those top results afterwards would miss the requested source at k=1.
    result = await server.mcp.call_tool(
        "kb_search", {"query": "signing keys rotated", "k": 1, "source": "guides/beta.txt"}
    )
    assert [hit["chunk_id"] for hit in result.structured_content["results"]] == [
        "guides/beta.txt#0"
    ]


async def test_source_scoping_points_to_the_inventory_for_unknown_files(server: RagServer) -> None:
    with pytest.raises(ToolError, match="kb_sources"):
        await server.mcp.call_tool(
            "kb_search", {"query": "release", "source": "beta.txt"}
        )


@pytest.mark.parametrize("args,message", [
    ({"query": "  "}, "must not be empty"),
    ({"query": "keys", "k": 0}, f"between 1 and {MAX_K}"),
    ({"query": "keys", "k": MAX_K + 1}, f"between 1 and {MAX_K}"),
])
async def test_bad_search_input_explains_itself(
    server: RagServer, args: dict, message: str
) -> None:
    with pytest.raises(ToolError, match=message):
        await server.mcp.call_tool("kb_search", args)


async def test_fetch_round_trip(server: RagServer) -> None:
    hit = (await server.mcp.call_tool("kb_search", {"query": "database migration", "k": 1}))
    chunk_id = hit.structured_content["results"][0]["chunk_id"]
    fetched = (await server.mcp.call_tool("kb_fetch", {"chunk_id": chunk_id})).structured_content
    assert fetched["chunk_id"] == chunk_id
    assert "migration" in fetched["text"]


async def test_unknown_chunk_tells_the_agent_what_to_do(server: RagServer) -> None:
    with pytest.raises(ToolError, match="use kb_search"):
        await server.mcp.call_tool("kb_fetch", {"chunk_id": "nope.md#9"})


async def test_sources(server: RagServer) -> None:
    data = (await server.mcp.call_tool("kb_sources", {})).structured_content
    assert data["sources"] == ["alpha.md", "guides/beta.txt", "notes.rst"]
    assert data["documents"] == 3
    assert data["embedding_model"] == "hash-test"


async def test_a_bad_docs_folder_is_reported_as_a_tool_error(tmp_path: Path) -> None:
    srv = RagServer(tmp_path / "missing", embedder=HashEmbedder())
    with pytest.raises(ToolError, match="could not build the index"):
        await srv.mcp.call_tool("kb_sources", {})


def test_concurrent_first_calls_build_one_index(docs: Path) -> None:
    embedder = HashEmbedder()
    srv = RagServer(docs, embedder=embedder)
    barrier = threading.Barrier(8)
    seen = []

    def first_call() -> None:
        barrier.wait()
        seen.append(srv.kb)

    threads = [threading.Thread(target=first_call) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len({id(kb) for kb in seen}) == 1
    assert sum(1 for batch in embedder.calls if len(batch) > 1) == 1
