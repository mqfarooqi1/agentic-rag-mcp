"""The real model and the real protocol.

Marked `integration`: the first run downloads the 90 MB embedding model. Skip
with `pytest -m "not integration"`.
"""

from __future__ import annotations

import os
import sys

import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from agentic_rag_mcp.knowledge_base import KnowledgeBase

from .conftest import REAL_MODEL_CACHE

pytestmark = pytest.mark.integration


@pytest.fixture
def model_cache(monkeypatch: pytest.MonkeyPatch) -> str:
    monkeypatch.setenv("FASTEMBED_CACHE_PATH", REAL_MODEL_CACHE)
    return REAL_MODEL_CACHE


def test_the_real_model_finds_the_migration_guide(model_cache: str) -> None:
    kb = KnowledgeBase(None)
    hits = kb.search("how do I authenticate SqlSource after the 3.0 change", k=2)
    assert "migration_guide.md" in {h.chunk.source for h in hits}
    assert kb.stats()["dimensions"] == 384


async def test_stdio_end_to_end(model_cache: str) -> None:
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "agentic_rag_mcp", "serve"],
        env=dict(os.environ),
    )
    async with stdio_client(params) as (read, write), ClientSession(read, write) as session:
        init = await session.initialize()
        assert init.server_info.name == "agentic-rag"

        tools = await session.list_tools()
        assert {t.name for t in tools.tools} == {"kb_search", "kb_fetch", "kb_sources"}

        found = await session.call_tool(
            "kb_search", {"query": "what happens to records that keep failing", "k": 3})
        assert found.is_error is not True
        assert "faq.md" in {r["source"] for r in found.structured_content["results"]}

        scoped = await session.call_tool(
            "kb_search", {"query": "how does SqlSource authenticate", "k": 1,
                          "source": "migration_guide.md"})
        assert not scoped.is_error
        assert scoped.structured_content["results"][0]["source"] == "migration_guide.md"

        # An expected error crosses the wire with its explanation intact.
        missing = await session.call_tool("kb_fetch", {"chunk_id": "nope.md#9"})
        assert missing.is_error is True
        assert "use kb_search" in missing.content[0].text
