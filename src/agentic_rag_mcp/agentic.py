"""
Agentic RAG: let the model drive retrieval instead of retrieving once up front.

Naive RAG embeds the question, pulls the top-k chunks, puts them in the prompt
and answers. It works until a question needs more than one lookup. "How do I
authenticate a SqlSource after 3.0, and is the old way still supported?" needs
the migration guide AND the changelog, and a single top-k search often returns
one and misses the other.

Agentic RAG gives the model a search tool and lets it decide: search, read what
came back, notice the gap, search again, then answer. Same retrieval backend;
the difference is that the model does the multi-hop lookups itself.

Three entry points:
  - naive_context(question)   one retrieval, returned as text. No API key.
  - naive_answer(question)    one retrieval, then one model call. This is the
                              fair baseline: same model, same rules, one search.
  - agentic_answer(question)  the tool-using loop.

The trade-off is real: the agent costs several model round-trips and can wander
or over-search. For a single-fact question naive RAG is cheaper and just as
good - `agentic-rag-mcp eval` measures where that line falls on the demo
documents. Don't reach for the agent if one search does it.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from .knowledge_base import Hit, KnowledgeBase
from .llm import Tool, complete, run_agent

SYSTEM = """You answer questions using only a knowledge base of documents, which
you reach through the kb_search tool.

How to work:
- Search for what you need. If the results leave a gap - a second part of the
  question, a version detail, a follow-up - search again with a more specific
  query before answering. Several searches are normal.
- Answer only from what the searches return. If the documents do not cover
  something, say so plainly instead of guessing.
- Cite the chunk_ids you used, like (changelog.md#1), so the answer can be
  checked.
- Keep the answer tight."""

NAIVE_SYSTEM = """You answer questions using only the excerpts provided with the
question. If they do not cover something, say so plainly instead of guessing.
Cite the chunk_ids you used, like (changelog.md#1). Keep the answer tight."""

Recorder = Callable[[str, list[Hit]], None]


def search_tool(kb: KnowledgeBase, *, record: Recorder | None = None) -> Tool:
    """kb_search as a tool for the agent loop.

    `record(query, hits)` sees every search the agent makes, which is how the
    evaluation scores what the agent actually retrieved.
    """

    def kb_search(query: str, k: int = 4) -> list[dict]:
        hits = kb.search(query, k=max(1, min(int(k), 20)))
        if record is not None:
            record(query, hits)
        return [{"chunk_id": h.chunk.chunk_id, "score": round(h.score, 3),
                 "text": h.chunk.text} for h in hits]

    return Tool(
        name="kb_search",
        description="Semantic search over the knowledge base. Returns chunks with a "
                    "chunk_id and text. Call it as many times as you need.",
        input_schema={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "What to look for."},
                "k": {"type": "integer", "description": "How many chunks, 1-20 (default 4)."},
            },
            "required": ["query"],
        },
        fn=kb_search,
    )


def format_context(hits: list[Hit]) -> str:
    return "\n\n".join(f"({h.chunk.chunk_id}) {h.chunk.text}" for h in hits)


def naive_context(question: str, kb: KnowledgeBase, k: int = 4) -> str:
    """Single-shot retrieval with no model: the context naive RAG would use."""
    return format_context(kb.search(question, k=k))


def naive_answer(
    question: str,
    kb: KnowledgeBase,
    k: int = 4,
    *,
    client: Any = None,
    model: str | None = None,
) -> str:
    """Retrieve once, then answer with one model call."""
    context = naive_context(question, kb, k)
    return complete(NAIVE_SYSTEM, f"QUESTION:\n{question}\n\nEXCERPTS:\n{context}",
                    client=client, model=model)


def agentic_answer(
    question: str,
    kb: KnowledgeBase,
    *,
    client: Any = None,
    model: str | None = None,
    max_turns: int = 8,
    on_event: Callable[[str, dict], None] | None = None,
    record: Recorder | None = None,
) -> str:
    """The tool-using loop: the model searches as many times as it needs."""
    return run_agent(SYSTEM, [search_tool(kb, record=record)], question,
                     client=client, model=model, max_turns=max_turns, on_event=on_event)
