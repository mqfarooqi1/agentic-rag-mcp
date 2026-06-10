"""
Agentic RAG: let the model drive retrieval instead of retrieving once up front.

Naive RAG is: embed the question, pull the top-k chunks, stuff them in the prompt,
answer. It works until the question needs more than one lookup -- e.g. "how do I
authenticate SqlSource after 3.0, and is the old way still supported?" needs the
migration guide AND the changelog, and a single top-k search often misses one.

Agentic RAG gives the model a search tool and lets it decide: search, read what
came back, notice a gap, search again, then answer. Same retrieval backend; the
difference is the model does multi-hop lookups on its own.

Two entry points:
  - naive_rag(question)      : one retrieval + a templated context dump. No API
                               key; here mainly as the baseline to contrast against.
  - agentic_answer(question) : the tool-using loop. Needs ANTHROPIC_API_KEY.

The honest trade-off: agentic retrieval is more robust on multi-hop questions but
costs several model round-trips and can wander. For single-fact questions naive
RAG is cheaper and just as good. Don't reach for the agent if one search does it.
"""

from __future__ import annotations

from knowledge_base import KnowledgeBase
from llm import Tool, run_agent, have_api_key

SYSTEM = """You answer questions about the Halyard library using only the
knowledge base, which you reach through the kb_search tool.

How to work:
- Search for what you need. If the first results leave a gap (a follow-up
  question, a second topic, a version detail), search again with a refined query
  before answering. Multiple searches are expected and encouraged.
- Answer only from what the searches return. If the docs don't cover it, say so
  plainly rather than guessing.
- Cite the chunk_ids you used, like (changelog.md#1), so the answer is checkable.
- Keep the answer tight."""


def _search_tool(kb: KnowledgeBase) -> Tool:
    def kb_search(query: str, k: int = 4) -> list[dict]:
        return [{"chunk_id": h.chunk.chunk_id, "score": round(h.score, 3),
                 "text": h.chunk.text} for h in kb.search(query, k=k)]

    return Tool(
        name="kb_search",
        description="Semantic search over the Halyard docs. Returns chunks with a "
                    "chunk_id and text. Call it as many times as you need.",
        input_schema={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "What to look for."},
                "k": {"type": "integer", "description": "How many chunks (default 4)."},
            },
            "required": ["query"],
        },
        fn=kb_search,
    )


def naive_rag(question: str, kb: KnowledgeBase | None = None, k: int = 4) -> str:
    """Single-shot baseline: retrieve once, return the concatenated context."""
    kb = kb or KnowledgeBase()
    hits = kb.search(question, k=k)
    ctx = "\n".join(f"({h.chunk.chunk_id}) {h.chunk.text}" for h in hits)
    return (f"[naive RAG: top-{k} chunks for the question, no reasoning step]\n\n{ctx}")


def agentic_answer(question: str, kb: KnowledgeBase | None = None,
                   verbose: bool = True) -> str:
    """Tool-using loop: the model searches as many times as it needs."""
    kb = kb or KnowledgeBase()

    def trace(kind: str, payload: dict) -> None:
        if not verbose:
            return
        if kind == "tool_call":
            print(f"   search: {payload['input'].get('query')!r}")

    return run_agent(SYSTEM, [_search_tool(kb)], question, on_event=trace)


if __name__ == "__main__":
    import os
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    kb = KnowledgeBase()
    q = ("How do I authenticate a SqlSource after the 3.0 change, "
         "and is the old approach still supported?")
    print(f"Question: {q}\n")

    if have_api_key():
        print("Running agentic RAG (watch the searches it chooses):")
        print("\nAnswer:\n" + agentic_answer(q, kb))
    else:
        print("No ANTHROPIC_API_KEY set, so showing the naive-RAG baseline instead.")
        print("With a key, agentic_answer() would search, notice the question has")
        print("two parts (auth + whether the old way still works), search again,")
        print("and answer with citations.\n")
        print(naive_rag(q, kb))
