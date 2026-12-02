"""
Command line for the server, the index, and the agents.

    agentic-rag-mcp serve  [--docs DIR]       MCP server on stdio
    agentic-rag-mcp index  [--docs DIR]       build the cache, show what is indexed
    agentic-rag-mcp search QUERY [--docs DIR] [--source PATH] [-k 4]
    agentic-rag-mcp ask QUESTION [--docs DIR] [--naive | --pipeline]
    agentic-rag-mcp eval   [-k 4] [--agent] [--json]

The docs folder comes from --docs, then AGENTIC_RAG_DOCS, then the bundled
demo documents.

`serve` writes nothing to stdout. On stdio that channel belongs to the
protocol, and a stray print would corrupt it; logs go to stderr.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

from . import __version__
from .corpus import DOC_SUFFIXES, find_documents
from .embedding import Embedder


def _docs_dir(args: argparse.Namespace) -> Path | None:
    value = getattr(args, "docs", None) or os.environ.get("AGENTIC_RAG_DOCS")
    return Path(value).expanduser().resolve() if value else None


def _check_docs(docs: Path | None) -> str | None:
    """A message if the folder cannot be served, else None."""
    if docs is None:
        return None
    if not docs.is_dir():
        return f"docs folder not found: {docs}"
    if not find_documents(docs):
        return f"no {', '.join(DOC_SUFFIXES)} files under {docs}"
    return None


def _kb(args: argparse.Namespace, embedder: Embedder | None):
    from .knowledge_base import KnowledgeBase

    return KnowledgeBase(_docs_dir(args), embedder=embedder)


def _serve(args: argparse.Namespace, embedder: Embedder | None) -> int:
    from .server import RagServer

    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        stream=sys.stderr, format="%(levelname)s %(name)s: %(message)s")
    docs = _docs_dir(args)
    # Fail at launch, where the person configuring the client sees it, rather
    # than at the first tool call, where only the model does.
    problem = _check_docs(docs)
    if problem:
        print(f"agentic-rag-mcp: {problem}", file=sys.stderr)
        return 2
    RagServer(docs, embedder=embedder).run()
    return 0


def _index(args: argparse.Namespace, embedder: Embedder | None) -> int:
    kb = _kb(args, embedder)
    stats = kb.stats()
    if args.json:
        print(json.dumps({**stats, "sources": kb.sources()}, indent=2))
        return 0
    print(f"{stats['documents']} documents, {stats['chunks']} chunks from {stats['docs_dir']}")
    print(f"model {stats['embedding_model']} ({stats['dimensions']} dimensions), "
          f"{'loaded from cache' if stats['loaded_from_cache'] else 'embedded and cached'}")
    for source in kb.sources():
        print(f"  {source}")
    return 0


def _search(args: argparse.Namespace, embedder: Embedder | None) -> int:
    from .knowledge_base import UnknownSourceError

    try:
        hits = _kb(args, embedder).search(args.query, k=args.k, source=args.source)
    except UnknownSourceError as exc:
        print(f"agentic-rag-mcp: {exc}. Run 'agentic-rag-mcp index' with the same docs folder.",
              file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps([{"chunk_id": h.chunk.chunk_id, "source": h.chunk.source,
                           "score": round(h.score, 4), "text": h.chunk.text} for h in hits],
                         indent=2))
        return 0
    for h in hits:
        print(f"{h.score:.3f}  {h.chunk.chunk_id}")
        print(f"       {h.chunk.text[:160]}{'...' if len(h.chunk.text) > 160 else ''}")
    return 0


def _ask(args: argparse.Namespace, embedder: Embedder | None) -> int:
    from .agentic import agentic_answer, naive_answer, naive_context
    from .llm import AgentStopped, have_credentials
    from .multi_agent import llm_roles, orchestrate, stub_roles

    kb = _kb(args, embedder)
    if not have_credentials():
        print("No Anthropic credentials found (ANTHROPIC_API_KEY, or `ant auth login`).",
              file=sys.stderr)
        if args.pipeline:
            print("Running the pipeline with stub roles: retrieval is real, the model "
                  "is faked.\n", file=sys.stderr)
            print(orchestrate(args.question, stub_roles(kb),
                              log=lambda m: print(m, file=sys.stderr)))
        else:
            print("Showing what a single search retrieves instead.\n", file=sys.stderr)
            print(naive_context(args.question, kb, k=args.k))
        return 0

    calls = {"requests": 0, "input_tokens": 0, "output_tokens": 0, "cache_read_input_tokens": 0}

    def trace(kind: str, payload: dict) -> None:
        if kind == "tool_call":
            print(f"   search: {payload['input'].get('query')!r}", file=sys.stderr)
        elif kind == "response":
            calls["requests"] += 1
            for key in ("input_tokens", "output_tokens", "cache_read_input_tokens"):
                calls[key] += payload["usage"][key]

    try:
        if args.pipeline:
            answer = orchestrate(args.question, llm_roles(kb),
                                 log=lambda m: print(m, file=sys.stderr))
        elif args.naive:
            answer = naive_answer(args.question, kb, k=args.k)
        else:
            answer = agentic_answer(args.question, kb, on_event=trace)
    except AgentStopped as exc:
        print(f"stopped: {exc}", file=sys.stderr)
        if exc.partial:
            print(exc.partial)
        return 1

    print(answer)
    if calls["requests"]:
        print(f"\n[{calls['requests']} model requests, {calls['input_tokens']} input tokens "
              f"({calls['cache_read_input_tokens']} from cache), "
              f"{calls['output_tokens']} output tokens]", file=sys.stderr)
    return 0


def _eval(args: argparse.Namespace, embedder: Embedder | None) -> int:
    from .evaluation import DEMO_QUESTIONS, STRATEGIES, agent_strategy, evaluate, format_report
    from .knowledge_base import KnowledgeBase

    # The questions are about the bundled demo documents, so that is the
    # corpus, whatever --docs or AGENTIC_RAG_DOCS say.
    kb = KnowledgeBase(None, embedder=embedder)
    strategies = dict(STRATEGIES)
    if args.agent:
        from .llm import have_credentials

        if not have_credentials():
            print("--agent needs Anthropic credentials (ANTHROPIC_API_KEY, or `ant auth "
                  "login`).", file=sys.stderr)
            return 2
        print(f"--agent makes real API calls: one agent run per question "
              f"({len(DEMO_QUESTIONS)} questions).", file=sys.stderr)
        strategies["agent"] = agent_strategy()
    report = evaluate(kb, k=args.k, strategies=strategies)
    print(json.dumps(report, indent=2) if args.json else format_report(report))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agentic-rag-mcp",
        description="Agentic RAG over your own documents, served over MCP.",
    )
    parser.add_argument("--version", action="version", version=f"agentic-rag-mcp {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    def docs_arg(p: argparse.ArgumentParser) -> None:
        p.add_argument("--docs", metavar="DIR",
                       help="folder of .md/.txt/.rst files (default: $AGENTIC_RAG_DOCS, "
                            "then the bundled demo docs)")

    p = sub.add_parser("serve", help="run the MCP server on stdio")
    docs_arg(p)
    p.add_argument("-v", "--verbose", action="store_true", help="log to stderr at INFO")

    p = sub.add_parser("index", help="build the index cache and show what is indexed")
    docs_arg(p)
    p.add_argument("--json", action="store_true")

    p = sub.add_parser("search", help="semantic search from the command line")
    p.add_argument("query")
    docs_arg(p)
    p.add_argument("--source", metavar="PATH", help="exact indexed relative file path")
    p.add_argument("-k", type=int, default=4)
    p.add_argument("--json", action="store_true")

    p = sub.add_parser("ask", help="answer a question with the agent (needs credentials)")
    p.add_argument("question")
    docs_arg(p)
    p.add_argument("-k", type=int, default=4, help="chunks per search for --naive")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--naive", action="store_true", help="one search, one model call")
    mode.add_argument("--pipeline", action="store_true",
                      help="retriever -> synthesizer -> verifier")

    p = sub.add_parser("eval", help="measure single-search recall on the demo documents")
    p.add_argument("-k", type=int, default=4)
    p.add_argument("--agent", action="store_true",
                   help="also score a real agent's searches (makes API calls)")
    p.add_argument("--json", action="store_true")
    return parser


_COMMANDS = {"serve": _serve, "index": _index, "search": _search, "ask": _ask, "eval": _eval}


def main(argv: list[str] | None = None, *, embedder: Embedder | None = None) -> int:
    args = build_parser().parse_args(argv)
    if getattr(args, "k", 1) < 1:
        print("agentic-rag-mcp: -k must be at least 1", file=sys.stderr)
        return 2
    if args.command != "serve":
        problem = _check_docs(_docs_dir(args)) if args.command != "eval" else None
        if problem:
            print(f"agentic-rag-mcp: {problem}", file=sys.stderr)
            return 2
    try:
        return _COMMANDS[args.command](args, embedder)
    except KeyboardInterrupt:
        return 130
