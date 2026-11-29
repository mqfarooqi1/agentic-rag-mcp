"""Agentic RAG and the multi-agent pipeline, against scripted model responses."""

from __future__ import annotations

import json

import pytest

pytest.importorskip("anthropic")

from agentic_rag_mcp.agentic import (
    agentic_answer,
    naive_answer,
    naive_context,
    search_tool,
)
from agentic_rag_mcp.knowledge_base import KnowledgeBase
from agentic_rag_mcp.llm import AgentStopped
from agentic_rag_mcp.multi_agent import (
    Roles,
    Verdict,
    llm_roles,
    orchestrate,
    stub_roles,
)

from .scripted import Scripted, message, text, tool_use

QUIET = {"log": lambda _message: None}


def test_naive_context_is_one_search(demo_kb: KnowledgeBase) -> None:
    context = naive_context("How do I authenticate a SqlSource?", demo_kb, k=2)
    assert len(context.split("\n\n")) == 2
    assert context.startswith("(")


def test_search_tool_keeps_k_in_range(demo_kb: KnowledgeBase) -> None:
    tool = search_tool(demo_kb)
    assert len(tool.fn("SqlSource", k=500)) == min(20, len(demo_kb.chunks))
    assert len(tool.fn("SqlSource", k=0)) == 1


def test_agentic_answer_records_every_search(demo_kb: KnowledgeBase) -> None:
    s = Scripted(
        message([tool_use("kb_search", {"query": "authenticate SqlSource"}, "t1")], "tool_use"),
        message([tool_use("kb_search", {"query": "is the old auth supported", "k": 2}, "t2")],
                "tool_use"),
        message([text("Use connect() (api_reference.md#0).")]),
    )
    searches: list[tuple[str, int]] = []
    answer = agentic_answer("q", demo_kb, client=s.client(),
                            record=lambda query, hits: searches.append((query, len(hits))))
    assert answer == "Use connect() (api_reference.md#0)."
    assert searches == [("authenticate SqlSource", 4), ("is the old auth supported", 2)]
    seen = json.loads(s.bodies[1]["messages"][-1]["content"][0]["content"])
    assert all(".md#" in r["chunk_id"] for r in seen)


def test_naive_answer_sends_the_excerpts(demo_kb: KnowledgeBase) -> None:
    s = Scripted(message([text("Use connect().")]))
    answer = naive_answer("How do I authenticate a SqlSource?", demo_kb, k=2, client=s.client())
    assert answer == "Use connect()."
    prompt = s.bodies[0]["messages"][0]["content"]
    assert "QUESTION:" in prompt and "EXCERPTS:" in prompt and ".md#" in prompt


def scripted_roles(verdicts: list[Verdict]) -> tuple[Roles, list[str]]:
    feedback_seen: list[str] = []
    pending = iter(verdicts)

    def synthesize(question: str, evidence: str, feedback: str) -> str:
        feedback_seen.append(feedback)
        return f"draft {len(feedback_seen)}"

    return Roles(lambda q: "evidence", synthesize, lambda a, e: next(pending)), feedback_seen


def test_orchestrate_returns_the_first_supported_draft() -> None:
    roles, feedback = scripted_roles([Verdict(True, "")])
    assert orchestrate("q", roles, **QUIET) == "draft 1"
    assert feedback == [""]


def test_orchestrate_hands_the_issues_back() -> None:
    roles, feedback = scripted_roles([Verdict(False, "claim X is unsupported"), Verdict(True, "")])
    assert orchestrate("q", roles, **QUIET) == "draft 2"
    assert feedback == ["", "claim X is unsupported"]


def test_orchestrate_gives_up_after_max_revisions() -> None:
    roles, feedback = scripted_roles([Verdict(False, "no")] * 3)
    assert orchestrate("q", roles, max_revisions=2, **QUIET) == "draft 3"
    assert len(feedback) == 3


def test_stub_roles_run_offline(demo_kb: KnowledgeBase) -> None:
    question = ("How do I authenticate a SqlSource after the 3.0 change, "
                "and what is the current default batch_size?")
    assert orchestrate(question, stub_roles(demo_kb), **QUIET).startswith("[stub answer")


def test_llm_roles_end_to_end(demo_kb: KnowledgeBase) -> None:
    s = Scripted(
        message([tool_use("kb_search", {"query": "auth"})], "tool_use"),  # retriever searches
        message([text("connect() is required (api_reference.md#0)")]),  # retriever's evidence
        message([text("Use connect() (api_reference.md#0).")]),  # synthesizer
        message([text('{"supported": true, "issues": ""}')]),  # verifier
    )
    answer = orchestrate("q", llm_roles(demo_kb, client=s.client()), **QUIET)
    assert answer == "Use connect() (api_reference.md#0)."
    assert "connect() is required" in s.bodies[2]["messages"][0]["content"]
    assert s.bodies[3]["output_config"]["format"]["type"] == "json_schema"


def test_a_verifier_refusal_stops_the_pipeline(demo_kb: KnowledgeBase) -> None:
    s = Scripted(message([text("evidence")]), message([text("draft")]),
                 message([], "refusal"))
    with pytest.raises(AgentStopped):
        orchestrate("q", llm_roles(demo_kb, client=s.client()), **QUIET)
