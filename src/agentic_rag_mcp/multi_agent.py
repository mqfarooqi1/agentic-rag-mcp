"""
A small multi-agent pipeline for the same RAG task, to show the orchestration
patterns without pretending they're magic.

The structure is deliberately boring and code-controlled:

    question
       │
       ▼  RETRIEVER   (an agent with the search tool) -> gathers evidence
       ▼  SYNTHESIZER (one call, no tools)            -> drafts an answer
       ▼  VERIFIER    (one call, structured output)   -> supported? list issues
       │
       ├─ supported  -> return the answer
       └─ not        -> hand the issues back to the synthesizer and retry (<= N)

That's two well-worn patterns: orchestrator/workers (one coordinator, focused
sub-agents) and evaluator/optimizer (a critic loop). The control flow lives in
plain Python -- agents are not allowed to spawn each other freely. For a task
this shaped, a fixed workflow is more predictable and cheaper than a free-form
swarm, and you can see exactly what happened. Reach for autonomous multi-agent
only when the task genuinely can't be scripted.

Roles are just three functions, so the model-backed version and an offline stub
share the same orchestrate() loop. The stub uses the real retriever but fakes
the model, so you can watch the wiring with no API key.

The verifier and synthesizer used to run with max_tokens of 1500 and 2000 while
thinking was on. Thinking counts against that limit, so the model could spend
the whole budget reasoning and be cut off before writing its verdict. They now
get the same budget as the agent loop, and a truncated or refused response
raises AgentStopped instead of being read as an empty answer.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, Field

from .agentic import search_tool
from .knowledge_base import KnowledgeBase
from .llm import complete, complete_parsed, make_client, run_agent


@dataclass
class Verdict:
    supported: bool
    issues: str


@dataclass
class Roles:
    retrieve: Callable[[str], str]  # question -> evidence
    synthesize: Callable[[str, str, str], str]  # question, evidence, feedback -> answer
    verify: Callable[[str, str], Verdict]  # answer, evidence -> verdict


def orchestrate(
    question: str,
    roles: Roles,
    *,
    max_revisions: int = 2,
    log: Callable[[str], None] = print,
) -> str:
    log(f"[retriever] gathering evidence for: {question}")
    evidence = roles.retrieve(question)

    feedback = ""
    answer = ""
    for attempt in range(max_revisions + 1):
        log(f"[synthesizer] drafting answer (attempt {attempt + 1})")
        answer = roles.synthesize(question, evidence, feedback)
        verdict = roles.verify(answer, evidence)
        if verdict.supported:
            log("[verifier] supported by the evidence -> done")
            return answer
        log(f"[verifier] not fully supported -> {verdict.issues}")
        feedback = verdict.issues
    log("[verifier] still unresolved after retries; returning best effort")
    return answer


# --------------------------------------------------------------------------
# Model-backed roles (need Anthropic credentials)
# --------------------------------------------------------------------------
class _Verdict(BaseModel):
    supported: bool = Field(description="Is every claim in the answer backed by the evidence?")
    issues: str = Field(description="Specific unsupported claims, or '' if fully supported.")


RETRIEVER_SYSTEM = (
    "Gather everything needed to answer the question. Search as many times as "
    "needed (questions with two parts need at least two searches). Output only "
    "the relevant facts, each with its chunk_id. Do not answer the question yet."
)
SYNTHESIZER_SYSTEM = (
    "Answer the question using only the evidence. Cite chunk_ids. If the "
    "evidence doesn't cover something, say so."
)
VERIFIER_SYSTEM = (
    "Check whether every claim in the answer is supported by the evidence. Judge "
    "only against the evidence, not your own knowledge. List any unsupported claim."
)


def llm_roles(kb: KnowledgeBase, *, client: Any = None, model: str | None = None) -> Roles:
    client = client or make_client()

    def retrieve(question: str) -> str:
        return run_agent(RETRIEVER_SYSTEM, [search_tool(kb)], question,
                         client=client, model=model)

    def synthesize(question: str, evidence: str, feedback: str) -> str:
        user = f"QUESTION:\n{question}\n\nEVIDENCE:\n{evidence}"
        if feedback:
            user += f"\n\nA previous draft had these problems; fix them:\n{feedback}"
        return complete(SYNTHESIZER_SYSTEM, user, client=client, model=model)

    def verify(answer: str, evidence: str) -> Verdict:
        out = complete_parsed(VERIFIER_SYSTEM, f"EVIDENCE:\n{evidence}\n\nANSWER:\n{answer}",
                              _Verdict, client=client, model=model)
        return Verdict(out.supported, out.issues)

    return Roles(retrieve, synthesize, verify)


# --------------------------------------------------------------------------
# Offline stub roles (no API key) -- real retrieval, faked model
# --------------------------------------------------------------------------
def stub_roles(kb: KnowledgeBase) -> Roles:
    def retrieve(question: str) -> str:
        # crude multi-hop stand-in: search the question and each comma-clause
        queries = [question] + [c.strip() for c in question.split(",") if len(c.strip()) > 8]
        seen, ev = set(), []
        for qz in queries:
            for h in kb.search(qz, k=3):
                if h.chunk.chunk_id not in seen:
                    seen.add(h.chunk.chunk_id)
                    ev.append(f"({h.chunk.chunk_id}) {h.chunk.text}")
        return "\n".join(ev)

    def synthesize(question: str, evidence: str, feedback: str) -> str:
        # no real generation offline; surface the top evidence lines as the "answer"
        top = evidence.split("\n")[:2]
        return "[stub answer — real generation needs a model]\n" + "\n".join(top)

    def verify(answer: str, evidence: str) -> Verdict:
        # token overlap as a stand-in for a faithfulness judge
        a = set(answer.lower().split())
        e = set(evidence.lower().split())
        overlap = len(a & e) / (len(a) + 1)
        return Verdict(supported=overlap > 0.4,
                       issues="" if overlap > 0.4 else "answer drifts from evidence")

    return Roles(retrieve, synthesize, verify)
