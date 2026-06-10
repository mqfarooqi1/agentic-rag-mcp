"""
A small multi-agent pipeline for the same RAG task, to show the orchestration
patterns without pretending they're magic.

The structure is deliberately boring and code-controlled:

    question
       │
       ▼  RETRIEVER   (an agent with the search tool) -> gathers evidence
       ▼  SYNTHESIZER (an agent, no tools)            -> drafts an answer
       ▼  VERIFIER    (an agent, structured output)   -> supported? list issues
       │
       ├─ supported  -> return the answer
       └─ not        -> hand the issues back to the synthesizer and retry (<= N)

That's two well-worn patterns: orchestrator/workers (one coordinator, focused
sub-agents) and evaluator/optimizer (a critic loop). The control flow lives in
plain Python -- I'm not letting agents freely spawn each other. For a task this
shaped, a fixed workflow is more predictable and cheaper than a free-form swarm,
and you can see exactly what happened. Reach for autonomous multi-agent only when
the task genuinely can't be scripted.

Roles are just three functions, so the LLM-backed version and an offline stub
version share the same orchestrate() loop. The stub uses the real retriever but
fakes the model so you can watch the wiring with no API key.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Callable, Optional

from knowledge_base import KnowledgeBase
from llm import Tool, run_agent, have_api_key, MODEL


@dataclass
class Verdict:
    supported: bool
    issues: str


@dataclass
class Roles:
    retrieve: Callable[[str], str]                  # question -> evidence
    synthesize: Callable[[str, str, str], str]      # question, evidence, feedback -> answer
    verify: Callable[[str, str], Verdict]           # answer, evidence -> verdict


def orchestrate(question: str, roles: Roles, *, max_revisions: int = 2,
                log: Callable[[str], None] = print) -> str:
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
# LLM-backed roles (need ANTHROPIC_API_KEY)
# --------------------------------------------------------------------------
def llm_roles(kb: KnowledgeBase) -> Roles:
    import anthropic
    from pydantic import BaseModel, Field

    client = anthropic.Anthropic()

    def search_tool() -> Tool:
        def kb_search(query: str, k: int = 4) -> list[dict]:
            return [{"chunk_id": h.chunk.chunk_id, "text": h.chunk.text}
                    for h in kb.search(query, k=k)]
        return Tool("kb_search", "Search the Halyard docs; returns chunks with ids.",
                    {"type": "object",
                     "properties": {"query": {"type": "string"},
                                    "k": {"type": "integer"}},
                     "required": ["query"]}, kb_search)

    def retrieve(question: str) -> str:
        system = ("Gather everything needed to answer the question. Search as many "
                  "times as needed (questions with two parts need at least two "
                  "searches). Output only the relevant facts, each with its "
                  "chunk_id. Do not answer the question yet.")
        return run_agent(system, [search_tool()], question, client=client)

    def synthesize(question: str, evidence: str, feedback: str) -> str:
        system = ("Answer the question using only the evidence. Cite chunk_ids. "
                  "If the evidence doesn't cover something, say so.")
        user = f"QUESTION:\n{question}\n\nEVIDENCE:\n{evidence}"
        if feedback:
            user += f"\n\nA previous draft had these problems; fix them:\n{feedback}"
        resp = client.messages.create(
            model=MODEL, max_tokens=2000, thinking={"type": "adaptive"},
            system=[{"type": "text", "text": system,
                     "cache_control": {"type": "ephemeral"}}],
            messages=[{"role": "user", "content": user}])
        return "".join(b.text for b in resp.content if b.type == "text").strip()

    class V(BaseModel):
        supported: bool = Field(description="Is every claim in the answer backed by the evidence?")
        issues: str = Field(description="Specific unsupported claims, or '' if fully supported.")

    def verify(answer: str, evidence: str) -> Verdict:
        system = ("Check whether every claim in the answer is supported by the "
                  "evidence. Judge only against the evidence, not your own "
                  "knowledge. List any unsupported claim.")
        user = f"EVIDENCE:\n{evidence}\n\nANSWER:\n{answer}"
        out = client.messages.parse(
            model=MODEL, max_tokens=1500, thinking={"type": "adaptive"},
            system=[{"type": "text", "text": system,
                     "cache_control": {"type": "ephemeral"}}],
            messages=[{"role": "user", "content": user}],
            output_format=V).parsed_output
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


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    kb = KnowledgeBase()
    q = ("How do I authenticate a SqlSource after the 3.0 change, "
         "and what is the current default batch_size?")
    print(f"Question: {q}\n")

    roles = llm_roles(kb) if have_api_key() else stub_roles(kb)
    if not have_api_key():
        print("No ANTHROPIC_API_KEY: running the STUB roles so you can see the "
              "orchestration. The synthesizer is faked; retrieval is real.\n")
    answer = orchestrate(q, roles)
    print("\nFinal answer:\n" + answer)
