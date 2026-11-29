"""
Measuring whether one search is enough.

The first version of this project said it plainly: "I never measured
anything." This is the measurement, scoped to what can be measured honestly
without spending money on model calls.

Each question lists the facts a complete answer needs. A fact is a phrase that
must appear in a retrieved chunk from a given document - not a chunk id - so
the scores survive any change to chunk size. Every place a fact appears is
listed, so a retriever is never marked wrong for finding it somewhere else.

Whether a question is multi-hop is computed, not declared: for each question
the evaluation finds the fewest chunks that together hold every fact, using
the real chunking. Questions that one chunk can answer are the control group,
because the claim that naive RAG is fine for single facts deserves testing too.

Strategies, each scored by fact recall - the share of needed facts present
anywhere in what was retrieved:

  single     one search with the whole question, top k
  single-2x  the same search with twice the budget. If this closes the gap,
             the problem was too few chunks, not too few queries
  split      the question cut at commas and "and", each part searched at top
             k: a mechanical stand-in for query planning
  planned    hand-written sub-queries, one per fact, the way a careful agent
             would search - an upper bound on what better queries buy
  agent      the searches the model actually chose (only with --agent, which
             makes real API calls)

Recall measures retrieval, not answers. It shows whether the evidence reached
the model, not whether the model used it well.
"""

from __future__ import annotations

import itertools
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

from .corpus import Chunk
from .knowledge_base import Hit, KnowledgeBase


@dataclass(frozen=True)
class Fact:
    label: str
    evidence: tuple[tuple[str, str], ...]  # (source, phrase); any one is enough


@dataclass(frozen=True)
class Question:
    text: str
    facts: tuple[Fact, ...]
    plan: tuple[str, ...]  # hand-written sub-queries


def _f(label: str, *evidence: tuple[str, str]) -> Fact:
    return Fact(label, tuple(evidence))


DEMO_QUESTIONS: tuple[Question, ...] = (
    Question(
        "How do I authenticate a SqlSource after the 3.0 change, and is the old "
        "approach still supported?",
        (
            _f("connect() is now required",
               ("api_reference.md", "only supported way to authenticate"),
               ("migration_guide.md", "conn = connect("),
               ("changelog.md", "you must now pass a"),
               ("faq.md", "first and pass that")),
            _f("the old arguments were removed, with no shim",
               ("migration_guide.md", "no backwards-compatible shim"),
               ("changelog.md", "no longer accepts a raw"),
               ("faq.md", "no longer takes")),
            _f("2.4 still gets critical fixes",
               ("migration_guide.md", "2.4 is still supported for critical fixes")),
        ),
        ("authenticate SqlSource with connect() in 3.0",
         "is the old dsn= or auth= approach still supported",
         "is version 2.4 still supported"),
    ),
    Question(
        "After upgrading to 3.0, where do I configure pool_size and timeout, and "
        "what are their defaults?",
        (
            _f("they are per-connection now",
               ("migration_guide.md", "now per-connection"),
               ("changelog.md", "configured in one place")),
            _f("the defaults are 5 and 30",
               ("api_reference.md", "connect(dsn, *, pool_size=5, timeout=30)")),
        ),
        ("where are pool_size and timeout configured after 3.0",
         "connect() default pool_size and timeout"),
    ),
    Question(
        "Could a resumed FileCheckpoint run on 2.3.0 process data twice, and does "
        "a MemoryCheckpoint survive the process exiting?",
        (
            _f("2.3.0 could double-process the final batch",
               ("changelog.md", "double-process the final batch")),
            _f("MemoryCheckpoint is lost on exit",
               ("api_reference.md", "lost on exit"),
               ("faq.md", "progress is lost when the process exits")),
        ),
        ("FileCheckpoint bug that double-processes the final batch in 2.3.0",
         "does MemoryCheckpoint survive when the process exits"),
    ),
    Question(
        "Is the auth= keyword deprecated or removed, and in which versions?",
        (
            _f("deprecated in 2.4", ("changelog.md", "deprecated the")),
            _f("removed in 3.0",
               ("changelog.md", "(removed in 3.0)"),
               ("migration_guide.md", "keyword is gone")),
        ),
        ("when was the auth= keyword deprecated", "was the auth= keyword removed"),
    ),
    Question(
        "What does Halyard deliberately not do, and can I use my own threads "
        "inside a stage?",
        (
            _f("no scheduling, distributed execution or DAG",
               ("overview.md", "does not do scheduling")),
            _f("threading inside a stage is fine",
               ("faq.md", "including your own threading")),
        ),
        ("what Halyard does not do: scheduling, distributed execution, DAG",
         "can I use my own threads inside a stage"),
    ),
    Question(
        "If I relied on the old batch_size default, what was it, what is it now, "
        "and how do I keep the old behaviour?",
        (
            _f("1000 before, 256 now",
               ("changelog.md", "changed from 1000 to 256"),
               ("faq.md", "1000 was the old default"),
               ("migration_guide.md", "it is now 256")),
            _f("pass batch_size=1000 explicitly",
               ("migration_guide.md", "to keep the old behaviour")),
        ),
        ("old and new default batch_size", "keep the old batch_size behaviour"),
    ),
    Question(
        "Can Halyard run stages in parallel?",
        (
            _f("no: stages are a straight line",
               ("faq.md", "it is a straight line, not a dag"),
               ("overview.md", "stages are a straight line")),
        ),
        ("can stages run in parallel",),
    ),
    Question(
        "What happens to a record that keeps failing?",
        (
            _f("it is collected in .failed and the run continues",
               ("faq.md", "failed records do not stop the run"),
               ("changelog.md", "a list of records that exhausted retries")),
        ),
        ("what happens to records that keep failing",),
    ),
    Question(
        "How many times is a failing stage retried by default, and how long is "
        "the first backoff?",
        (
            _f("3 retries", ("api_reference.md", "max_retries=3"), ("faq.md", "default 3")),
            _f("exponential backoff from 0.5s", ("api_reference.md", "base 0.5s")),
        ),
        ("default number of retries for a failing stage", "retry backoff base delay"),
    ),
)


def _norm(s: str) -> str:
    return " ".join(s.split()).lower()


def fact_found(fact: Fact, chunks: Iterable[Chunk]) -> bool:
    for chunk in chunks:
        text = _norm(chunk.text)
        for source, phrase in fact.evidence:
            if chunk.source == source and _norm(phrase) in text:
                return True
    return False


def recall(question: Question, chunks: Iterable[Chunk]) -> float:
    chunks = list(chunks)
    return sum(fact_found(f, chunks) for f in question.facts) / len(question.facts)


def chunks_needed(question: Question, all_chunks: list[Chunk]) -> int | None:
    """The fewest chunks that together hold every fact, or None if impossible."""
    candidates = [c for c in all_chunks if any(fact_found(f, [c]) for f in question.facts)]
    for n in range(1, len(question.facts) + 1):
        for combo in itertools.combinations(candidates, n):
            if all(fact_found(f, combo) for f in question.facts):
                return n
    return None


def split_question(question: str) -> list[str]:
    """The whole question plus each comma/"and" clause of three or more words."""
    parts = [p.strip(" ?.") for p in re.split(r",|\band\b", question)]
    return [question] + [p for p in parts if len(p.split()) >= 3 and p != question]


@dataclass
class Retrieval:
    searches: int = 0
    chunks: dict[str, Chunk] = field(default_factory=dict)

    def add(self, hits: list[Hit]) -> None:
        self.searches += 1
        for h in hits:
            self.chunks[h.chunk.chunk_id] = h.chunk


def _run_queries(kb: KnowledgeBase, queries: Iterable[str], k: int) -> Retrieval:
    r = Retrieval()
    for q in queries:
        r.add(kb.search(q, k=k))
    return r


Strategy = Callable[[KnowledgeBase, Question, int], Retrieval]

STRATEGIES: dict[str, Strategy] = {
    "single": lambda kb, q, k: _run_queries(kb, [q.text], k),
    "single-2x": lambda kb, q, k: _run_queries(kb, [q.text], 2 * k),
    "split": lambda kb, q, k: _run_queries(kb, split_question(q.text), k),
    "planned": lambda kb, q, k: _run_queries(kb, q.plan, k),
}


def agent_strategy(client=None, model: str | None = None) -> Strategy:
    """Score the searches a real agent makes. Every call costs API tokens."""
    from .agentic import agentic_answer

    def run(kb: KnowledgeBase, q: Question, k: int) -> Retrieval:
        r = Retrieval()
        agentic_answer(q.text, kb, client=client, model=model,
                       record=lambda _query, hits: r.add(hits))
        return r

    return run


def evaluate(
    kb: KnowledgeBase,
    questions: Iterable[Question] = DEMO_QUESTIONS,
    *,
    k: int = 4,
    strategies: dict[str, Strategy] | None = None,
) -> dict:
    strategies = dict(STRATEGIES if strategies is None else strategies)
    questions = list(questions)
    needed = {q.text: chunks_needed(q, kb.chunks) for q in questions}

    rows = []
    for name, strategy in strategies.items():
        per_q = []
        for q in questions:
            r = strategy(kb, q, k)
            per_q.append({
                "question": q.text,
                "chunks_needed": needed[q.text],
                "recall": recall(q, r.chunks.values()),
                "searches": r.searches,
                "chunks_retrieved": len(r.chunks),
                "missed": [f.label for f in q.facts if not fact_found(f, r.chunks.values())],
            })
        rows.append({"strategy": name, "questions": per_q,
                     **_summarise(per_q)})
    return {"k": k, "chunks_in_index": len(kb.chunks), "results": rows}


def _mean(xs: list[float]) -> float | None:
    return sum(xs) / len(xs) if xs else None


def _summarise(per_q: list[dict]) -> dict:
    single = [p["recall"] for p in per_q if p["chunks_needed"] == 1]
    multi = [p["recall"] for p in per_q if (p["chunks_needed"] or 0) > 1]
    return {
        "recall": _mean([p["recall"] for p in per_q]),
        "recall_one_chunk": _mean(single),
        "recall_multi_chunk": _mean(multi),
        "fully_answered": sum(p["recall"] == 1.0 for p in per_q),
        "searches_per_question": _mean([p["searches"] for p in per_q]),
        "chunks_per_question": _mean([p["chunks_retrieved"] for p in per_q]),
    }


def format_report(report: dict) -> str:
    rows = report["results"]
    n = len(rows[0]["questions"]) if rows else 0
    multi = sum((q["chunks_needed"] or 0) > 1 for q in rows[0]["questions"]) if rows else 0

    def pct(x: float | None) -> str:
        return "  -  " if x is None else f"{100 * x:5.1f}%"

    lines = [
        (f"{n} questions: {multi} need facts from 2+ chunks, {n - multi} from one chunk. "
         f"Index: {report['chunks_in_index']} chunks, k={report['k']}."),
        "",
        (f"{'strategy':<11} {'recall':>7} {'2+ chunks':>10} {'1 chunk':>8} "
         f"{'complete':>9} {'searches':>9} {'chunks':>7}"),
    ]
    for r in rows:
        lines.append(
            f"{r['strategy']:<11} {pct(r['recall']):>7} {pct(r['recall_multi_chunk']):>10} "
            f"{pct(r['recall_one_chunk']):>8} {r['fully_answered']:>5}/{n:<3} "
            f"{r['searches_per_question']:>9.1f} {r['chunks_per_question']:>7.1f}"
        )
    lines += [
        "",
        "recall: share of needed facts present in what was retrieved.",
        "complete: questions with every fact retrieved. searches/chunks: per question.",
    ]
    return "\n".join(lines)
