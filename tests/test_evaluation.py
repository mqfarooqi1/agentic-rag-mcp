from __future__ import annotations

from agentic_rag_mcp.corpus import CHUNK_OVERLAP, DEMO_DOCS_DIR, Chunk, build_chunks
from agentic_rag_mcp.evaluation import (
    DEMO_QUESTIONS,
    STRATEGIES,
    Fact,
    Question,
    chunks_needed,
    evaluate,
    fact_found,
    format_report,
    recall,
    split_question,
)
from agentic_rag_mcp.knowledge_base import KnowledgeBase


def norm(s: str) -> str:
    return " ".join(s.split()).lower()


def test_every_evidence_phrase_is_in_its_document() -> None:
    texts = {p.name: norm(p.read_text(encoding="utf-8")) for p in DEMO_DOCS_DIR.glob("*.md")}
    for question in DEMO_QUESTIONS:
        for fact in question.facts:
            for source, phrase in fact.evidence:
                assert norm(phrase) in texts[source], (source, phrase)


def test_phrases_are_shorter_than_the_chunk_overlap() -> None:
    # A phrase shorter than the overlap always lies whole inside some chunk.
    # A longer one could straddle a boundary and never be found.
    for question in DEMO_QUESTIONS:
        for fact in question.facts:
            for _, phrase in fact.evidence:
                assert len(phrase) < CHUNK_OVERLAP, phrase


def test_every_question_is_answerable_from_the_chunks() -> None:
    chunks = build_chunks(DEMO_DOCS_DIR)
    for question in DEMO_QUESTIONS:
        assert chunks_needed(question, chunks) is not None, question.text


def test_the_set_mixes_one_chunk_and_multi_chunk_questions() -> None:
    chunks = build_chunks(DEMO_DOCS_DIR)
    needed = [chunks_needed(q, chunks) for q in DEMO_QUESTIONS]
    assert any(n == 1 for n in needed)
    assert any(n is not None and n > 1 for n in needed)


def test_fact_matching_respects_the_source_and_ignores_layout() -> None:
    fact = Fact("rotation", (("a.md", "rotate keys"),))
    assert fact_found(fact, [Chunk("a.md#0", "a.md", "We  ROTATE\nkeys daily")])
    assert not fact_found(fact, [Chunk("b.md#0", "b.md", "we rotate keys daily")])


def test_recall_is_the_share_of_facts_found() -> None:
    q = Question("q", (Fact("one", (("a.md", "alpha"),)), Fact("two", (("b.md", "beta"),))),
                 ("q",))
    assert recall(q, [Chunk("a.md#0", "a.md", "alpha")]) == 0.5
    assert recall(q, [Chunk("a.md#0", "a.md", "alpha"), Chunk("b.md#0", "b.md", "beta")]) == 1.0


def test_split_question_keeps_the_whole_and_its_clauses() -> None:
    q = "How do I authenticate a SqlSource after 3.0, and is the old approach still supported?"
    parts = split_question(q)
    assert parts[0] == q
    assert "How do I authenticate a SqlSource after 3.0" in parts
    assert "is the old approach still supported" in parts


def test_evaluate_reports_every_strategy(demo_kb: KnowledgeBase) -> None:
    report = evaluate(demo_kb, k=2)
    assert [r["strategy"] for r in report["results"]] == list(STRATEGIES)
    for row in report["results"]:
        assert 0.0 <= row["recall"] <= 1.0
        assert len(row["questions"]) == len(DEMO_QUESTIONS)
    single = next(r for r in report["results"] if r["strategy"] == "single")
    assert single["searches_per_question"] == 1.0
    table = format_report(report)
    assert "strategy" in table and "planned" in table
