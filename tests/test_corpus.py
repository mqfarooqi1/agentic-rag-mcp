from __future__ import annotations

import itertools
import random
import string
from pathlib import Path

import pytest

from agentic_rag_mcp import corpus
from agentic_rag_mcp.corpus import build_chunks, chunk_text, find_documents, load_documents


def test_chunks_overlap_and_rebuild_the_text() -> None:
    text = "".join(chr(97 + i % 26) for i in range(2000))
    chunks = chunk_text("doc.md", text, size=700, overlap=120)
    assert [c.chunk_id for c in chunks] == [f"doc.md#{i}" for i in range(4)]
    for prev, cur in itertools.pairwise(chunks):
        assert prev.text[-120:] == cur.text[:120]
    rebuilt = chunks[0].text + "".join(c.text[120:] for c in chunks[1:])
    assert rebuilt == text


@pytest.mark.parametrize("length,expected", [(700, 1), (1200, 2), (1281, 3)])
def test_no_redundant_tail_chunk(length: int, expected: int) -> None:
    # range(0, len, step) used to emit one more window, lying wholly inside
    # the one before it, whenever the tail was shorter than the overlap.
    assert len(chunk_text("d.md", "x" * length, size=700, overlap=120)) == expected


def test_no_chunk_is_contained_in_its_predecessor() -> None:
    # Random text, not a repeating alphabet: with periodic text a short tail
    # can match somewhere inside the previous chunk by coincidence of the
    # period, so a substring check would not test what it claims to.
    rng = random.Random(0)
    for length in range(1, 3000, 37):
        text = "".join(rng.choices(string.ascii_letters + string.digits, k=length))
        chunks = chunk_text("d.md", text, size=700, overlap=120)
        for prev, cur in itertools.pairwise(chunks):
            assert cur.text not in prev.text, length


def test_whitespace_is_collapsed() -> None:
    [chunk] = chunk_text("d.md", "one\n\n  two\tthree  ")
    assert chunk.text == "one two three"


def test_blank_text_gives_no_chunks() -> None:
    assert chunk_text("d.md", " \n\t ") == []


@pytest.mark.parametrize("size,overlap", [(0, 0), (100, 100), (100, -1)])
def test_invalid_sizes_are_rejected(size: int, overlap: int) -> None:
    with pytest.raises(ValueError):
        chunk_text("d.md", "text", size=size, overlap=overlap)


def test_finds_supported_files_and_skips_the_rest(docs: Path) -> None:
    (docs / ".git").mkdir()
    (docs / ".git" / "config.md").write_text("secret", encoding="utf-8")
    (docs / "node_modules" / "pkg").mkdir(parents=True)
    (docs / "node_modules" / "pkg" / "readme.md").write_text("vendored", encoding="utf-8")
    (docs / ".hidden.md").write_text("hidden", encoding="utf-8")
    (docs / "image.png").write_bytes(b"\x89PNG")
    (docs / "UPPER.MD").write_text("upper-case suffix", encoding="utf-8")

    rel = [p.relative_to(docs).as_posix() for p in find_documents(docs)]
    assert rel == ["UPPER.MD", "alpha.md", "guides/beta.txt", "notes.rst"]


def test_sources_use_forward_slashes(docs: Path) -> None:
    sources = [s for s, _ in load_documents(docs)]
    assert "guides/beta.txt" in sources


def test_missing_folder_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        find_documents(tmp_path / "nope")


def test_undecodable_bytes_do_not_stop_loading(docs: Path) -> None:
    (docs / "bad.md").write_bytes(b"caf\xe9 and more text")
    loaded = dict(load_documents(docs))
    assert loaded["bad.md"].startswith("caf")


def test_oversized_files_are_skipped(docs: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(corpus, "MAX_FILE_BYTES", 50)
    (docs / "huge.md").write_text("x" * 200, encoding="utf-8")
    assert "huge.md" not in dict(load_documents(docs))


def test_demo_docs_ship_with_the_package() -> None:
    chunks = build_chunks(corpus.DEMO_DOCS_DIR)
    assert {c.source for c in chunks} == {
        "api_reference.md", "changelog.md", "faq.md", "migration_guide.md", "overview.md"}
