from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from agentic_rag_mcp.corpus import DEMO_DOCS_DIR
from agentic_rag_mcp.knowledge_base import KnowledgeBase

from .conftest import HashEmbedder


def corpus_embeds(embedder: HashEmbedder) -> int:
    """Embedding calls for the corpus, as opposed to single-query calls."""
    return sum(1 for batch in embedder.calls if len(batch) > 1)


def test_search_ranks_the_matching_chunk_first(docs: Path, embedder: HashEmbedder) -> None:
    kb = KnowledgeBase(docs, embedder=embedder)
    hits = kb.search("how often are signing keys rotated", k=2)
    assert hits[0].chunk.source == "alpha.md"
    assert hits[0].score > hits[1].score


def test_k_is_clamped_and_validated(docs: Path, embedder: HashEmbedder) -> None:
    kb = KnowledgeBase(docs, embedder=embedder)
    assert len(kb.search("release", k=50)) == len(kb.chunks)
    with pytest.raises(ValueError, match="k must"):
        kb.search("release", k=0)
    with pytest.raises(ValueError, match="empty"):
        kb.search("   ")


def test_fetch_sources_and_stats(docs: Path, embedder: HashEmbedder) -> None:
    kb = KnowledgeBase(docs, embedder=embedder)
    assert kb.sources() == ["alpha.md", "guides/beta.txt", "notes.rst"]
    assert kb.fetch("alpha.md#0").source == "alpha.md"
    assert kb.fetch("missing#0") is None
    stats = kb.stats()
    assert stats["documents"] == 3
    assert stats["chunks"] == len(kb.chunks)
    assert stats["embedding_model"] == "hash-test"
    assert stats["dimensions"] == HashEmbedder.dim


def test_second_build_reuses_the_cache(docs: Path) -> None:
    first = HashEmbedder()
    assert KnowledgeBase(docs, embedder=first).from_cache is False
    second = HashEmbedder()
    kb = KnowledgeBase(docs, embedder=second)
    assert kb.from_cache is True
    assert second.calls == []  # nothing embedded: the vectors came from disk
    assert kb.search("migration", k=1)[0].chunk.source == "guides/beta.txt"


def test_editing_a_file_invalidates_the_cache(docs: Path) -> None:
    KnowledgeBase(docs, embedder=HashEmbedder())
    (docs / "alpha.md").write_text("The alpha service now rotates keys weekly.",
                                   encoding="utf-8")
    again = HashEmbedder()
    kb = KnowledgeBase(docs, embedder=again)
    assert kb.from_cache is False
    assert corpus_embeds(again) == 1
    assert "weekly" in kb.fetch("alpha.md#0").text


def test_a_corrupt_cache_is_ignored(docs: Path, isolated_env: Path) -> None:
    KnowledgeBase(docs, embedder=HashEmbedder())
    [cached] = (isolated_env / "vectors").glob("*.npy")
    cached.write_bytes(b"not a numpy file")
    kb = KnowledgeBase(docs, embedder=HashEmbedder())
    assert kb.from_cache is False
    assert kb.search("signing keys", k=1)[0].chunk.source == "alpha.md"


def test_a_cache_of_the_wrong_shape_is_ignored(docs: Path, isolated_env: Path) -> None:
    KnowledgeBase(docs, embedder=HashEmbedder())
    [cached] = (isolated_env / "vectors").glob("*.npy")
    np.save(cached, np.zeros((1, 4), dtype=np.float32))
    assert KnowledgeBase(docs, embedder=HashEmbedder()).from_cache is False


def test_stale_caches_are_pruned(docs: Path, isolated_env: Path) -> None:
    KnowledgeBase(docs, embedder=HashEmbedder())
    (docs / "notes.rst").write_text("Gamma caches nothing now.", encoding="utf-8")
    KnowledgeBase(docs, embedder=HashEmbedder())
    assert len(list((isolated_env / "vectors").glob("*.npy"))) == 1


def test_unremovable_stale_cache_does_not_break_indexing(
    docs: Path, isolated_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    KnowledgeBase(docs, embedder=HashEmbedder())
    [stale] = (isolated_env / "vectors").glob("*.npy")
    unlink = Path.unlink

    def unlink_unless_stale(path: Path, *args, **kwargs) -> None:
        if path == stale:
            raise PermissionError("cache file is in use")
        unlink(path, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", unlink_unless_stale)
    (docs / "notes.rst").write_text("Gamma caches nothing now.", encoding="utf-8")
    kb = KnowledgeBase(docs, embedder=HashEmbedder())
    assert kb.from_cache is False
    assert kb.search("database migration", k=1)[0].chunk.source == "guides/beta.txt"
    assert KnowledgeBase(docs, embedder=HashEmbedder()).from_cache is True


def test_an_unwritable_cache_does_not_break_indexing(
    docs: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    blocker = tmp_path / "a-file-not-a-folder"
    blocker.write_text("x", encoding="utf-8")
    monkeypatch.setenv("AGENTIC_RAG_CACHE_DIR", str(blocker))
    kb = KnowledgeBase(docs, embedder=HashEmbedder())
    assert kb.search("database migration", k=1)[0].chunk.source == "guides/beta.txt"


def test_a_folder_without_documents_is_a_clear_error(tmp_path: Path) -> None:
    (tmp_path / "empty").mkdir()
    (tmp_path / "empty" / "data.csv").write_text("a,b", encoding="utf-8")
    with pytest.raises(ValueError, match=r"\.md"):
        KnowledgeBase(tmp_path / "empty", embedder=HashEmbedder())


def test_defaults_to_the_demo_docs(embedder: HashEmbedder) -> None:
    kb = KnowledgeBase(None, embedder=embedder, use_cache=False)
    assert kb.docs_dir == DEMO_DOCS_DIR
    assert len(kb.sources()) == 5
