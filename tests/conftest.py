from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np
import pytest

from agentic_rag_mcp.cache import cache_root
from agentic_rag_mcp.knowledge_base import KnowledgeBase

# Resolved before any test redirects the cache, so the integration tests can
# reuse a model that is already downloaded instead of fetching 90 MB each run.
REAL_MODEL_CACHE = os.environ.get("FASTEMBED_CACHE_PATH") or str(cache_root() / "models")


class HashEmbedder:
    """Bag-of-words hashed into 256 dimensions.

    A test double: no model, no download, deterministic, and lexical enough
    that a query sharing words with a chunk ranks it first.
    """

    name = "hash-test"
    dim = 256

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def embed(self, texts: list[str]) -> np.ndarray:
        self.calls.append(list(texts))
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            for word in text.lower().split():
                word = word.strip(".,;:!?()[]`*#\"'")
                if word:
                    out[i, int(hashlib.md5(word.encode()).hexdigest(), 16) % self.dim] += 1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return out / norms


@pytest.fixture(autouse=True)
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Every test gets its own cache and none of the developer's settings."""
    cache = tmp_path / "cache"
    monkeypatch.setenv("AGENTIC_RAG_CACHE_DIR", str(cache))
    for name in ("AGENTIC_RAG_DOCS", "AGENTIC_RAG_MODEL", "AGENTIC_RAG_EFFORT"):
        monkeypatch.delenv(name, raising=False)
    return cache


@pytest.fixture
def embedder() -> HashEmbedder:
    return HashEmbedder()


@pytest.fixture
def docs(tmp_path: Path) -> Path:
    root = tmp_path / "docs"
    (root / "guides").mkdir(parents=True)
    (root / "alpha.md").write_text(
        "# Alpha\n\nThe alpha service rotates its signing keys every ninety days.\n",
        encoding="utf-8")
    (root / "guides" / "beta.txt").write_text(
        "Beta deployments need a database migration before the release window.\n",
        encoding="utf-8")
    (root / "notes.rst").write_text(
        "Gamma\n=====\n\nGamma caches responses for five minutes.\n", encoding="utf-8")
    return root


@pytest.fixture
def demo_kb(embedder: HashEmbedder) -> KnowledgeBase:
    return KnowledgeBase(None, embedder=embedder, use_cache=False)
