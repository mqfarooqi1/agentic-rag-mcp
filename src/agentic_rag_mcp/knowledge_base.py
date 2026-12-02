"""
The retrieval layer. Nothing agentic here: chunk the documents, embed them, and
answer similarity searches. Everything else in this package - the MCP server
and the agents - is a consumer of this.

Kept deliberately plain: a FAISS flat inner-product index over normalised
MiniLM embeddings, so a score is a cosine similarity. No reranker and no hybrid
BM25. Those are the obvious quality upgrades, but the point of this project is
the orchestration on top, so the retriever is intentionally the simple part.
"""

from __future__ import annotations

import threading
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import faiss
import numpy as np

from .cache import corpus_key, load_vectors, save_vectors
from .corpus import CHUNK_OVERLAP, CHUNK_SIZE, DEMO_DOCS_DIR, DOC_SUFFIXES, Chunk, build_chunks
from .embedding import Embedder, FastEmbedder


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float


class UnknownSourceError(ValueError):
    """A search named a document outside the indexed source inventory."""


class KnowledgeBase:
    """Load a folder of documents, index it once, and answer searches."""

    def __init__(
        self,
        docs_dir: str | Path | None = None,
        *,
        embedder: Embedder | None = None,
        chunk_size: int = CHUNK_SIZE,
        chunk_overlap: int = CHUNK_OVERLAP,
        use_cache: bool = True,
    ) -> None:
        self.docs_dir = (
            Path(docs_dir).expanduser().resolve() if docs_dir is not None else DEMO_DOCS_DIR
        )
        self.chunks: list[Chunk] = build_chunks(self.docs_dir, chunk_size, chunk_overlap)
        if not self.chunks:
            raise ValueError(
                f"no indexable text under {self.docs_dir} "
                f"(looked for {', '.join(DOC_SUFFIXES)} files)"
            )

        self._embedder = embedder if embedder is not None else FastEmbedder()
        key = corpus_key(self._embedder.name, ((c.chunk_id, c.text) for c in self.chunks))

        vecs = load_vectors(self.docs_dir, key, len(self.chunks)) if use_cache else None
        self.from_cache = vecs is not None
        if vecs is None:
            vecs = self._embedder.embed([c.text for c in self.chunks])
            if use_cache:
                save_vectors(self.docs_dir, key, vecs)

        self.dim = int(vecs.shape[1])
        self.index = faiss.IndexFlatIP(self.dim)
        self.index.add(vecs)
        self._by_id = {c.chunk_id: c for c in self.chunks}
        source_indices: dict[str, list[int]] = defaultdict(list)
        for index, chunk in enumerate(self.chunks):
            source_indices[chunk.source].append(index)
        self._source_indices = {
            name: np.asarray(indices, dtype=np.int64) for name, indices in source_indices.items()
        }
        # The MCP server may run tool calls on worker threads. Searches are
        # cheap, so one lock around embedding the query is the simple way to
        # avoid depending on the embedder's own thread-safety.
        self._lock = threading.Lock()

    def search(self, query: str, k: int = 4, *, source: str | None = None) -> list[Hit]:
        query = query.strip()
        if not query:
            raise ValueError("query must not be empty")
        if k < 1:
            raise ValueError("k must be at least 1")
        count = len(self.chunks)
        params = None
        if source is not None:
            indices = self._source_indices.get(source)
            if indices is None:
                raise UnknownSourceError(f"unknown indexed source {source!r}")
            count = len(indices)
            params = faiss.SearchParameters(sel=faiss.IDSelectorBatch(indices))
        with self._lock:
            q = self._embedder.embed([query])
            scores, idx = self.index.search(q, min(k, count), params=params)
        return [
            Hit(self.chunks[i], float(s))
            for s, i in zip(scores[0], idx[0], strict=True)
            if i != -1
        ]

    def fetch(self, chunk_id: str) -> Chunk | None:
        return self._by_id.get(chunk_id)

    def sources(self) -> list[str]:
        return sorted(self._source_indices)

    def stats(self) -> dict:
        return {
            "docs_dir": str(self.docs_dir),
            "documents": len(self.sources()),
            "chunks": len(self.chunks),
            "embedding_model": self._embedder.name,
            "dimensions": self.dim,
            "loaded_from_cache": self.from_cache,
        }
