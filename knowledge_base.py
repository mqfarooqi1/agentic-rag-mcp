"""
The retrieval layer. Nothing agentic here yet -- just chunk the docs, embed them,
and do similarity search. Everything else in this repo (the MCP server, the
agents) is a consumer of this.

Kept deliberately plain: a FAISS flat index over normalised MiniLM embeddings,
fixed-size character chunks with overlap. No reranker, no hybrid BM25, no fancy
chunking. Those are the obvious upgrades but they'd be noise for what this repo is
about (the orchestration on top), so I left them out.
"""

from __future__ import annotations

import glob
import os
from dataclasses import dataclass

import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

CHUNK_SIZE = 700
CHUNK_OVERLAP = 120
DOCS_DIR = os.path.join(os.path.dirname(__file__), "docs")
EMBED_MODEL = "all-MiniLM-L6-v2"


@dataclass
class Chunk:
    chunk_id: str          # e.g. "changelog.md#2"
    source: str            # file name
    text: str


@dataclass
class Hit:
    chunk: Chunk
    score: float


def _chunk_text(source: str, text: str) -> list[Chunk]:
    text = " ".join(text.split())
    step = CHUNK_SIZE - CHUNK_OVERLAP
    out = []
    for i, start in enumerate(range(0, max(len(text), 1), step)):
        piece = text[start:start + CHUNK_SIZE]
        if piece.strip():
            out.append(Chunk(chunk_id=f"{source}#{i}", source=source, text=piece))
    return out


class KnowledgeBase:
    """Load docs/, build an index once, expose search() and fetch()."""

    def __init__(self, docs_dir: str = DOCS_DIR, model_name: str = EMBED_MODEL):
        self._embedder = SentenceTransformer(model_name)
        self.chunks: list[Chunk] = []
        for path in sorted(glob.glob(os.path.join(docs_dir, "*.md"))):
            with open(path, "r", encoding="utf-8") as f:
                self.chunks.extend(_chunk_text(os.path.basename(path), f.read()))
        if not self.chunks:
            raise RuntimeError(f"No .md files found in {docs_dir}")

        vecs = self._embedder.encode(
            [c.text for c in self.chunks],
            convert_to_numpy=True, normalize_embeddings=True,
        ).astype("float32")
        self.index = faiss.IndexFlatIP(vecs.shape[1])
        self.index.add(vecs)
        self._by_id = {c.chunk_id: c for c in self.chunks}

    def search(self, query: str, k: int = 4) -> list[Hit]:
        q = self._embedder.encode([query], convert_to_numpy=True,
                                  normalize_embeddings=True).astype("float32")
        scores, idx = self.index.search(q, min(k, len(self.chunks)))
        return [Hit(self.chunks[i], float(s))
                for s, i in zip(scores[0], idx[0]) if i != -1]

    def fetch(self, chunk_id: str) -> Chunk | None:
        return self._by_id.get(chunk_id)

    def sources(self) -> list[str]:
        return sorted({c.source for c in self.chunks})


if __name__ == "__main__":
    kb = KnowledgeBase()
    print(f"Loaded {len(kb.chunks)} chunks from {kb.sources()}\n")
    for q in ["how do I authenticate SqlSource after 3.0",
              "what happens to records that keep failing"]:
        print(f"query: {q}")
        for h in kb.search(q, k=3):
            print(f"  {h.score:.2f}  {h.chunk.chunk_id}: {h.chunk.text[:80]}...")
        print()
