"""
Loading documents and cutting them into chunks.

Kept deliberately plain: fixed-size character windows with overlap, over text
whose whitespace has been collapsed. No semantic chunking and no markdown-aware
splitting. Those are real upgrades on a large corpus, but they would be noise
for what this project is about, which is the orchestration on top.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger(__name__)

CHUNK_SIZE = 700
CHUNK_OVERLAP = 120

# Plain-text formats only. PDFs and office documents need a parser each, and a
# bad extraction quietly poisons retrieval, so they are left to a later release.
DOC_SUFFIXES = (".md", ".markdown", ".txt", ".rst")

# A single file this large is almost always a log or a data dump that got caught
# by the glob, not documentation.
MAX_FILE_BYTES = 5 * 1024 * 1024

_SKIP_DIRS = {"node_modules", "__pycache__", "site-packages"}

DEMO_DOCS_DIR = Path(__file__).resolve().parent / "demo_docs"


@dataclass(frozen=True)
class Chunk:
    chunk_id: str  # e.g. "changelog.md#2"
    source: str  # path relative to the docs folder, always with forward slashes
    text: str


def chunk_text(
    source: str,
    text: str,
    size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> list[Chunk]:
    """Cut one document into overlapping fixed-size windows.

    The loop stops as soon as a window reaches the end of the text. Stepping
    blindly over range(0, len, step) instead emits a final window that lies
    entirely inside the one before it whenever the tail is shorter than the
    overlap - a duplicate that crowds a real result out of the top k.
    """
    if size <= 0:
        raise ValueError("chunk size must be positive")
    if not 0 <= overlap < size:
        raise ValueError("overlap must be at least 0 and smaller than the chunk size")

    text = " ".join(text.split())
    if not text:
        return []

    step = size - overlap
    chunks: list[Chunk] = []
    start = 0
    while True:
        chunks.append(
            Chunk(
                chunk_id=f"{source}#{len(chunks)}",
                source=source,
                text=text[start : start + size],
            )
        )
        if start + size >= len(text):
            return chunks
        start += step


def _skipped(rel: Path) -> bool:
    return any(part.startswith(".") or part in _SKIP_DIRS for part in rel.parts[:-1])


def find_documents(docs_dir: Path) -> list[Path]:
    """Every indexable file under docs_dir, in a stable order."""
    root = Path(docs_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"docs folder not found: {root}")
    found = []
    for path in root.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in DOC_SUFFIXES:
            continue
        rel = path.relative_to(root)
        if _skipped(rel) or rel.name.startswith("."):
            continue
        found.append(path)
    return sorted(found, key=lambda p: p.relative_to(root).as_posix())


def load_documents(docs_dir: Path) -> list[tuple[str, str]]:
    """Read every document as (source, text), where source is its relative path."""
    root = Path(docs_dir)
    docs = []
    for path in find_documents(root):
        size = path.stat().st_size
        if size > MAX_FILE_BYTES:
            log.warning("skipping %s: %d bytes is over the %d byte limit",
                        path, size, MAX_FILE_BYTES)
            continue
        # Decode leniently: one stray byte in one file should not stop the
        # whole corpus from loading.
        text = path.read_bytes().decode("utf-8", errors="replace")
        docs.append((path.relative_to(root).as_posix(), text))
    return docs


def build_chunks(
    docs_dir: Path,
    size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> list[Chunk]:
    chunks: list[Chunk] = []
    for source, text in load_documents(docs_dir):
        chunks.extend(chunk_text(source, text, size, overlap))
    return chunks
