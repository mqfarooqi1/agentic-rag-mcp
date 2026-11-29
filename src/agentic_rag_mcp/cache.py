"""
Where things are kept between runs, and the on-disk cache of chunk embeddings.

Embedding a corpus is the slow part of starting up, and an MCP client launches
the server fresh for every session. So the vectors are cached, keyed by a hash
of the model and every chunk's id and text: change one character of one file
and the key changes, so a stale vector can never be served.

The cache is an optimisation and never a source of truth. Anything wrong with
it - missing, truncated, the wrong shape, unreadable - means "re-embed", not an
error. Files are loaded with pickling disabled, so a planted cache file cannot
run code.
"""

from __future__ import annotations

import hashlib
import logging
import os
import sys
import tempfile
from collections.abc import Iterable
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

APP_NAME = "agentic-rag-mcp"


def cache_root() -> Path:
    """A persistent per-user cache folder, overridable with AGENTIC_RAG_CACHE_DIR."""
    override = os.environ.get("AGENTIC_RAG_CACHE_DIR")
    if override:
        return Path(override).expanduser()
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
        return base / APP_NAME / "Cache"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Caches" / APP_NAME
    base = os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
    return Path(base) / APP_NAME


def corpus_key(model: str, chunks: Iterable[tuple[str, str]]) -> str:
    """Hash of the model and every (chunk_id, text) pair, in order."""
    h = hashlib.sha256()
    h.update(model.encode())
    for chunk_id, text in chunks:
        h.update(b"\x00")
        h.update(chunk_id.encode())
        h.update(b"\x01")
        h.update(text.encode())
    return h.hexdigest()


def _group(docs_dir: Path) -> str:
    """Short stable name for one docs folder, so its old caches can be pruned."""
    return hashlib.sha256(str(Path(docs_dir).resolve()).encode()).hexdigest()[:16]


def _vectors_dir() -> Path:
    return cache_root() / "vectors"


def _path(docs_dir: Path, key: str) -> Path:
    return _vectors_dir() / f"{_group(docs_dir)}-{key[:32]}.npy"


def load_vectors(docs_dir: Path, key: str, expected_rows: int) -> np.ndarray | None:
    path = _path(docs_dir, key)
    if not path.exists():
        return None
    try:
        vecs = np.load(path, allow_pickle=False)
    except (OSError, ValueError) as exc:
        log.warning("ignoring unreadable cache %s: %s", path, exc)
        return None
    if vecs.ndim != 2 or vecs.shape[0] != expected_rows or vecs.dtype != np.float32:
        log.warning("ignoring cache %s: shape %s does not match %d chunks",
                    path, vecs.shape, expected_rows)
        return None
    return vecs


def save_vectors(docs_dir: Path, key: str, vecs: np.ndarray) -> Path | None:
    """Write atomically, then drop older caches for the same folder.

    Returns the path, or None if the cache could not be written; a read-only
    home directory should cost a re-embed next time, not a crash now.
    """
    target = _path(docs_dir, key)
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=target.parent, suffix=".tmp")
        try:
            with os.fdopen(fd, "wb") as fh:
                np.save(fh, np.ascontiguousarray(vecs, dtype=np.float32))
            os.replace(tmp, target)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise
    except OSError as exc:
        log.warning("could not write embedding cache: %s", exc)
        return None

    prefix = f"{_group(docs_dir)}-"
    for old in target.parent.glob(f"{prefix}*.npy"):
        if old == target:
            continue
        try:
            old.unlink(missing_ok=True)
        except OSError as exc:
            log.warning("could not prune stale embedding cache %s: %s", old, exc)
    return target
