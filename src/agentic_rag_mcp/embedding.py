"""
Turning text into vectors.

The model is all-MiniLM-L6-v2, run through fastembed on ONNX Runtime rather
than through sentence-transformers. Same weights and the same vectors - cosine
similarity 1.000000 between the two on identical sentences - but without
PyTorch, which is most of a gigabyte of install that a server launched with
one `uvx` command has no business needing.

fastembed keeps its models in the system temp folder by default, which is
wiped on reboot on many Linux systems: the 90 MB model would quietly download
again, and the first search after a restart could stall long enough for an MCP
client to give up. So the model goes in this package's own cache folder unless
FASTEMBED_CACHE_PATH says otherwise.

Anything with a `name` and an `embed(texts) -> float32 array` method is an
Embedder, which is also how the tests run without downloading a model.
"""

from __future__ import annotations

import os
from typing import Protocol, runtime_checkable

import numpy as np

from .cache import cache_root

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


@runtime_checkable
class Embedder(Protocol):
    name: str

    def embed(self, texts: list[str]) -> np.ndarray:
        """Return an (n, dim) float32 array of L2-normalised rows."""
        ...


def normalise(vecs: np.ndarray) -> np.ndarray:
    vecs = np.asarray(vecs, dtype=np.float32)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (vecs / norms).astype(np.float32)


class FastEmbedder:
    """all-MiniLM-L6-v2 (or another fastembed model) on ONNX Runtime."""

    def __init__(self, model_name: str = DEFAULT_MODEL) -> None:
        # Imported here: it pulls in ONNX Runtime, which the parts of this
        # package that never embed anything should not pay for.
        from fastembed import TextEmbedding

        cache_dir = os.environ.get("FASTEMBED_CACHE_PATH") or str(cache_root() / "models")
        self.name = model_name
        self._model = TextEmbedding(model_name, cache_dir=cache_dir)

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            raise ValueError("nothing to embed")
        return normalise(np.asarray(list(self._model.embed(list(texts)))))
