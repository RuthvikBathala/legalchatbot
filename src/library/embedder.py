"""One small local embedding model, shared by the index builder and the search."""

from __future__ import annotations

import os
from functools import lru_cache

import numpy as np

MODEL_NAME = "BAAI/bge-small-en-v1.5"
DIMENSIONS = 384


@lru_cache
def _model():
    from fastembed import TextEmbedding

    threads = int(os.getenv("EMBED_THREADS", "0")) or None
    return TextEmbedding(MODEL_NAME, threads=threads)


def embed_passages(texts: list[str], batch_size: int = 32) -> np.ndarray:
    return np.asarray(list(_model().embed(texts, batch_size=batch_size)), dtype="float32")


def embed_queries(texts: list[str]) -> np.ndarray:
    return np.asarray(list(_model().query_embed(texts)), dtype="float32")
