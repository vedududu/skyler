"""Embedding model for semantic/episodic memory (SPEC.md section 4).

Runs fully offline/local — memory retrieval must not depend on network
access even when a task itself is offline. `all-mpnet-base-v2` (768-dim,
matches app.db.models.EMBEDDING_DIM) is a reasonable CPU-speed/quality
tradeoff for embeddings specifically (much cheaper to run than the 7B LLM).
"""
from __future__ import annotations

import asyncio
from functools import lru_cache
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

MODEL_NAME = "sentence-transformers/all-mpnet-base-v2"


@lru_cache
def _model() -> "SentenceTransformer":
    # Deferred import: sentence-transformers/torch is a heavy dependency that
    # only needs to be paid for on the first actual embedding call, not at
    # process/module import time.
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(MODEL_NAME)


def _encode(text: str) -> list[float]:
    return _model().encode(text, normalize_embeddings=True).tolist()


async def embed(text: str) -> list[float]:
    # Model load (first call: downloads + reads weights from disk) and
    # .encode() are both blocking CPU/IO work — run off-thread so they don't
    # freeze the whole asyncio event loop (and everything else in this
    # single-process app, e.g. the WebSocket's cancel listener) for the
    # duration.
    return await asyncio.to_thread(_encode, text)
