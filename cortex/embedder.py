"""Embedding module — local embedding generation with a fast ONNX backend.

Prefers fastembed (ONNX, ~2s cold start) and falls back to
sentence-transformers (torch, ~18s cold start). Both run the same
all-MiniLM-L6-v2 weights, so their vectors are retrieval-compatible
with embeddings already stored in the database.
"""

import struct
import logging

from cortex.config import EMBEDDING_DIM, EMBEDDING_MODEL

log = logging.getLogger(__name__)

_backend = None  # tuple of (name, encode_fn) once loaded


def _load_backend():
    """Load the embedding backend (lazy singleton).

    Returns (name, encode_fn) where encode_fn(list[str]) -> list of
    L2-normalized float vectors.
    """
    global _backend
    if _backend is not None:
        return _backend

    try:
        from fastembed import TextEmbedding
        import numpy as np

        model = TextEmbedding(f"sentence-transformers/{EMBEDDING_MODEL}")

        def encode(texts):
            vecs = []
            for v in model.embed(texts):
                norm = np.linalg.norm(v)
                vecs.append(v / norm if norm > 0 else v)
            return vecs

        _backend = ("fastembed", encode)
    except ImportError:
        import sys
        print(f"Loading embedding model '{EMBEDDING_MODEL}'...", file=sys.stderr)
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(EMBEDDING_MODEL)

        def encode(texts):
            return list(model.encode(texts, normalize_embeddings=True))

        _backend = ("sentence-transformers", encode)

    return _backend


def backend_name() -> str:
    """Name of the active embedding backend."""
    return _load_backend()[0]


def _to_bytes(embedding) -> bytes:
    """Pack a numpy float array into bytes for sqlite-vec."""
    floats = embedding.tolist()
    return struct.pack(f"{len(floats)}f", *floats)


def embed(text: str) -> bytes:
    """Embed a single text string. Returns packed float32 bytes, L2-normalized."""
    if not text.strip():
        return struct.pack(f"{EMBEDDING_DIM}f", *([0.0] * EMBEDDING_DIM))
    if len(text) > 5000:
        log.warning("Text length %d exceeds 5000 chars; truncation handled by model", len(text))
    _, encode = _load_backend()
    return _to_bytes(encode([text])[0])


def embed_batch(texts: list[str]) -> list[bytes]:
    """Embed multiple texts at once. Returns list of packed float32 bytes."""
    if not texts:
        return []
    for t in texts:
        if len(t) > 5000:
            log.warning("Batch text length %d exceeds 5000 chars", len(t))
    _, encode = _load_backend()
    return [_to_bytes(v) for v in encode(texts)]


def embed_query(text: str) -> bytes:
    """Embed a query string. Alias for embed() for clarity at call sites."""
    return embed(text)
