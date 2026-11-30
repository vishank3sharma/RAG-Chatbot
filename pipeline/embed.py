"""Phase 3 — Embedding.

Encodes every chunk with ``all-MiniLM-L6-v2`` and saves the matrix to
``store/embeddings/vectors.npz`` (``ids`` and ``vectors``, in chunk order).

Run with::

    python -m pipeline.embed

The model loads lazily through :func:`embed_texts`, so importing this module —
and the unit tests — never touches torch. No network is used apart from the
one-off model download on first run.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

import config

CHUNKS_PATH = config.ROOT / "store" / "chunks" / "chunks.jsonl"
CORPUS_PATH = config.ROOT / "store" / "corpus.json"
EMBEDDINGS_PATH = config.ROOT / "store" / "embeddings" / "vectors.npz"

EXPECTED_PAGES = 5
EMBEDDING_DIM = 384

_MODEL = None


class EmbedError(Exception):
    """The embedding run cannot proceed."""


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #


def get_model():
    """Load the sentence-transformer once, on first use."""
    global _MODEL
    if _MODEL is None:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(config.EMBEDDING_MODEL)
        # Renamed in sentence-transformers 6; keep the old name as a fallback.
        dimension_of = getattr(model, "get_embedding_dimension", None) or (
            model.get_sentence_embedding_dimension
        )
        dimension = dimension_of()
        dimension = dimension_of()
        if dimension != EMBEDDING_DIM:
            raise EmbedError(
                f"{config.EMBEDDING_MODEL} produces {dimension}-d vectors, expected {EMBEDDING_DIM}"
            )
        _MODEL = model
    return _MODEL


def embed_texts(texts: list[str]) -> np.ndarray:
    """Return a ``(len(texts), 384)`` float32 matrix.

    Exposed for phase 6 so questions go through the same model load path.
    """
    if not texts:
        return np.zeros((0, EMBEDDING_DIM), dtype=np.float32)

    vectors = get_model().encode(
        texts,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    vectors = np.asarray(vectors, dtype=np.float32)
    if vectors.ndim != 2 or vectors.shape != (len(texts), EMBEDDING_DIM):
        raise EmbedError(f"unexpected embedding shape {vectors.shape}")
    return vectors


# --------------------------------------------------------------------------- #
# Input
# --------------------------------------------------------------------------- #


def corpus_ids(path: Path | None = None) -> list[str]:
    """Return the five allowlist page ids."""
    path = path or CORPUS_PATH
    if not path.exists():
        raise EmbedError(f"missing allowlist: {path}")
    records = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(records, list) or len(records) != EXPECTED_PAGES:
        raise EmbedError(f"allowlist must contain exactly {EXPECTED_PAGES} records")
    return [record["id"] for record in records]


def read_chunks(path: Path | None = None) -> list[dict]:
    """Read ``chunks.jsonl`` and refuse anything but the five allowlist pages."""
    path = path or CHUNKS_PATH
    if not path.exists():
        raise EmbedError(f"missing chunks file: {path}; run `python -m pipeline.chunk` first")

    chunks: list[dict] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            chunk = json.loads(line)
        except json.JSONDecodeError as exc:
            raise EmbedError(f"{path}:{line_number}: {exc}") from exc
        if not isinstance(chunk, dict) or "chunk_id" not in chunk or "text" not in chunk:
            raise EmbedError(f"{path}:{line_number}: missing chunk_id or text")
        chunks.append(chunk)

    if not chunks:
        raise EmbedError(f"{path} contains no chunks")

    expected = set(corpus_ids())
    found = {chunk["page_id"] for chunk in chunks}
    if found != expected:
        raise EmbedError(
            f"chunk page ids {sorted(found)} do not match the allowlist {sorted(expected)}"
        )
    return chunks


# --------------------------------------------------------------------------- #
# Output
# --------------------------------------------------------------------------- #


def write_vectors(ids: list[str], vectors: np.ndarray) -> Path:
    """Write ``ids`` and ``vectors`` to the npz file, replacing it atomically."""
    EMBEDDINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary = EMBEDDINGS_PATH.with_suffix(".tmp.npz")
    np.savez(temporary, ids=np.array(ids, dtype=str), vectors=vectors)
    temporary.replace(EMBEDDINGS_PATH)
    return EMBEDDINGS_PATH


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #


def main() -> int:
    try:
        chunks = read_chunks()
    except EmbedError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    texts = [chunk["text"] for chunk in chunks]
    ids = [chunk["chunk_id"] for chunk in chunks]

    print(f"embedding {len(texts)} chunks with {config.EMBEDDING_MODEL} ...")
    try:
        vectors = embed_texts(texts)
    except EmbedError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if vectors.shape != (len(texts), EMBEDDING_DIM):
        print(
            f"error: expected {(len(texts), EMBEDDING_DIM)}, got {vectors.shape}", file=sys.stderr
        )
        return 1

    write_vectors(ids, vectors)
    print(f"wrote {vectors.shape[0]} x {vectors.shape[1]} vectors -> {EMBEDDINGS_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
