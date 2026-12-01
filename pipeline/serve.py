"""Serverless retrieval backend.

The local pipeline uses Chroma plus ``sentence-transformers`` (torch). Neither
fits a Vercel Function: the filesystem is read-only and torch is far too large.
This module keeps the same retrieval contract with a much smaller footprint:

* the corpus vectors and chunks are committed under ``deploy/``;
* the question is encoded by a quantized ONNX export of the same
  ``all-MiniLM-L6-v2`` model (no torch);
* cosine similarity runs in memory with numpy.

``similarity`` is still ``cosine(query, chunk)`` in ``[0, 1]``, so
:func:`pipeline.retrieve.is_weak` and ``MIN_SIMILARITY`` keep their meaning.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

import config

DEPLOY_DIR = config.ROOT / "deploy"
CHUNKS_PATH = DEPLOY_DIR / "chunks.jsonl"
VECTORS_PATH = DEPLOY_DIR / "vectors.npz"
MODEL_PATH = DEPLOY_DIR / "model" / "model.onnx"
TOKENIZER_PATH = DEPLOY_DIR / "model" / "tokenizer.json"

EMBEDDING_DIM = 384
EXPECTED_PAGES = 5
MAX_SEQUENCE_LENGTH = 256

HIT_FIELDS = (
    "chunk_id",
    "page_id",
    "title",
    "url",
    "factsheet_url",
    "section",
    "fetched_at",
    "text",
    "similarity",
)


class ServeError(Exception):
    """The deploy artifacts or the ONNX model cannot be used."""


# --------------------------------------------------------------------------- #
# Artifacts
# --------------------------------------------------------------------------- #


@lru_cache(maxsize=1)
def load_chunks() -> tuple[dict, ...]:
    """Read ``deploy/chunks.jsonl`` once and require the five pages."""
    if not CHUNKS_PATH.exists():
        raise ServeError(f"missing chunks file: {CHUNKS_PATH}")

    chunks: list[dict] = []
    for line_number, line in enumerate(CHUNKS_PATH.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            chunk = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ServeError(f"{CHUNKS_PATH}:{line_number}: {exc}") from exc
        if not isinstance(chunk, dict) or "chunk_id" not in chunk or "text" not in chunk:
            raise ServeError(f"{CHUNKS_PATH}:{line_number}: missing chunk_id or text")
        chunks.append(chunk)

    if not chunks:
        raise ServeError(f"{CHUNKS_PATH} contains no chunks")
    page_ids = {chunk["page_id"] for chunk in chunks}
    if len(page_ids) != EXPECTED_PAGES:
        raise ServeError(f"expected {EXPECTED_PAGES} page ids, found {sorted(page_ids)}")
    return tuple(chunks)


@lru_cache(maxsize=1)
def load_vectors() -> np.ndarray:
    """Read the committed vectors and return unit-length float32 rows."""
    if not VECTORS_PATH.exists():
        raise ServeError(f"missing vectors file: {VECTORS_PATH}")

    chunks = load_chunks()
    with np.load(VECTORS_PATH) as data:
        ids = [str(value) for value in data["ids"]]
        vectors = np.asarray(data["vectors"], dtype=np.float32)

    if ids != [chunk["chunk_id"] for chunk in chunks]:
        raise ServeError("vector ids do not match chunk ids in order")
    if vectors.shape != (len(chunks), EMBEDDING_DIM):
        raise ServeError(f"vectors shape {vectors.shape} does not match {len(chunks)} chunks")

    norms = np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-9)
    return vectors / norms


def pages_indexed() -> int:
    """Distinct page ids available to the serverless index."""
    try:
        chunks = load_chunks()
    except ServeError:
        return 0
    return len({chunk["page_id"] for chunk in chunks})


# --------------------------------------------------------------------------- #
# Query encoder
# --------------------------------------------------------------------------- #


class _OnnxEncoder:
    """Mean-pooled, L2-normalised MiniLM embeddings through onnxruntime."""

    def __init__(self, model_path: Path, tokenizer_path: Path):
        try:
            import onnxruntime as ort
            from tokenizers import Tokenizer
        except ImportError as exc:  # pragma: no cover - deployment misconfiguration
            raise ServeError(
                "onnxruntime and tokenizers are required for RETRIEVAL_BACKEND=numpy"
            ) from exc

        if not model_path.exists() or not tokenizer_path.exists():
            raise ServeError(f"missing model files under {model_path.parent}")

        self._tokenizer = Tokenizer.from_file(str(tokenizer_path))
        self._tokenizer.enable_truncation(max_length=MAX_SEQUENCE_LENGTH)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        self._session = ort.InferenceSession(
            str(model_path),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        self._output = self._session.get_outputs()[0].name

    def encode(self, texts: list[str]) -> np.ndarray:
        encoded = [self._tokenizer.encode(text) for text in texts]
        width = max(len(item.ids) for item in encoded)

        input_ids = np.zeros((len(texts), width), dtype=np.int64)
        attention = np.zeros((len(texts), width), dtype=np.int64)
        token_types = np.zeros((len(texts), width), dtype=np.int64)
        for row, item in enumerate(encoded):
            length = len(item.ids)
            input_ids[row, :length] = item.ids
            attention[row, :length] = item.attention_mask
            token_types[row, :length] = item.type_ids

        hidden = self._session.run(
            [self._output],
            {
                "input_ids": input_ids,
                "attention_mask": attention,
                "token_type_ids": token_types,
            },
        )[0]

        mask = attention[..., None].astype(np.float32)
        pooled = (hidden * mask).sum(axis=1) / np.maximum(mask.sum(axis=1), 1e-9)
        norms = np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-9)
        return (pooled / norms).astype(np.float32)


@lru_cache(maxsize=1)
def encoder() -> _OnnxEncoder:
    """Load the ONNX encoder once per function instance."""
    return _OnnxEncoder(MODEL_PATH, TOKENIZER_PATH)


def embed_query(question: str) -> np.ndarray:
    """Return a unit-length ``(384,)`` vector for *question*."""
    if not question or not question.strip():
        raise ServeError("question must not be empty")
    return encoder().encode([question])[0]


# --------------------------------------------------------------------------- #
# Retrieval
# --------------------------------------------------------------------------- #


def _hit(chunk: dict, similarity: float) -> dict:
    return {
        "chunk_id": chunk["chunk_id"],
        "page_id": chunk.get("page_id", ""),
        "title": chunk.get("title", ""),
        "url": chunk.get("url", ""),
        "factsheet_url": chunk.get("factsheet_url", ""),
        "section": chunk.get("section", ""),
        "fetched_at": chunk.get("fetched_at", ""),
        "text": chunk.get("text", ""),
        "similarity": float(similarity),
    }


def retrieve_query(question: str, client=None, top_k: int | None = None) -> list[dict]:
    """Return up to ``TOP_K`` chunks for *question*, best first.

    ``client`` is accepted and ignored so callers can swap this backend for
    :func:`pipeline.retrieve.retrieve_query` without changing their code.
    """
    from guardrails.intent import mentioned_scheme

    if not question or not question.strip():
        return []

    top_k = top_k or config.TOP_K
    preferred = mentioned_scheme(question)

    chunks = load_chunks()
    vectors = load_vectors()
    query_vector = embed_query(question)

    count = len(chunks)
    pool = min(max(top_k * 4, top_k), count)
    similarities = vectors @ query_vector
    order = np.argsort(-similarities)[:pool]
    hits = [_hit(chunks[index], similarities[index]) for index in order]

    if preferred:
        hits.sort(key=lambda hit: (hit["page_id"] != preferred, -hit["similarity"]))
    else:
        hits.sort(key=lambda hit: -hit["similarity"])

    return hits[:top_k]


def is_weak(hits: list[dict], threshold: float | None = None) -> bool:
    """True when there is nothing to answer from, or the best hit is below the floor."""
    threshold = config.MIN_SIMILARITY if threshold is None else threshold
    return not hits or hits[0]["similarity"] < threshold
