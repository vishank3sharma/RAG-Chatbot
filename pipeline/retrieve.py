"""Phase 4 — Retrieval index, and phase 6 — query retrieval.

Builds a persistent Chroma collection from the saved vectors:

    python -m pipeline.retrieve

This is a full rebuild, never an upsert: the collection is deleted and
recreated, then every chunk is added with its precomputed vector (no
re-encoding here). If the read-back checks fail, the collection is deleted so
a bad index can never be queried.

``retrieve_query(question)`` embeds a question, searches the collection, and
returns up to ``TOP_K`` chunks with a ``similarity`` score (``1 - distance``).
"""

from __future__ import annotations

import contextlib
import json
import sys
from pathlib import Path

import numpy as np

import config
from pipeline import embed

CHUNKS_PATH = embed.CHUNKS_PATH
EMBEDDINGS_PATH = embed.EMBEDDINGS_PATH
CORPUS_PATH = embed.CORPUS_PATH

COLLECTION_NAME = config.COLLECTION
EXPECTED_PAGES = 5

METADATA_FIELDS = ("page_id", "title", "url", "factsheet_url", "section", "fetched_at")


class IndexBuildError(Exception):
    """The index build cannot proceed or produced a bad collection."""


def chroma_path() -> Path:
    """Absolute ``CHROMA_PATH``, resolved against the project root."""
    path = Path(config.CHROMA_PATH)
    return path if path.is_absolute() else config.ROOT / path


# --------------------------------------------------------------------------- #
# Inputs
# --------------------------------------------------------------------------- #


def load_inputs(
    chunks_path: Path | None = None,
    vectors_path: Path | None = None,
) -> tuple[list[dict], np.ndarray]:
    """Load chunks and vectors, refusing anything that is not the five pages."""
    try:
        chunks = embed.read_chunks(chunks_path)
    except embed.EmbedError as exc:
        raise IndexBuildError(str(exc)) from exc
    vectors_path = vectors_path or EMBEDDINGS_PATH
    if not vectors_path.exists():
        raise IndexBuildError(
            f"missing vectors file: {vectors_path}; run `python -m pipeline.embed`"
        )

    with np.load(vectors_path) as data:
        ids = [str(value) for value in data["ids"]]
        vectors = np.asarray(data["vectors"], dtype=np.float32)

    chunk_ids = [chunk["chunk_id"] for chunk in chunks]
    if ids != chunk_ids:
        raise IndexBuildError("vector ids do not match chunk ids in order")
    if vectors.shape != (len(chunks), embed.EMBEDDING_DIM):
        raise IndexBuildError(f"vectors shape {vectors.shape} does not match {len(chunks)} chunks")

    page_ids = {chunk["page_id"] for chunk in chunks}
    if len(page_ids) != EXPECTED_PAGES:
        raise IndexBuildError(f"expected {EXPECTED_PAGES} page ids, found {sorted(page_ids)}")

    return chunks, vectors


def allowlisted_urls(corpus_path: Path | None = None) -> set[str]:
    corpus_path = corpus_path or CORPUS_PATH
    records = json.loads(corpus_path.read_text(encoding="utf-8"))
    return {record["url"] for record in records}


# --------------------------------------------------------------------------- #
# Chroma
# --------------------------------------------------------------------------- #


def create_client(path: Path | None = None):
    """Open (or create) the persistent Chroma store."""
    import chromadb

    path = path or chroma_path()
    path.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(path))


def metadata_for(chunk: dict) -> dict:
    """Chroma metadata must be scalars with no nulls."""
    metadata = {}
    for field in METADATA_FIELDS:
        value = chunk.get(field, "")
        metadata[field] = "" if value is None else str(value)
    return metadata


def reset_collection(client):
    """Drop any existing collection and create a cosine one."""
    with contextlib.suppress(Exception):
        client.delete_collection(name=COLLECTION_NAME)
    return client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def verify_collection(
    collection,
    allowed_urls: set[str],
    allowed_page_ids: set[str],
    expected_count: int,
) -> dict:
    """Read the collection back and return its id/url/page-id facts."""
    stored = collection.get(include=["metadatas"])
    metadatas = stored.get("metadatas") or []

    if len(metadatas) != expected_count:
        raise IndexBuildError(
            f"collection holds {len(metadatas)} records, expected {expected_count}"
        )

    bad_urls = [meta.get("url") for meta in metadatas if meta.get("url") not in allowed_urls]
    if bad_urls:
        raise IndexBuildError(f"collection contains non-allowlisted urls: {sorted(set(bad_urls))}")

    bad_pages = [
        meta.get("page_id") for meta in metadatas if meta.get("page_id") not in allowed_page_ids
    ]
    if bad_pages:
        raise IndexBuildError(f"collection contains unknown page ids: {sorted(set(bad_pages))}")

    page_ids = {meta.get("page_id") for meta in metadatas}
    if len(page_ids) != EXPECTED_PAGES:
        raise IndexBuildError(f"collection spans {len(page_ids)} pages, expected {EXPECTED_PAGES}")

    return {
        "count": len(metadatas),
        "ids": [str(value) for value in stored.get("ids", [])],
        "page_ids": sorted(page_ids),
    }


def build_index(client=None) -> dict:
    """Rebuild the collection from disk. Deletes it again on any failure."""
    chunks, vectors = load_inputs()
    allowed_urls = allowlisted_urls()
    page_ids = {chunk["page_id"] for chunk in chunks}

    client = client or create_client()
    collection = reset_collection(client)

    collection.add(
        ids=[chunk["chunk_id"] for chunk in chunks],
        embeddings=[vector.tolist() for vector in vectors],
        documents=[chunk["text"] for chunk in chunks],
        metadatas=[metadata_for(chunk) for chunk in chunks],
    )

    try:
        summary = verify_collection(
            collection,
            allowed_urls=allowed_urls,
            allowed_page_ids=page_ids,
            expected_count=len(chunks),
        )
    except Exception:
        client.delete_collection(name=COLLECTION_NAME)
        raise

    return summary


# --------------------------------------------------------------------------- #
# Query retrieval (phase 6)
# --------------------------------------------------------------------------- #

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


def hits_from_query(result: dict) -> list[dict]:
    """Flatten a Chroma query result into hit records with similarity."""

    def first(key):
        value = result.get(key) or [[]]
        return value[0] or []

    hits = []
    for chunk_id, document, metadata, distance in zip(
        first("ids"),
        first("documents"),
        first("metadatas"),
        first("distances"),
        strict=False,
    ):
        metadata = metadata or {}
        hits.append(
            {
                "chunk_id": str(chunk_id),
                "page_id": metadata.get("page_id", ""),
                "title": metadata.get("title", ""),
                "url": metadata.get("url", ""),
                "factsheet_url": metadata.get("factsheet_url", ""),
                "section": metadata.get("section", ""),
                "fetched_at": metadata.get("fetched_at", ""),
                "text": document or "",
                # Chroma cosine distance: identical vectors sit at 0.
                "similarity": 1.0 - float(distance),
            }
        )
    return hits


def retrieve_query(question: str, client=None, top_k: int | None = None) -> list[dict]:
    """Return up to ``TOP_K`` chunks for *question*, best first.

    When the question names one scheme, that scheme's chunks come first (best
    similarity first); the remaining slots are filled from other pages. The
    caller decides whether the result is too weak to answer from.
    """
    from guardrails.intent import mentioned_scheme

    if not question or not question.strip():
        return []

    top_k = top_k or config.TOP_K
    preferred = mentioned_scheme(question)

    vector = embed.embed_texts([question])[0]
    client = client or create_client()
    try:
        collection = client.get_collection(COLLECTION_NAME)
    except Exception as exc:  # noqa: BLE001 - any failure means "not built yet"
        raise IndexBuildError("collection not found; run `python -m pipeline.retrieve`") from exc

    count = collection.count()
    if count == 0:
        return []

    # Ask for a wider pool so a scheme's chunk is found even when generic
    # same-wording chunks from other pages score higher.
    pool = min(max(top_k * 4, top_k), count)
    result = collection.query(
        query_embeddings=[vector.tolist()],
        n_results=pool,
        include=["documents", "metadatas", "distances"],
    )
    hits = hits_from_query(result)

    if preferred:
        hits.sort(key=lambda hit: (hit["page_id"] != preferred, -hit["similarity"]))
    else:
        hits.sort(key=lambda hit: -hit["similarity"])

    return hits[:top_k]


def is_weak(hits: list[dict], threshold: float | None = None) -> bool:
    """True when there is nothing to answer from, or the best hit is below the floor."""
    threshold = config.MIN_SIMILARITY if threshold is None else threshold
    return not hits or hits[0]["similarity"] < threshold


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #


def main() -> int:
    try:
        summary = build_index()
    except IndexBuildError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # noqa: BLE001 - surface a clean message, not a traceback
        print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    print(f"collection {COLLECTION_NAME}: {summary['count']} records")
    print(f"pages: {', '.join(summary['page_ids'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
