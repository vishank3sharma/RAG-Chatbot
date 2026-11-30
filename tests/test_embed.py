"""Unit tests for Phase 3 embedding (no model load, no network)."""

import json
import sys

import numpy as np
import pytest

from pipeline import embed


class StubModel:
    """Stand-in for SentenceTransformer; deterministic vectors."""

    encode_calls: list[list[str]] = []

    def __init__(self, dimension: int = embed.EMBEDDING_DIM):
        self.dimension = dimension

    def get_sentence_embedding_dimension(self) -> int:
        return self.dimension

    def encode(self, texts, convert_to_numpy=True, show_progress_bar=False):
        StubModel.encode_calls.append(list(texts))
        return np.arange(len(texts) * self.dimension, dtype=np.float64).reshape(
            len(texts), self.dimension
        )


@pytest.fixture(autouse=True)
def reset_model():
    embed._MODEL = None
    StubModel.encode_calls = []
    yield
    embed._MODEL = None


def _write_corpus(path, ids):
    path.write_text(
        json.dumps([{"id": pid, "title": pid, "url": f"https://groww.in/{pid}"} for pid in ids])
    )


def _chunk_line(page_id: str, index: int) -> str:
    return json.dumps(
        {
            "chunk_id": f"{page_id}:{index}",
            "page_id": page_id,
            "title": page_id,
            "url": f"https://groww.in/{page_id}",
            "factsheet_url": "",
            "section": "intro",
            "text": f"{page_id} text {index}",
            "fetched_at": "2026-11-30",
        }
    )


def test_embed_texts_returns_float32_matrix(monkeypatch):
    monkeypatch.setattr(embed, "_MODEL", StubModel())
    vectors = embed.embed_texts(["a", "b", "c"])

    assert vectors.shape == (3, embed.EMBEDDING_DIM)
    assert vectors.dtype == np.float32


def test_embed_texts_empty_returns_empty_matrix(monkeypatch):
    monkeypatch.setattr(embed, "_MODEL", StubModel())
    vectors = embed.embed_texts([])
    assert vectors.shape == (0, embed.EMBEDDING_DIM)


def test_embed_texts_rejects_wrong_dimension(monkeypatch):
    monkeypatch.setattr(embed, "_MODEL", StubModel(dimension=99))
    with pytest.raises(embed.EmbedError, match="unexpected embedding shape"):
        embed.embed_texts(["a"])


def test_embed_texts_is_deterministic(monkeypatch):
    monkeypatch.setattr(embed, "_MODEL", StubModel())
    first = embed.embed_texts(["same text"])
    second = embed.embed_texts(["same text"])
    assert np.allclose(first, second, atol=1e-5)


def test_read_chunks_requires_the_five_pages(tmp_path, monkeypatch):
    corpus = tmp_path / "corpus.json"
    ids = ["amc", "elss", "flexi-cap", "large-cap", "mid-cap"]
    _write_corpus(corpus, ids)
    monkeypatch.setattr(embed, "CORPUS_PATH", corpus)

    chunks = tmp_path / "chunks.jsonl"
    chunks.write_text("\n".join(_chunk_line(pid, 0) for pid in ids) + "\n")
    assert [c["page_id"] for c in embed.read_chunks(chunks)] == ids

    chunks.write_text("\n".join(_chunk_line(pid, 0) for pid in ids[:4]) + "\n")
    with pytest.raises(embed.EmbedError, match="do not match the allowlist"):
        embed.read_chunks(chunks)


def test_read_chunks_rejects_missing_file(tmp_path):
    with pytest.raises(embed.EmbedError, match="missing chunks file"):
        embed.read_chunks(tmp_path / "nope.jsonl")


def test_write_vectors_round_trip(tmp_path, monkeypatch):
    target = tmp_path / "vectors.npz"
    monkeypatch.setattr(embed, "EMBEDDINGS_PATH", target)

    ids = ["a:0", "a:1"]
    vectors = np.zeros((2, embed.EMBEDDING_DIM), dtype=np.float32)
    embed.write_vectors(ids, vectors)

    with np.load(target) as data:
        assert list(data["ids"]) == ids
        assert data["vectors"].shape == (2, embed.EMBEDDING_DIM)


def test_module_stays_off_chroma_groq_and_torch():
    from pathlib import Path

    source = Path(embed.__file__).read_text(encoding="utf-8").lower()
    assert "chromadb" not in source
    assert "groq" not in source
    # torch is imported only inside get_model(), never at module import time.
    assert "sentence_transformers" not in sys.modules
