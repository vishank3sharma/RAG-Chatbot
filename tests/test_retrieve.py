"""Unit tests for Phase 4 index building (stub client, no Chroma server)."""

import json

import numpy as np
import pytest

from pipeline import embed, retrieve


def _chunk(page_id: str, index: int = 0) -> dict:
    return {
        "chunk_id": f"{page_id}:{index}",
        "page_id": page_id,
        "title": f"{page_id} title",
        "url": f"https://groww.in/mutual-funds/{page_id}",
        "factsheet_url": "",
        "section": "intro",
        "text": f"{page_id} text",
        "fetched_at": "2026-11-30",
    }


PAGE_IDS = ["amc", "elss", "flexi-cap", "large-cap", "mid-cap"]


class StubCollection:
    def __init__(self, override: list[dict] | None = None):
        self.added: dict = {}
        self.override = override

    def add(self, ids, embeddings, documents, metadatas):
        self.added = {
            "ids": list(ids),
            "embeddings": list(embeddings),
            "documents": list(documents),
            "metadatas": list(metadatas),
        }

    def get(self, include=None):
        return {
            "ids": self.added.get("ids", []),
            "metadatas": self.override if self.override is not None else self.added["metadatas"],
        }


class StubClient:
    def __init__(self, collection: StubCollection):
        self.collection = collection
        self.deleted: list[str] = []
        self.created: tuple[str, dict] | None = None

    def delete_collection(self, name):
        self.deleted.append(name)

    def create_collection(self, name, metadata):
        self.created = (name, metadata)
        return self.collection


def _patch_inputs(monkeypatch, chunks):
    vectors = np.zeros((len(chunks), embed.EMBEDDING_DIM), dtype=np.float32)
    monkeypatch.setattr(retrieve, "load_inputs", lambda *a, **k: (chunks, vectors))
    monkeypatch.setattr(retrieve, "allowlisted_urls", lambda *a, **k: {c["url"] for c in chunks})


def test_metadata_for_uses_empty_strings_not_null():
    metadata = retrieve.metadata_for({**_chunk("elss"), "factsheet_url": None})
    assert metadata["factsheet_url"] == ""
    assert set(metadata) == set(retrieve.METADATA_FIELDS)
    assert all(isinstance(value, str) for value in metadata.values())


def test_verify_collection_rejects_wrong_count():
    collection = StubCollection(override=[retrieve.metadata_for(_chunk("elss"))])
    with pytest.raises(retrieve.IndexBuildError, match="holds 1 records"):
        retrieve.verify_collection(
            collection,
            allowed_urls={"https://groww.in/mutual-funds/elss"},
            allowed_page_ids={"elss"},
            expected_count=2,
        )


def test_verify_collection_rejects_unknown_url_and_page():
    bad_url = {**retrieve.metadata_for(_chunk("elss")), "url": "https://evil.example/x"}
    bad_page = {**retrieve.metadata_for(_chunk("elss")), "page_id": "unknown"}
    allowed_urls = {f"https://groww.in/mutual-funds/{pid}" for pid in PAGE_IDS}
    allowed_pages = set(PAGE_IDS)

    with pytest.raises(retrieve.IndexBuildError, match="non-allowlisted urls"):
        retrieve.verify_collection(
            StubCollection(override=[bad_url]),
            allowed_urls=allowed_urls,
            allowed_page_ids=allowed_pages,
            expected_count=1,
        )

    with pytest.raises(retrieve.IndexBuildError, match="unknown page ids"):
        retrieve.verify_collection(
            StubCollection(override=[bad_page]),
            allowed_urls=allowed_urls,
            allowed_page_ids=allowed_pages,
            expected_count=1,
        )


def test_verify_collection_rejects_fewer_than_five_pages():
    metas = [retrieve.metadata_for(_chunk(pid)) for pid in PAGE_IDS[:4]]
    with pytest.raises(retrieve.IndexBuildError, match="spans 4 pages"):
        retrieve.verify_collection(
            StubCollection(override=metas),
            allowed_urls={m["url"] for m in metas},
            allowed_page_ids=set(PAGE_IDS[:4]),
            expected_count=4,
        )


def test_build_index_rebuilds_and_returns_summary(monkeypatch):
    chunks = [_chunk(pid) for pid in PAGE_IDS]
    _patch_inputs(monkeypatch, chunks)

    collection = StubCollection()
    client = StubClient(collection)
    summary = retrieve.build_index(client)

    assert summary["count"] == 5
    assert summary["page_ids"] == sorted(PAGE_IDS)
    assert collection.added["ids"] == [c["chunk_id"] for c in chunks]
    assert collection.added["documents"] == [c["text"] for c in chunks]
    assert len(collection.added["embeddings"]) == 5
    # Full rebuild: delete first (suppressed if missing), then create cosine.
    assert retrieve.COLLECTION_NAME in client.deleted
    assert client.created == (retrieve.COLLECTION_NAME, {"hnsw:space": "cosine"})


def test_build_index_deletes_collection_when_read_back_fails(monkeypatch):
    chunks = [_chunk(pid) for pid in PAGE_IDS]
    _patch_inputs(monkeypatch, chunks)

    poisoned = [
        {**retrieve.metadata_for(chunk), "url": "https://evil.example/x"} for chunk in chunks
    ]
    client = StubClient(StubCollection(override=poisoned))

    with pytest.raises(retrieve.IndexBuildError, match="non-allowlisted urls"):
        retrieve.build_index(client)
    assert retrieve.COLLECTION_NAME in client.deleted


def test_load_inputs_rejects_vector_order_mismatch(tmp_path, monkeypatch):
    chunks = [_chunk(pid) for pid in PAGE_IDS]
    chunks_path = tmp_path / "chunks.jsonl"
    chunks_path.write_text("\n".join(json.dumps(c) for c in chunks))

    monkeypatch.setattr(embed, "CORPUS_PATH", tmp_path / "corpus.json")
    (tmp_path / "corpus.json").write_text(
        json.dumps(
            [{"id": pid, "title": pid, "url": f"https://groww.in/{pid}"} for pid in PAGE_IDS]
        )
    )

    vectors_path = tmp_path / "vectors.npz"
    reversed_ids = [c["chunk_id"] for c in reversed(chunks)]
    np.savez(
        vectors_path,
        ids=np.array(reversed_ids),
        vectors=np.zeros((5, embed.EMBEDDING_DIM), dtype=np.float32),
    )

    with pytest.raises(retrieve.IndexBuildError, match="vector ids do not match"):
        retrieve.load_inputs(chunks_path, vectors_path)


def test_load_inputs_rejects_four_pages(tmp_path, monkeypatch):
    chunks = [_chunk(pid) for pid in PAGE_IDS[:4]]
    chunks_path = tmp_path / "chunks.jsonl"
    chunks_path.write_text("\n".join(json.dumps(c) for c in chunks))
    (tmp_path / "corpus.json").write_text(
        json.dumps(
            [{"id": pid, "title": pid, "url": f"https://groww.in/{pid}"} for pid in PAGE_IDS]
        )
    )
    monkeypatch.setattr(embed, "CORPUS_PATH", tmp_path / "corpus.json")

    with pytest.raises(retrieve.IndexBuildError, match="do not match the allowlist"):
        retrieve.load_inputs(chunks_path, tmp_path / "missing.npz")


# --------------------------------------------------------------------------- #
# Phase 6 — query retrieval
# --------------------------------------------------------------------------- #


class StubQueryCollection:
    def __init__(self, hits: list[dict], count: int | None = None):
        self.hits = hits
        self.count_ = len(hits) if count is None else count
        self.requested: int | None = None

    def count(self):
        return self.count_

    def query(self, query_embeddings, n_results, include):
        self.requested = n_results
        chosen = self.hits[:n_results]
        return {
            "ids": [[h["chunk_id"] for h in chosen]],
            "documents": [[h["text"] for h in chosen]],
            "metadatas": [
                [
                    {
                        "page_id": h["page_id"],
                        "title": h["title"],
                        "url": h["url"],
                        "factsheet_url": h.get("factsheet_url", ""),
                        "section": h["section"],
                        "fetched_at": h["fetched_at"],
                    }
                    for h in chosen
                ]
            ],
            "distances": [[1.0 - h["similarity"] for h in chosen]],
        }


class StubQueryClient:
    def __init__(self, collection=None, error: Exception | None = None):
        self.collection = collection
        self.error = error

    def get_collection(self, name):
        if self.error:
            raise self.error
        return self.collection


def _hit(page_id: str, index: int, similarity: float) -> dict:
    return {
        "chunk_id": f"{page_id}:{index}",
        "page_id": page_id,
        "title": f"{page_id} title",
        "url": f"https://groww.in/mutual-funds/{page_id}",
        "factsheet_url": "",
        "section": "expense ratio",
        "text": f"{page_id} text {index}",
        "fetched_at": "2026-11-30",
        "similarity": similarity,
    }


@pytest.fixture(autouse=True)
def fake_embeddings(monkeypatch):
    monkeypatch.setattr(
        embed, "embed_texts", lambda texts: np.zeros((len(texts), embed.EMBEDDING_DIM), np.float32)
    )


def test_hits_from_query_computes_similarity_and_fields():
    hits = retrieve.hits_from_query(StubQueryCollection([_hit("elss", 0, 0.9)]).query([], 1, None))
    assert set(hits[0]) == set(retrieve.HIT_FIELDS)
    assert abs(hits[0]["similarity"] - 0.9) < 1e-9
    assert hits[0]["url"] == "https://groww.in/mutual-funds/elss"


def test_retrieve_query_returns_at_most_top_k_by_similarity():
    collection = StubQueryCollection(
        [
            _hit("amc", 0, 0.71),
            _hit("elss", 0, 0.69),
            _hit("flexi-cap", 0, 0.68),
            _hit("large-cap", 0, 0.67),
            _hit("mid-cap", 0, 0.55),
        ]
    )
    hits = retrieve.retrieve_query(
        "What is the expense ratio?", client=StubQueryClient(collection), top_k=3
    )
    assert [h["chunk_id"] for h in hits] == ["amc:0", "elss:0", "flexi-cap:0"]


def test_retrieve_query_prefers_mentioned_scheme():
    collection = StubQueryCollection(
        [
            _hit("amc", 0, 0.90),
            _hit("elss", 0, 0.89),
            _hit("mid-cap", 0, 0.80),
            _hit("mid-cap", 1, 0.50),
            _hit("flexi-cap", 0, 0.40),
        ]
    )
    hits = retrieve.retrieve_query(
        "What is the exit load of HDFC Mid Cap Fund?", client=StubQueryClient(collection), top_k=2
    )
    assert [h["chunk_id"] for h in hits] == ["mid-cap:0", "mid-cap:1"]


def test_retrieve_query_pools_more_than_top_k():
    collection = StubQueryCollection([_hit("elss", i, 0.9 - i / 100) for i in range(20)])
    retrieve.retrieve_query("What is ELSS?", client=StubQueryClient(collection), top_k=4)
    assert collection.requested >= 4
    assert collection.requested <= 20


def test_retrieve_query_empty_question():
    assert retrieve.retrieve_query("   ", client=StubQueryClient()) == []


def test_retrieve_query_requires_an_index():
    client = StubQueryClient(error=RuntimeError("no collection"))
    with pytest.raises(retrieve.IndexBuildError, match="collection not found"):
        retrieve.retrieve_query("What is the exit load of ELSS?", client=client)


def test_is_weak_uses_best_similarity_and_threshold():
    assert retrieve.is_weak([]) is True
    assert retrieve.is_weak([_hit("elss", 0, 0.34)]) is True
    assert retrieve.is_weak([_hit("elss", 0, 0.35)]) is False
    assert retrieve.is_weak([_hit("elss", 0, 0.10)], threshold=0.05) is False
