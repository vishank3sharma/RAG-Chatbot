"""Tests for the read-only serverless retrieval backend."""

import numpy as np

from pipeline import serve


def test_artifacts_cover_the_five_pages():
    chunks = serve.load_chunks()
    vectors = serve.load_vectors()

    assert len(chunks) == len(vectors) > 0
    assert len({chunk["page_id"] for chunk in chunks}) == serve.EXPECTED_PAGES
    assert vectors.shape == (len(chunks), serve.EMBEDDING_DIM)
    assert serve.pages_indexed() == serve.EXPECTED_PAGES


def test_vectors_are_unit_length():
    norms = np.linalg.norm(serve.load_vectors(), axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)


def test_retrieve_query_finds_the_scheme_page():
    hits = serve.retrieve_query(
        "What is the expense ratio of HDFC Large Cap Fund Direct Growth?", top_k=4
    )
    assert hits[0]["page_id"] == "large-cap"
    assert hits[0]["chunk_id"] == "large-cap:0"
    assert set(hits[0]) == set(serve.HIT_FIELDS)
    assert hits[0]["url"].startswith("https://groww.in/")


def test_retrieve_query_is_empty_for_blank_question():
    assert serve.retrieve_query("   ") == []


def test_is_weak_matches_the_shared_threshold():
    assert serve.is_weak([]) is True
    assert serve.is_weak([{"similarity": 0.34}]) is True
    assert serve.is_weak([{"similarity": 0.35}]) is False
    assert serve.is_weak([{"similarity": 0.01}], threshold=0.0) is False
