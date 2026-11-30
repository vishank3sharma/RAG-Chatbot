"""Unit tests for Phase 8 chat API (retrieval and Groq stubbed)."""

import logging

import pytest
from fastapi.testclient import TestClient

from api import chat as api
from generate import answer as answers

HITS = [
    {
        "chunk_id": "elss:0",
        "page_id": "elss",
        "title": "HDFC ELSS Tax Saver Fund Direct Plan Growth",
        "url": "https://groww.in/mutual-funds/hdfc-elss-tax-saver-fund-direct-plan-growth",
        "factsheet_url": "",
        "section": "expense ratio",
        "fetched_at": "2026-11-30",
        "text": "HDFC ELSS Tax Saver Fund Direct Plan Growth\nExpense ratio: 1.18%",
        "similarity": 0.91,
    }
]

client = TestClient(api.app)


@pytest.fixture(autouse=True)
def stub_index(monkeypatch):
    monkeypatch.setattr(api, "pages_indexed", lambda: 5)
    yield


def post(message: str):
    return client.post("/api/chat", json={"message": message})


# --------------------------------------------------------------------------- #
# Health and validation
# --------------------------------------------------------------------------- #


def test_health_reports_pages_indexed(monkeypatch):
    monkeypatch.setattr(api, "pages_indexed", lambda: 5)
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json() == {"pages_indexed": 5}


def test_empty_message_is_400():
    assert post("").status_code == 400
    assert post("   ").status_code == 400


# --------------------------------------------------------------------------- #
# Branches that never reach retrieval or Groq
# --------------------------------------------------------------------------- #


def test_pii_is_refused_and_not_logged(caplog):
    def explode(*args, **kwargs):
        raise AssertionError("retrieval must not run for PII")

    caplog.set_level(logging.DEBUG)
    response = post("My PAN is ABCDE1234F")

    assert response.json()["kind"] == "pii"
    assert response.json()["citation"] is None
    assert "ABCDE1234F" not in caplog.text


def test_advice_never_retrieves_or_calls_groq(monkeypatch):
    monkeypatch.setenv("GROQ_BASE_URL", "http://127.0.0.1:9/never")
    monkeypatch.setattr(
        api.retrieve, "retrieve_query", lambda *a, **k: pytest.fail("retrieval must not run")
    )
    monkeypatch.setattr(
        answers, "groq_completion", lambda *a, **k: pytest.fail("Groq must not be called")
    )

    body = post("Should I sell my HDFC ELSS units?").json()

    assert body["kind"] == "advice"
    assert body["citation"]["url"] == answers.ADVICE_CITATION["url"]
    assert body["path"]["chunk_ids"] == []


# --------------------------------------------------------------------------- #
# Retrieval branches
# --------------------------------------------------------------------------- #


def test_performance_uses_retrieval_without_generation(monkeypatch):
    monkeypatch.setattr(api.retrieve, "retrieve_query", lambda q: list(HITS))
    monkeypatch.setattr(
        answers, "groq_completion", lambda *a, **k: pytest.fail("Groq must not be called")
    )
    monkeypatch.setattr(
        answers,
        "page_reference",
        lambda page_id: {
            "title": "HDFC ELSS Tax Saver Fund Direct Plan Growth",
            "url": HITS[0]["url"],
            "factsheet_url": "",
            "fetched_at": "2026-11-30",
        },
    )

    body = post("What is the 1-year return of HDFC ELSS?").json()

    assert body["kind"] == "performance"
    assert "%" not in body["answer"]
    assert body["citation"]["url"] == HITS[0]["url"]


def test_weak_retrieval_returns_not_found(monkeypatch):
    weak = [{**HITS[0], "similarity": 0.10}]
    monkeypatch.setattr(api.retrieve, "retrieve_query", lambda q: weak)
    monkeypatch.setattr(
        answers,
        "page_reference",
        lambda page_id: {
            "title": "AMC",
            "url": "u",
            "factsheet_url": "",
            "fetched_at": "2026-11-29",
        },
    )
    monkeypatch.setattr(
        answers, "groq_completion", lambda *a, **k: pytest.fail("Groq must not be called")
    )

    assert post("What is the weather in Delhi?").json()["kind"] == "not_found"


def test_strong_factual_answer_passes_generation_result(monkeypatch):
    monkeypatch.setattr(api.retrieve, "retrieve_query", lambda q: list(HITS))
    sentinel = {
        "kind": "factual",
        "answer": "The expense ratio is 1.18%.",
        "citation": {"title": HITS[0]["title"], "url": HITS[0]["url"]},
        "last_updated": "2026-11-30",
        "path": {"pages_indexed": 5, "chunk_ids": ["elss:0"], "cited_url": HITS[0]["url"]},
    }
    monkeypatch.setattr(answers, "generate_factual", lambda *a, **k: sentinel)

    body = post("What is the expense ratio of HDFC ELSS?").json()

    assert body == sentinel
    assert body["citation"]["url"].startswith("https://groww.in/")
    assert body["last_updated"] == "2026-11-30"


def test_response_shape_matches_the_contract(monkeypatch):
    monkeypatch.setattr(api.retrieve, "retrieve_query", lambda q: list(HITS))
    monkeypatch.setattr(
        answers,
        "generate_factual",
        lambda q, hits, pages_indexed=5: answers.response(
            "factual", "A.", {"title": "t", "url": "u"}, "2026-11-30", ["elss:0"], "u", 5
        ),
    )

    body = post("expense ratio?").json()
    assert set(body) == {"kind", "answer", "citation", "last_updated", "path"}
    assert set(body["path"]) == {"pages_indexed", "chunk_ids", "cited_url"}
