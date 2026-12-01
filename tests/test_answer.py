"""Unit tests for Phase 7 generation (Groq mocked, no network)."""

import json

import httpx
import pytest

from generate import answer

ELSS_URL = "https://groww.in/mutual-funds/hdfc-elss-tax-saver-fund-direct-plan-growth"

HITS = [
    {
        "chunk_id": "elss:2",
        "page_id": "elss",
        "title": "HDFC ELSS Tax Saver Fund Direct Plan Growth",
        "url": ELSS_URL,
        "factsheet_url": "",
        "section": "lock-in",
        "fetched_at": "2026-11-30",
        "text": "HDFC ELSS Tax Saver Fund Direct Plan Growth\nLock-in period: 3 years",
        "similarity": 0.62,
    },
    {
        "chunk_id": "elss:1",
        "page_id": "elss",
        "title": "HDFC ELSS Tax Saver Fund Direct Plan Growth",
        "url": ELSS_URL,
        "factsheet_url": "",
        "section": "exit load",
        "fetched_at": "2026-11-30",
        "text": "HDFC ELSS Tax Saver Fund Direct Plan Growth\nExit load: Nil",
        "similarity": 0.55,
    },
]

REFS = {
    "elss": {
        "title": "HDFC ELSS Tax Saver Fund Direct Plan Growth",
        "url": ELSS_URL,
        "factsheet_url": "",
        "fetched_at": "2026-11-30",
    },
    "amc": {
        "title": "AMC overview — HDFC Mutual Fund",
        "url": "https://groww.in/mutual-funds/amc/hdfc-mutual-funds",
        "factsheet_url": "",
        "fetched_at": "2026-11-29",
    },
}


@pytest.fixture(autouse=True)
def stub_references(monkeypatch):
    monkeypatch.setattr(answer, "page_reference", lambda page_id: REFS[page_id])


def _draft(sentences: list[str], url: str = ELSS_URL) -> str:
    return " ".join(sentences) + f" [Source]({url})"


# --------------------------------------------------------------------------- #
# Sentence counting / draft validation
# --------------------------------------------------------------------------- #


def test_count_sentences_ignores_decimals():
    assert answer.count_sentences("The expense ratio is 0.99%.") == 1
    assert answer.count_sentences("First. Second.") == 2
    assert answer.count_sentences("") == 0


def test_validate_accepts_two_sentences_and_one_allowlisted_link():
    draft = _draft(["The lock-in is three years.", "It applies to every unit."])
    body, cited = answer.validate_draft(draft, HITS)
    assert body.startswith("The lock-in is three years.")
    assert cited["chunk_id"] == "elss:2"


def test_validate_strips_trailing_last_updated_line():
    draft = _draft(["The lock-in is three years."]) + "\nLast updated: 2026-11-30"
    validated = answer.validate_draft(draft, HITS)
    assert validated is not None
    assert "Last updated" not in validated[0]


def test_validate_rejects_four_sentences():
    draft = _draft(["One.", "Two.", "Three.", "Four."])
    assert answer.validate_draft(draft, HITS) is None


def test_validate_rejects_link_outside_the_hits():
    draft = _draft(["The lock-in is three years."], url="https://evil.example/x")
    assert answer.validate_draft(draft, HITS) is None


def test_validate_rejects_two_links_or_none():
    two = f"See [a]({ELSS_URL}) and [b]({ELSS_URL})."
    assert answer.validate_draft(two, HITS) is None
    assert answer.validate_draft("No link at all.", HITS) is None


# --------------------------------------------------------------------------- #
# Factual path
# --------------------------------------------------------------------------- #


def test_generate_factual_accepts_good_draft():
    draft = _draft(["The lock-in for this scheme is three years."])
    result = answer.generate_factual(
        "What is the ELSS lock-in?", HITS, completer=lambda q, h: draft
    )

    assert result["kind"] == "factual"
    assert result["citation"] == {"title": HITS[0]["title"], "url": ELSS_URL}
    assert result["last_updated"] == "2026-11-30"
    assert result["path"]["chunk_ids"] == ["elss:2", "elss:1"]
    assert result["path"]["cited_url"] == ELSS_URL
    assert result["path"]["pages_indexed"] == 5


def test_generate_factual_falls_back_on_bad_link():
    draft = _draft(["The lock-in is three years."], url="https://evil.example/x")
    result = answer.generate_factual("q", HITS, completer=lambda q, h: draft)

    assert result["kind"] == "fallback"
    assert result["answer"] == f"The source page for {HITS[0]['title']} is linked below."
    assert result["citation"]["url"] == HITS[0]["url"]
    assert result["last_updated"] == HITS[0]["fetched_at"]


def test_generate_factual_falls_back_on_four_sentences():
    draft = _draft(["One.", "Two.", "Three.", "Four."])
    assert answer.generate_factual("q", HITS, completer=lambda q, h: draft)["kind"] == "fallback"


def test_generate_factual_falls_back_when_groq_raises():
    def boom(question, hits):
        raise answer.GenerationError("timeout")

    assert answer.generate_factual("q", HITS, completer=boom)["kind"] == "fallback"


def test_fallback_does_not_retry():
    calls = []

    def boom(question, hits):
        calls.append(1)
        raise RuntimeError("down")

    answer.generate_factual("q", HITS, completer=boom)
    assert len(calls) == 1


# --------------------------------------------------------------------------- #
# Fixed replies never touch Groq
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("kind", ["pii", "advice"])
def test_fixed_replies_do_not_construct_a_client(kind, monkeypatch):
    def explode(*args, **kwargs):
        raise AssertionError("Groq must not be called")

    monkeypatch.setattr(answer, "groq_completion", explode)
    monkeypatch.setattr(httpx, "Client", explode)

    result = answer.fixed_reply(kind)
    assert result["kind"] == kind
    assert result["path"]["chunk_ids"] == []


def test_advice_reply_links_the_educational_page():
    result = answer.fixed_reply("advice")
    assert result["citation"]["url"] == answer.ADVICE_CITATION["url"]
    assert result["citation"]["title"] == "Mutual funds on Groww"


def test_pii_reply_has_no_citation():
    assert answer.fixed_reply("pii")["citation"] is None


def test_performance_reply_uses_the_named_scheme():
    result = answer.fixed_reply("performance", question="What is the 1-year return of HDFC ELSS?")
    assert result["kind"] == "performance"
    assert result["citation"]["url"] == ELSS_URL
    assert result["last_updated"] == "2026-11-30"


def test_performance_reply_falls_back_to_top_chunk_scheme():
    result = answer.fixed_reply("performance", question="What was the return?", hits=HITS)
    assert result["citation"]["url"] == ELSS_URL


def test_not_found_cites_the_amc_page():
    result = answer.fixed_reply("not_found")
    assert result["answer"] == answer.NOT_FOUND_REPLY
    assert result["citation"]["url"] == REFS["amc"]["url"]
    assert result["last_updated"] == REFS["amc"]["fetched_at"]


# --------------------------------------------------------------------------- #
# Groq call
# --------------------------------------------------------------------------- #


def test_groq_completion_reads_key_at_call_time_and_sends_contract(monkeypatch):
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["auth"] = request.headers.get("authorization")
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"choices": [{"message": {"content": "draft"}}]})

    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.setenv("GROQ_BASE_URL", "http://127.0.0.1:9/v1")

    text = answer.groq_completion(
        "What is the lock-in?", HITS, transport=httpx.MockTransport(handler)
    )

    assert text == "draft"
    assert seen["url"] == "http://127.0.0.1:9/v1/chat/completions"
    assert seen["auth"] == "Bearer test-key"
    assert seen["body"]["temperature"] == 0.1
    assert seen["body"]["max_tokens"] == 256
    prompt = seen["body"]["messages"][1]["content"]
    assert "What is the lock-in?" in prompt
    assert "url: " + ELSS_URL in prompt
    assert "chunk_id" not in prompt.split("CONTEXT:")[0]  # question block stays clean


def test_groq_completion_without_key_raises(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(answer.GenerationError, match="GROQ_API_KEY"):
        answer.groq_completion("q", HITS)


def test_build_prompt_labels_every_chunk():
    prompt = answer.build_prompt("q", HITS)
    for hit in HITS:
        assert hit["chunk_id"] in prompt
        assert hit["url"] in prompt
        assert hit["fetched_at"] in prompt


def test_generate_factual_without_hits_is_not_found():
    result = answer.generate_factual("q", [], completer=lambda q, h: pytest.fail("no call"))
    assert result["kind"] == "not_found"


def test_generate_factual_returns_prose_without_the_markdown_link():
    draft = _draft(["The lock-in for this scheme is three years."])
    result = answer.generate_factual("q", HITS, completer=lambda q, h: draft)
    assert result["answer"] == "The lock-in for this scheme is three years."
    assert "http" not in result["answer"]
    assert "](" not in result["answer"]
    assert result["citation"]["url"] == ELSS_URL


def test_prose_from_body_tidies_punctuation_around_the_removed_link():
    assert (
        answer.prose_from_body(f"It is three years [Source]({ELSS_URL}) .") == "It is three years."
    )
    assert answer.prose_from_body(f"[x]({ELSS_URL})") == ""


def test_prose_from_body_drops_a_boilerplate_tail_after_the_link():
    draft = f"The expense ratio is 0.99%. You can find more details on the [page]({ELSS_URL})."
    assert answer.prose_from_body(draft) == "The expense ratio is 0.99%."


def test_prose_from_body_trims_a_dangling_connector_from_the_only_sentence():
    draft = f"The expense ratio is 0.99% on the [page]({ELSS_URL})."
    assert answer.prose_from_body(draft) == "The expense ratio is 0.99%."


def test_generate_factual_falls_back_when_draft_is_only_a_link():
    result = answer.generate_factual("q", HITS, completer=lambda q, h: f"[Source]({ELSS_URL})")
    assert result["kind"] == "fallback"
