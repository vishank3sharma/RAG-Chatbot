"""Unit tests for Phase 2 chunking (no network, no filesystem writes)."""

import json

import pytest

from pipeline import chunk


def _raw(text: str, page_id: str = "elss", title: str = "HDFC ELSS Test Fund") -> dict:
    return {
        "id": page_id,
        "title": title,
        "url": f"https://groww.in/mutual-funds/{page_id}",
        "fetched_at": "2026-11-30",
        "text": text,
        "factsheet_url": "",
    }


def test_match_fact_parses_label_and_value():
    assert chunk.match_fact("Expense ratio: 0.99%") == (
        "expense ratio",
        "Expense ratio",
        "0.99%",
    )
    assert chunk.match_fact("Minimum SIP: ₹500") == (
        "minimum sip",
        "Minimum SIP",
        "₹500",
    )


def test_match_fact_keeps_lines_own_wording():
    assert chunk.match_fact("Lock-in period: 3 years") == (
        "lock-in",
        "Lock-in period",
        "3 years",
    )


def test_match_fact_rejects_sentences_and_headings():
    assert chunk.match_fact("Exit load of 1% if redeemed within 1 year") is None
    assert chunk.match_fact("# Exit load") is None
    assert chunk.match_fact("HDFC Value Fund: Equity ... Exit load of 1%") is None


def test_fact_text_avoids_stuttering():
    assert (
        chunk.fact_text("T", "Exit load", "Exit load of 1% within 1 year")
        == "T\nExit load of 1% within 1 year"
    )
    assert chunk.fact_text("T", "Exit load", "Nil") == "T\nExit load: Nil"


def test_split_section_leaves_short_body_alone():
    assert chunk.split_section("short body") == ["short body"]
    assert chunk.split_section("   ") == []


def test_split_section_breaks_long_body_with_overlap():
    body = " ".join(f"word{i}" for i in range(300))
    pieces = chunk.split_section(body, limit=200, overlap=50)

    assert len(pieces) > 1
    assert all(len(piece) <= 200 for piece in pieces)
    # Each piece after the first repeats some text from the previous one.
    previous_tail = pieces[0][-50:]
    assert previous_tail[-20:] in pieces[1]


def test_build_page_chunks_emits_facts_and_sections():
    text = (
        "# Scheme facts\n"
        "Expense ratio: 1.18%\n"
        "Exit load: Nil\n"
        "Lock-in period: 3 years\n"
        "# About the scheme\n"
        "The scheme invests mainly in equity shares of Indian companies.\n"
        "tiny\n"
        "https://groww.in/only-a-link"
    )
    chunks = chunk.build_page_chunks(_raw(text))

    ids = [c["chunk_id"] for c in chunks]
    assert ids == [f"elss:{i}" for i in range(len(chunks))]
    assert all(c["text"].startswith("HDFC ELSS Test Fund\n") for c in chunks)
    assert {"expense ratio", "exit load", "lock-in"} <= {c["section"] for c in chunks}
    # A short fact survives the 40-char floor that section bodies must clear.
    assert any(c["section"] == "exit load" for c in chunks)
    # Junk bodies are dropped.
    bodies = [c["text"].split("\n", 1)[1] for c in chunks]
    assert "tiny" not in bodies
    assert "https://groww.in/only-a-link" not in bodies


def test_build_page_chunks_never_merges_headings():
    text = "# First\nAlpha content that is long enough to survive the floor.\n# Second\nBeta content that is long enough to survive the floor."
    chunks = chunk.build_page_chunks(_raw(text))
    assert [c["section"] for c in chunks] == ["First", "Second"]
    assert "Beta" not in chunks[0]["text"]


def test_build_page_chunks_respects_max_chars():
    body = " ".join(f"word{i}" for i in range(400))
    chunks = chunk.build_page_chunks(_raw(f"# Long section\n{body}"))

    assert len(chunks) > 1
    assert all(len(c["text"]) <= chunk.MAX_CHARS for c in chunks)
    assert all(c["text"].startswith("HDFC ELSS Test Fund\nLong section\n") for c in chunks)


def test_read_manifest_refuses_incomplete(tmp_path, monkeypatch):
    manifest = tmp_path / "manifest.json"
    monkeypatch.setattr(chunk, "MANIFEST_PATH", manifest)

    with pytest.raises(chunk.ChunkError, match="missing raw manifest"):
        chunk.read_manifest()

    manifest.write_text(json.dumps({"complete": False, "ids": []}))
    with pytest.raises(chunk.ChunkError, match="not complete"):
        chunk.read_manifest()

    manifest.write_text(json.dumps({"complete": True, "ids": ["a"]}))
    assert chunk.read_manifest()["complete"] is True
