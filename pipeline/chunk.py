"""Phase 2 — Chunking.

Turns the complete raw pages in ``store/raw/`` into two kinds of chunk:

* **fact chunks** — one per labelled fact line (``Expense ratio: 1.18%``),
  because these carry the scheme's actual values;
* **section chunks** — the remaining text split on ``# `` headings and packed
  to roughly 500 characters, for context.

Output: ``store/chunks/chunks.jsonl``, one JSON object per line.

Run with::

    python -m pipeline.chunk

The run is all-or-nothing: an incomplete raw manifest exits non-zero and the
existing ``chunks.jsonl`` is left untouched.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import config

CORPUS_PATH = config.ROOT / "store" / "corpus.json"
RAW_DIR = config.ROOT / "store" / "raw"
MANIFEST_PATH = RAW_DIR / "manifest.json"
CHUNKS_PATH = config.ROOT / "store" / "chunks" / "chunks.jsonl"

EXPECTED_PAGES = 5
MAX_CHARS = 500
OVERLAP = 80
MIN_BODY_CHARS = 40
MIN_PIECE_CHARS = 150

# Labels whose value is a scheme fact worth its own chunk. Longest first so
# "minimum sip" wins over "min sip" when both could match.
FACT_LABELS = (
    "expense ratio",
    "exit load",
    "minimum sip",
    "min. sip",
    "min sip",
    "lock-in",
    "lock in",
    "riskometer",
    "benchmark",
)

FACT_PATTERN = re.compile(
    r"^\s*#?\s*(?P<label>"
    + "|".join(re.escape(label) for label in sorted(FACT_LABELS, key=len, reverse=True))
    + r")(?=\s*:|\s|$)",
    re.IGNORECASE,
)

URL_ONLY = re.compile(r"^https?://\S+$")


class ChunkError(Exception):
    """The chunking run cannot proceed."""


# --------------------------------------------------------------------------- #
# Fact lines
# --------------------------------------------------------------------------- #


def match_fact(line: str) -> tuple[str, str, str] | None:
    """Return ``(section, label, value)`` when *line* is a labelled fact.

    A label must open the line: that keeps rows such as
    ``HDFC Value Fund: ... Exit load of 1% ...`` on the AMC overview page from
    being turned into facts that belong to no named scheme.

    ``section`` is the canonical label used for the chunk's section, ``label``
    is how the line itself words it (``Lock-in period``), so the chunk reads
    naturally.
    """
    match = FACT_PATTERN.match(line)
    if not match:
        return None

    canonical = " ".join(match.group("label").lower().split())
    head, separator, tail = line.partition(":")
    if not separator:
        # "Exit load of 1% if redeemed within 1 year" is a sentence, not a
        # labelled fact, even though it opens with a label.
        return None

    if head.strip().lower().startswith(canonical):
        label = head.strip()
        value = tail.strip()
    else:
        label = canonical
        value = line[match.end() :].lstrip().lstrip(":").strip()

    if not value:
        return None
    return canonical, label, value


def fact_text(title: str, label: str, value: str) -> str:
    body = value if value.lower().startswith(label.lower()) else f"{label}: {value}"
    return f"{title}\n{body}"


# --------------------------------------------------------------------------- #
# Sections
# --------------------------------------------------------------------------- #

PREAMBLE_SECTION = "intro"


def iter_sections(lines: list[str]):
    """Yield ``(heading, body_lines)`` split on ``# `` heading lines."""
    heading = PREAMBLE_SECTION
    buffer: list[str] = []
    for line in lines:
        if line.startswith("# "):
            if buffer:
                yield heading, buffer
            heading = line[2:].strip() or PREAMBLE_SECTION
            buffer = []
        else:
            buffer.append(line)
    if buffer:
        yield heading, buffer


def split_section(body: str, limit: int = MAX_CHARS, overlap: int = OVERLAP) -> list[str]:
    """Pack *body* into pieces of about *limit* chars with *overlap* carry-over.

    Break on a blank line first, then a line break, then a space, so a piece
    rarely ends mid-word.
    """
    body = body.strip()
    if not body:
        return []
    if len(body) <= limit:
        return [body]

    pieces: list[str] = []
    start = 0
    length = len(body)
    while start < length:
        end = min(start + limit, length)
        if end < length:
            for separator in ("\n\n", "\n", " "):
                cut = body.rfind(separator, start + 1, end)
                if cut > start:
                    end = cut
                    break
        piece = body[start:end].strip()
        if piece:
            pieces.append(piece)
        if end >= length:
            break
        resumed = max(end - overlap, start + 1)
        space = body.find(" ", resumed, end)
        start = space + 1 if space != -1 else resumed
    return pieces


def is_junk(body: str) -> bool:
    """True for bodies that add no factual value."""
    stripped = body.strip()
    return len(stripped) < MIN_BODY_CHARS or bool(URL_ONLY.match(stripped))


# --------------------------------------------------------------------------- #
# Per-page chunk building
# --------------------------------------------------------------------------- #


def build_page_chunks(raw: dict) -> list[dict]:
    """Return the chunk records for one raw page, in emit order."""
    title = raw["title"]
    chunks: list[dict] = []
    remaining: list[str] = []
    seen_facts: set[tuple[str, str]] = set()

    for line in raw["text"].splitlines():
        fact = match_fact(line)
        if fact is None:
            remaining.append(line)
            continue
        label, display, value = fact
        key = (label, value.lower())
        if key in seen_facts:
            continue
        seen_facts.add(key)
        chunks.append(
            make_chunk(
                raw=raw,
                section=label,
                text=fact_text(title, display, value),
            )
        )

    for heading, body_lines in iter_sections(remaining):
        body = "\n".join(body_lines).strip()
        if not body:
            continue
        prefix = title if heading == PREAMBLE_SECTION else f"{title}\n{heading}"
        # The title and heading are prepended to every piece, so they come out
        # of the character budget to keep whole chunks near MAX_CHARS.
        budget = max(MAX_CHARS - len(prefix) - 1, MIN_PIECE_CHARS)
        for piece in split_section(body, limit=budget):
            if is_junk(piece):
                continue
            chunks.append(make_chunk(raw=raw, section=heading, text=f"{prefix}\n{piece}"))

    for index, chunk in enumerate(chunks):
        chunk["chunk_id"] = f"{raw['id']}:{index}"

    return chunks


def make_chunk(raw: dict, section: str, text: str) -> dict:
    return {
        "chunk_id": "",
        "page_id": raw["id"],
        "title": raw["title"],
        "url": raw["url"],
        "factsheet_url": raw.get("factsheet_url", ""),
        "section": section,
        "text": text,
        "fetched_at": raw["fetched_at"],
    }


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #


def read_manifest() -> dict:
    if not MANIFEST_PATH.exists():
        raise ChunkError(f"missing raw manifest: {MANIFEST_PATH}")
    try:
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ChunkError(f"raw manifest is not valid JSON: {exc}") from exc
    if not isinstance(manifest, dict) or manifest.get("complete") is not True:
        raise ChunkError("raw manifest is not complete; run `python -m pipeline.load` first")
    return manifest


def read_raw_pages(ids: list[str]) -> list[dict]:
    pages = []
    for page_id in ids:
        path = RAW_DIR / f"{page_id}.json"
        if not path.exists():
            raise ChunkError(f"missing raw page: {path}")
        pages.append(json.loads(path.read_text(encoding="utf-8")))
    return pages


def write_chunks(chunks: list[dict]) -> Path:
    CHUNKS_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary = CHUNKS_PATH.with_suffix(CHUNKS_PATH.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for chunk in chunks:
            handle.write(json.dumps(chunk, ensure_ascii=False) + "\n")
    temporary.replace(CHUNKS_PATH)
    return CHUNKS_PATH


def load_corpus_ids() -> list[str]:
    if not CORPUS_PATH.exists():
        raise ChunkError(f"missing allowlist: {CORPUS_PATH}")
    records = json.loads(CORPUS_PATH.read_text(encoding="utf-8"))
    if not isinstance(records, list) or len(records) != EXPECTED_PAGES:
        raise ChunkError(f"allowlist must contain exactly {EXPECTED_PAGES} records")
    return [record["id"] for record in records]


def main() -> int:
    try:
        read_manifest()
        ids = load_corpus_ids()
        pages = read_raw_pages(ids)
    except ChunkError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    all_chunks: list[dict] = []
    for page in pages:
        page_chunks = build_page_chunks(page)
        if not page_chunks:
            print(f"error: no chunks produced for {page['id']}", file=sys.stderr)
            return 1
        all_chunks.extend(page_chunks)
        print(f"chunked {page['id']:<10} {len(page_chunks):>3} chunks")

    write_chunks(all_chunks)
    print(f"wrote {len(all_chunks)} chunks -> {CHUNKS_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
