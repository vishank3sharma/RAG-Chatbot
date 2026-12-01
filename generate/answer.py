"""Phase 7 — Generation.

Turns retrieved chunks into a factual answer, or returns one of the fixed
replies (PII, advice, performance, not found). The Groq call is the only place
in the project that reads ``GROQ_API_KEY`` or touches the network.

A draft is accepted only if it is 1-3 sentences, contains exactly one markdown
link, and that link is one of the retrieved URLs. Anything else — including a
Groq error or timeout — becomes the ``fallback`` reply. There is no retry with
a looser prompt.
"""

from __future__ import annotations

import json
import os
import re
from functools import lru_cache

import httpx

import config
from guardrails.intent import mentioned_scheme

RAW_DIR = config.ROOT / "store" / "raw"
CORPUS_PATH = config.ROOT / "store" / "corpus.json"
DEPLOY_PAGES_PATH = config.ROOT / "deploy" / "pages.json"

AMC_PAGE_ID = "amc"
DEFAULT_GROQ_BASE = "https://api.groq.com/openai/v1"
GROQ_TIMEOUT_SECONDS = 30.0

PII_REPLY = (
    "This assistant cannot take personal data such as PAN, Aadhaar, account numbers, "
    "OTPs, email addresses, or phone numbers. Ask a factual question about these HDFC schemes."
)
ADVICE_REPLY = (
    "This assistant shares published facts only. It does not say whether to buy, sell, "
    "or how to build a portfolio."
)
PERFORMANCE_REPLY = (
    "This assistant does not calculate or compare returns. "
    "The official document for this scheme is linked below."
)
NOT_FOUND_REPLY = "The approved pages do not state that."
FALLBACK_TEMPLATE = "The source page for {title} is linked below."

ADVICE_CITATION = {"title": "Mutual funds on Groww", "url": config.EDUCATIONAL_LINK}

LINK_RE = re.compile(r"\[(?P<label>[^\]]+)\]\((?P<url>https?://[^)\s]+)\)")
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")

SYSTEM_INSTRUCTIONS = (
    "You answer questions about HDFC Mutual Fund schemes using only the CONTEXT below. "
    "Rules: use only facts stated in CONTEXT; write at most three sentences; "
    "include exactly one markdown link, whose target must be one of the context URLs; "
    "never calculate or compare returns; never say whether to buy or sell. "
    "If CONTEXT does not state the answer, say so plainly and link the closest context page."
)


class GenerationError(Exception):
    """The draft could not be produced."""


# --------------------------------------------------------------------------- #
# Page metadata
# --------------------------------------------------------------------------- #


@lru_cache(maxsize=8)
def page_reference(page_id: str) -> dict:
    """Title, url, factsheet url, and fetch date for an allowlist page."""
    raw_path = RAW_DIR / f"{page_id}.json"
    if raw_path.exists():
        try:
            data = json.loads(raw_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            data = {}
        if data:
            return {
                "title": data.get("title", ""),
                "url": data.get("url", ""),
                "factsheet_url": data.get("factsheet_url", ""),
                "fetched_at": data.get("fetched_at", ""),
            }

    # Serverless deploys have no ``store/raw``; ``deploy/pages.json`` carries
    # the same title/url/fetched_at metadata so the date line still renders.
    if DEPLOY_PAGES_PATH.exists():
        try:
            pages = json.loads(DEPLOY_PAGES_PATH.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            pages = []
        for record in pages:
            if record.get("id") == page_id:
                return {
                    "title": record.get("title", ""),
                    "url": record.get("url", ""),
                    "factsheet_url": record.get("factsheet_url", ""),
                    "fetched_at": record.get("fetched_at", ""),
                }

    if CORPUS_PATH.exists():
        for record in json.loads(CORPUS_PATH.read_text(encoding="utf-8")):
            if record.get("id") == page_id:
                return {
                    "title": record.get("title", ""),
                    "url": record.get("url", ""),
                    "factsheet_url": "",
                    "fetched_at": "",
                }
    return {"title": "", "url": "", "factsheet_url": "", "fetched_at": ""}


# --------------------------------------------------------------------------- #
# Draft validation
# --------------------------------------------------------------------------- #


def count_sentences(text: str) -> int:
    """Count sentences without splitting decimals such as ``0.99%``."""
    stripped = text.strip()
    if not stripped:
        return 0
    parts = [part for part in SENTENCE_SPLIT_RE.split(stripped) if re.search(r"\w", part)]
    return len(parts)


def strip_trailing_last_updated(draft: str) -> str:
    """Drop the model's own trailing ``Last updated`` line, if it added one."""
    lines = draft.strip().splitlines()
    while lines and not lines[-1].strip():
        lines.pop()
    if lines and lines[-1].strip().lower().startswith("last updated"):
        lines.pop()
    return "\n".join(lines).strip()


def validate_draft(draft: str, hits: list[dict]) -> tuple[str, dict] | None:
    """Return ``(body, cited_hit)`` when the draft is acceptable, else ``None``."""
    body = strip_trailing_last_updated(draft or "")
    if not body:
        return None

    links = list(LINK_RE.finditer(body))
    if len(links) != 1:
        return None

    sentences = count_sentences(body)
    if not 1 <= sentences <= 3:
        return None

    cited_url = links[0].group("url")
    cited = next((hit for hit in hits if hit.get("url") == cited_url), None)
    if cited is None:
        return None

    return body, cited


# --------------------------------------------------------------------------- #
# Groq
# --------------------------------------------------------------------------- #


def build_prompt(question: str, hits: list[dict]) -> str:
    blocks = []
    for hit in hits:
        blocks.append(
            f"[{hit['chunk_id']}]\n"
            f"title: {hit['title']}\n"
            f"url: {hit['url']}\n"
            f"fetched_at: {hit['fetched_at']}\n"
            f"text: {hit['text']}"
        )
    context = "\n\n".join(blocks)
    return f"QUESTION:\n{question}\n\nCONTEXT:\n{context}"


def groq_completion(question: str, hits: list[dict], transport=None) -> str:
    """Call Groq chat completions once and return the draft text."""
    api_key = os.getenv("GROQ_API_KEY", "")
    if not api_key:
        raise GenerationError("GROQ_API_KEY is not set")

    base_url = os.getenv("GROQ_BASE_URL", DEFAULT_GROQ_BASE).rstrip("/")
    payload = {
        "model": config.GROQ_MODEL,
        "temperature": 0.1,
        "max_tokens": 256,
        "messages": [
            {"role": "system", "content": SYSTEM_INSTRUCTIONS},
            {"role": "user", "content": build_prompt(question, hits)},
        ],
    }

    with httpx.Client(timeout=GROQ_TIMEOUT_SECONDS, transport=transport) as client:
        response = client.post(
            f"{base_url}/chat/completions",
            headers={"Authorization": f"Bearer {api_key}"},
            json=payload,
        )
        response.raise_for_status()
        data = response.json()

    try:
        return data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise GenerationError("unexpected Groq response shape") from exc


# --------------------------------------------------------------------------- #
# Responses
# --------------------------------------------------------------------------- #


def response(
    kind: str,
    answer: str,
    citation: dict | None,
    last_updated: str,
    chunk_ids: list[str] | None = None,
    cited_url: str = "",
    pages_indexed: int = 5,
) -> dict:
    return {
        "kind": kind,
        "answer": answer,
        "citation": citation,
        "last_updated": last_updated,
        "path": {
            "pages_indexed": pages_indexed,
            "chunk_ids": chunk_ids or [],
            "cited_url": cited_url,
        },
    }


DANGLING_WORDS = {
    "a",
    "an",
    "and",
    "at",
    "by",
    "details",
    "for",
    "from",
    "here",
    "in",
    "more",
    "of",
    "on",
    "or",
    "read",
    "see",
    "source",
    "sources",
    "the",
    "to",
    "via",
    "with",
}


def ends_dangling(sentence: str) -> bool:
    """True when removing a link left the sentence on a connector word."""
    words = re.findall(r"[A-Za-z']+", sentence.rstrip(".!?").lower())
    return not words or words[-1] in DANGLING_WORDS


def drop_dangling_tail(text: str) -> str:
    """Remove text left unfinished by deleting the inline citation link.

    A draft like "The ratio is 0.99%. More details on the [page](url)." becomes
    "The ratio is 0.99%. More details on the." once the link is removed, so the
    unfinished sentence is dropped. If the only sentence is affected, the
    trailing connector is trimmed instead so the fact survives. The validated
    citation is still returned separately.
    """
    parts = [part.strip() for part in SENTENCE_SPLIT_RE.split(text) if part.strip()]
    if not parts or not ends_dangling(parts[-1]):
        return " ".join(parts).strip()

    if len(parts) > 1:
        return " ".join(parts[:-1]).strip()

    sentence = parts[0].rstrip(".!?").rstrip()
    cut = max(sentence.rfind(","), sentence.rfind(";"))
    if cut > 0:
        sentence = sentence[:cut].rstrip()
    else:
        words = sentence.split()
        while words and re.sub(r"[^A-Za-z']", "", words[-1]).lower() in DANGLING_WORDS:
            words.pop()
        sentence = " ".join(words).rstrip(" ,;:-")
    return f"{sentence}." if sentence else ""


def prose_from_body(body: str) -> str:
    """Remove the one citation link; the API returns it as ``citation`` instead.

    The model is required to include exactly one markdown link so the draft can
    be checked. The UI draws that link from ``citation``, so leaving the raw
    markdown in ``answer`` would show it twice (or as literal ``[Source](...)``).
    """
    text = LINK_RE.sub("", body)
    text = re.sub(r"\s+([.,!?;:])", r"\1", text)
    text = re.sub(r"\s{2,}", " ", text)
    return drop_dangling_tail(text)


def generate_factual(
    question: str,
    hits: list[dict],
    completer=None,
    pages_indexed: int = 5,
) -> dict:
    """Return a ``factual`` answer, or the ``fallback`` reply."""
    chunk_ids = [hit["chunk_id"] for hit in hits]
    if not hits:
        return fixed_reply("not_found", pages_indexed=pages_indexed)

    completer = completer or groq_completion

    try:
        draft = completer(question, hits)
        validated = validate_draft(draft, hits)
    except Exception:  # noqa: BLE001 - any generation failure degrades to fallback
        validated = None

    if validated is not None:
        body = prose_from_body(validated[0])
        cited = validated[1]
        if body:
            return response(
                kind="factual",
                answer=body,
                citation={"title": cited["title"], "url": cited["url"]},
                last_updated=cited["fetched_at"],
                chunk_ids=chunk_ids,
                cited_url=cited["url"],
                pages_indexed=pages_indexed,
            )

    top = hits[0]
    return response(
        kind="fallback",
        answer=FALLBACK_TEMPLATE.format(title=top["title"]),
        citation={"title": top["title"], "url": top["url"]},
        last_updated=top["fetched_at"],
        chunk_ids=chunk_ids,
        cited_url=top["url"],
        pages_indexed=pages_indexed,
    )


def fixed_reply(
    kind: str,
    question: str = "",
    hits: list[dict] | None = None,
    pages_indexed: int = 5,
) -> dict:
    """Build the replies that never call Groq: pii, advice, performance, not_found."""
    hits = hits or []

    if kind == "pii":
        return response(
            kind="pii",
            answer=PII_REPLY,
            citation=None,
            last_updated="",
            pages_indexed=pages_indexed,
        )

    if kind == "advice":
        return response(
            kind="advice",
            answer=ADVICE_REPLY,
            citation=dict(ADVICE_CITATION),
            last_updated="",
            pages_indexed=pages_indexed,
        )

    if kind == "performance":
        page_id = mentioned_scheme(question) or (hits[0]["page_id"] if hits else AMC_PAGE_ID)
        reference = page_reference(page_id)
        url = reference["factsheet_url"] or reference["url"]
        return response(
            kind="performance",
            answer=PERFORMANCE_REPLY,
            citation={"title": reference["title"], "url": url},
            last_updated=reference["fetched_at"],
            chunk_ids=[hit["chunk_id"] for hit in hits],
            cited_url=url,
            pages_indexed=pages_indexed,
        )

    reference = page_reference(AMC_PAGE_ID)
    return response(
        kind="not_found",
        answer=NOT_FOUND_REPLY,
        citation={"title": reference["title"], "url": reference["url"]},
        last_updated=reference["fetched_at"],
        chunk_ids=[hit["chunk_id"] for hit in hits],
        cited_url=reference["url"],
        pages_indexed=pages_indexed,
    )
