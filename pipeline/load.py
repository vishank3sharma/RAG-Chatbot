"""Phase 1 — Loading.

Downloads the five allowlisted Groww pages and writes one raw page per id to
``store/raw/<id>.json``, plus ``store/raw/manifest.json``.

Run with::

    python -m pipeline.load

The allowlist in ``store/corpus.json`` is the only source of URLs. Any URL that
redirects off its allowlisted host or path is a failure and its body is thrown
away. Nothing here follows links: the only link that escapes this module is the
factsheet href, which is stored and never requested.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urljoin, urlsplit

import httpx
from bs4 import BeautifulSoup, Tag

import config

CORPUS_PATH = config.ROOT / "store" / "corpus.json"
RAW_DIR = config.ROOT / "store" / "raw"
MANIFEST_PATH = RAW_DIR / "manifest.json"

EXPECTED_PAGES = 5
TIMEOUT_SECONDS = 30.0

USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/131.0.0.0 Safari/537.36"
)

REQUEST_HEADERS = {
    "User-Agent": USER_AGENT,
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}

# Removed before any text is read, so they can never reach a raw page.
STRIP_TAGS = ("script", "style", "noscript", "nav", "footer", "header", "iframe")

HEADING_TAGS = {"h1", "h2", "h3", "h4", "h5", "h6"}
BLOCK_TAGS = {
    "p",
    "li",
    "dd",
    "dt",
    "blockquote",
    "figcaption",
    "pre",
    "address",
    "caption",
}


class LoadError(Exception):
    """A page (or the allowlist) could not be loaded as required."""


# --------------------------------------------------------------------------- #
# Allowlist
# --------------------------------------------------------------------------- #


def read_allowlist() -> list[dict]:
    """Read and validate ``store/corpus.json``.

    Raises ``LoadError`` if the file is unusable, so callers can exit before
    writing anything.
    """
    if not CORPUS_PATH.exists():
        raise LoadError(f"missing allowlist: {CORPUS_PATH}")

    try:
        pages = json.loads(CORPUS_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise LoadError(f"allowlist is not valid JSON: {exc}") from exc

    if not isinstance(pages, list):
        raise LoadError("allowlist must be a JSON array")
    if len(pages) != EXPECTED_PAGES:
        raise LoadError(
            f"allowlist must contain exactly {EXPECTED_PAGES} pages, found {len(pages)}"
        )

    ids: set[str] = set()
    urls: set[str] = set()
    for record in pages:
        if not isinstance(record, dict):
            raise LoadError("every allowlist record must be an object")
        missing = [key for key in ("id", "title", "url") if not record.get(key)]
        if missing:
            raise LoadError(f"allowlist record missing {missing}: {record!r}")
        if record["id"] in ids:
            raise LoadError(f"duplicate allowlist id: {record['id']}")
        normalised = normalise_url(record["url"])
        if normalised in urls:
            raise LoadError(f"duplicate allowlist url: {record['url']}")
        ids.add(record["id"])
        urls.add(normalised)

    return pages


def normalise_url(url: str) -> tuple[str, str]:
    """Return ``(host, path)`` with a trailing slash removed from the path."""
    parts = urlsplit(url)
    path = parts.path.rstrip("/") or "/"
    return parts.netloc.lower(), path


# --------------------------------------------------------------------------- #
# Fetching
# --------------------------------------------------------------------------- #


def fetch_page(client: httpx.Client, page: dict) -> dict:
    """Fetch one allowlisted page and return a raw-page record."""
    allowlisted = normalise_url(page["url"])

    response = client.get(page["url"])
    response.raise_for_status()

    final_url = str(response.url)
    if normalise_url(final_url) != allowlisted:
        raise LoadError(f"redirected to {final_url}")

    soup = BeautifulSoup(response.text, "html.parser")
    factsheet_url = find_factsheet_url(soup, page["url"])

    # Groww ships the scheme's own machine-readable record in __NEXT_DATA__.
    # Some required facts (lock-in especially) never appear in the rendered
    # text, so lift a whitelisted subset before the script tags are removed.
    scheme_facts = scheme_facts_block(soup)

    for tag in soup.find_all(STRIP_TAGS):
        tag.decompose()

    text = extract_text(soup)
    if not text.strip():
        raise LoadError("no main content found after removing chrome")
    if scheme_facts:
        text = f"{scheme_facts}\n\n{text}"

    return {
        "id": page["id"],
        "title": page["title"],
        "url": page["url"],
        "fetched_at": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "text": text,
        "factsheet_url": factsheet_url,
    }


def find_factsheet_url(soup: BeautifulSoup, base_url: str) -> str:
    """Return the absolute factsheet href found on the page, or ``""``."""
    for anchor in soup.find_all("a", href=True):
        href = anchor["href"]
        label = anchor.get_text(" ")
        if "factsheet" in href.lower() or "factsheet" in label.lower():
            return urljoin(base_url, href)
    return ""


# --------------------------------------------------------------------------- #
# Scheme facts (from the page's own __NEXT_DATA__ payload)
# --------------------------------------------------------------------------- #


def next_data(soup: BeautifulSoup) -> dict:
    """Return the page's Next.js payload, or ``{}`` when absent/invalid."""
    script = soup.find("script", id="__NEXT_DATA__")
    if not script or not script.string:
        return {}
    try:
        payload = json.loads(script.string)
    except json.JSONDecodeError:
        return {}
    return payload if isinstance(payload, dict) else {}


def scheme_record(soup: BeautifulSoup) -> dict:
    """Return the current scheme's record from the Next.js payload."""
    record = (
        next_data(soup)
        .get("props", {})
        .get("pageProps", {})
        .get("mfServerSideData")
    )
    return record if isinstance(record, dict) else {}


def risk_rating(record: dict) -> str:
    for stats in record.get("return_stats") or []:
        if not isinstance(stats, dict):
            continue
        for key in ("risk_rating", "risk"):
            if stats.get(key):
                return str(stats[key]).strip()
    return ""


def lock_in_text(value) -> str:
    if not isinstance(value, dict):
        return ""
    units = (("years", "year"), ("months", "month"), ("days", "day"))
    parts = []
    for key, unit in units:
        amount = value.get(key)
        if isinstance(amount, (int, float)) and amount:
            plural = "s" if amount != 1 else ""
            parts.append(f"{amount:g} {unit}{plural}")
    return " ".join(parts)


def scheme_facts_block(soup: BeautifulSoup) -> str:
    """Render the scheme's key facts as heading-prefixed lines."""
    record = scheme_record(soup)
    if not record:
        return ""

    expense = record.get("expense_ratio")
    aum = record.get("aum")
    nav = record.get("nav")

    rows = [
        ("Scheme name", record.get("scheme_name")),
        ("Fund house", record.get("fund_house")),
        (
            "Category",
            " / ".join(
                part
                for part in (record.get("category"), record.get("sub_category"))
                if part
            ),
        ),
        ("Expense ratio", f"{expense}%" if expense not in (None, "") else ""),
        ("Exit load", record.get("exit_load")),
        ("Lock-in period", lock_in_text(record.get("lock_in"))),
        ("Risk rating", risk_rating(record)),
        ("Benchmark", record.get("benchmark_name") or record.get("benchmark")),
        (
            "Fund size (AUM)",
            f"₹{aum:,.2f} Cr" if isinstance(aum, (int, float)) else "",
        ),
        (
            "Minimum SIP",
            f"₹{record['min_sip_investment']:,.0f}"
            if isinstance(record.get("min_sip_investment"), (int, float))
            else "",
        ),
        (
            "Minimum investment",
            f"₹{record['min_investment_amount']:,.0f}"
            if isinstance(record.get("min_investment_amount"), (int, float))
            else "",
        ),
        (
            "NAV",
            f"₹{nav:,.3f} as on {record.get('nav_date')}"
            if isinstance(nav, (int, float)) and record.get("nav_date")
            else "",
        ),
        ("Launch date", record.get("launch_date")),
    ]

    lines = ["# Scheme facts"]
    lines.extend(
        f"{label}: {value}"
        for label, value in rows
        if value not in (None, "")
    )
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Text extraction
# --------------------------------------------------------------------------- #


def extract_text(soup: BeautifulSoup) -> str:
    """Flatten the page's main content into heading/paragraph/table lines."""
    root = content_root(soup)
    prune_link_blocks(root)
    lines: list[str] = []
    _walk(root, lines)

    deduped: list[str] = []
    for line in lines:
        if not line or (deduped and deduped[-1] == line):
            continue
        deduped.append(line)
    return "\n".join(deduped)


def content_root(soup: BeautifulSoup) -> Tag:
    """Prefer the largest ``main``/``article``, else the largest content block."""
    body = soup.body
    if body is None:
        return soup

    body_size = len(_clean(body.get_text(" ")))
    land_marks = soup.find_all(["main", "article"])
    if land_marks:
        best = max(land_marks, key=lambda tag: len(_clean(tag.get_text(" "))))
        if body_size == 0 or len(_clean(best.get_text(" "))) >= body_size * 0.5:
            return best

    blocks = body.find_all(["div", "section"])
    if blocks:
        return max(blocks, key=lambda tag: len(_clean(tag.get_text(" "))))
    return body


def _walk(node: Tag, lines: list[str]) -> None:
    # Text sitting directly on this node (outside any child element).
    for string in node.find_all(string=True, recursive=False):
        text = _clean(str(string))
        if text:
            lines.append(text)

    for child in node.find_all(recursive=False):
        name = child.name
        if name in HEADING_TAGS:
            text = _clean(child.get_text(" "))
            if text:
                lines.append(f"# {text}")
        elif name == "table":
            lines.extend(_table_lines(child))
        elif _has_block_descendant(child):
            _walk(child, lines)
        else:
            text = _clean(child.get_text(" "))
            if text:
                lines.append(text)


def _has_block_descendant(tag: Tag) -> bool:
    return tag.find(list(HEADING_TAGS | BLOCK_TAGS | {"table"})) is not None


def prune_link_blocks(
    root: Tag,
    min_chars: int = 250,
    min_links: int = 6,
    density: float = 0.85,
) -> int:
    """Drop subtrees that are little more than a list of links.

    Groww renders its mega-menu and cross-sell cards as plain ``div``s, so tag
    names alone do not identify chrome. A block whose text is mostly anchor
    text is navigation, not scheme content.
    """
    removed = 0
    changed = True
    while changed:
        changed = False
        for element in root.find_all(["div", "section", "ul", "aside"]):
            if element.decomposed:
                continue
            total = len(_clean(element.get_text(" ")))
            if total < min_chars:
                continue
            links = element.find_all("a")
            if len(links) < min_links:
                continue
            link_chars = sum(len(_clean(link.get_text(" "))) for link in links)
            if link_chars / total >= density:
                element.decompose()
                removed += 1
                changed = True
    return removed


def _table_lines(table: Tag) -> list[str]:
    """Render table rows as ``Label: value`` lines."""
    lines: list[str] = []
    for row in table.find_all("tr"):
        cells = [_clean(cell.get_text(" ")) for cell in row.find_all(["th", "td"])]
        cells = [cell for cell in cells if cell]
        if not cells:
            continue
        if len(cells) == 1:
            lines.append(cells[0])
        else:
            lines.append(f"{cells[0]}: {' '.join(cells[1:])}")
    return lines


def _clean(text: str) -> str:
    return " ".join(text.split())


# --------------------------------------------------------------------------- #
# Writing
# --------------------------------------------------------------------------- #


def prune_raw_dir(known_ids: set[str]) -> None:
    """Delete stray files so the raw folder holds only allowed pages."""
    if not RAW_DIR.exists():
        return
    for path in RAW_DIR.iterdir():
        if path.name == MANIFEST_PATH.name:
            continue
        if path.is_file() and path.stem not in known_ids:
            path.unlink()


def write_page(page: dict) -> Path:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    path = RAW_DIR / f"{page['id']}.json"
    path.write_text(json.dumps(page, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def write_manifest(ids: list[str], complete: bool) -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    payload = {"complete": complete, "ids": ids}
    MANIFEST_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #


def main() -> int:
    try:
        pages = read_allowlist()
    except LoadError as exc:
        print(f"error: {exc}", file=sys.stderr)
        # Never leave a stale "complete" manifest behind after a bad run.
        if RAW_DIR.exists():
            write_manifest([], complete=False)
        return 2

    known_ids = {page["id"] for page in pages}
    prune_raw_dir(known_ids)

    written: list[str] = []
    failures: list[tuple[str, str]] = []

    with httpx.Client(
        headers=REQUEST_HEADERS,
        timeout=TIMEOUT_SECONDS,
        follow_redirects=True,
    ) as client:
        for page in pages:
            try:
                record = fetch_page(client, page)
            except LoadError as exc:
                failures.append((page["id"], str(exc)))
                continue
            except httpx.HTTPError as exc:
                failures.append((page["id"], f"{type(exc).__name__}: {exc}"))
                continue
            write_page(record)
            written.append(page["id"])
            print(f"loaded {page['id']:<10} {len(record['text']):>7} chars")

    complete = not failures and len(written) == EXPECTED_PAGES
    write_manifest(written, complete=complete)

    if not complete:
        for page_id, reason in failures:
            print(f"FAILED {page_id}: {reason}", file=sys.stderr)
        print(f"incomplete: {len(written)}/{EXPECTED_PAGES} pages loaded", file=sys.stderr)
        return 1

    print(f"complete: {len(written)}/{EXPECTED_PAGES} pages -> {RAW_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
