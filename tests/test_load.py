"""Unit tests for Phase 1 loading (no network)."""

import json

import httpx
import pytest
from bs4 import BeautifulSoup

from pipeline import load


def _soup(html: str) -> BeautifulSoup:
    return BeautifulSoup(html, "html.parser")


def test_normalise_url_ignores_trailing_slash_and_case():
    assert load.normalise_url("https://groww.in/mutual-funds/x/") == (
        "groww.in",
        "/mutual-funds/x",
    )
    assert load.normalise_url("https://GROWW.in/mutual-funds/x") == load.normalise_url(
        "https://groww.in/mutual-funds/x/"
    )


def test_lock_in_text_handles_years_months_days():
    assert load.lock_in_text({"years": 3, "months": 0, "days": 0}) == "3 years"
    assert load.lock_in_text({"years": 1, "months": 6, "days": 0}) == "1 year 6 months"
    assert load.lock_in_text({}) == ""
    assert load.lock_in_text(None) == ""


def test_scheme_facts_block_reads_next_data():
    payload = {
        "props": {
            "pageProps": {
                "mfServerSideData": {
                    "scheme_name": "HDFC Example Fund Direct Growth",
                    "fund_house": "HDFC Mutual Fund",
                    "category": "Equity",
                    "sub_category": "ELSS",
                    "expense_ratio": "1.18",
                    "exit_load": "Nil",
                    "lock_in": {"years": 3, "months": 0, "days": 0},
                    "return_stats": [{"risk": "Very High"}],
                    "benchmark_name": "NIFTY 500 Total Return Index",
                    "aum": 15108.43,
                    "min_sip_investment": 500,
                    "min_investment_amount": 500,
                    "nav": 1576.718,
                    "nav_date": "27-Nov-2026",
                    "launch_date": "01-Jan-2013",
                }
            }
        }
    }
    html = (
        "<html><body><main><p>body</p></main>"
        f'<script id="__NEXT_DATA__">{json.dumps(payload)}</script></body></html>'
    )
    block = load.scheme_facts_block(_soup(html))

    assert block.startswith("# Scheme facts")
    assert "Expense ratio: 1.18%" in block
    assert "Exit load: Nil" in block
    assert "Lock-in period: 3 years" in block
    assert "Risk rating: Very High" in block
    assert "Benchmark: NIFTY 500 Total Return Index" in block
    assert "Minimum SIP: ₹500" in block


def test_scheme_facts_block_absent_without_payload():
    assert load.scheme_facts_block(_soup("<html><body><p>hi</p></body></html>")) == ""


def test_extract_text_keeps_headings_and_tables():
    html = """
    <html><body><div id="root">
      <h1>HDFC Large Cap Fund</h1>
      <p>Expense ratio 0.99%.</p>
      <h2>Exit load</h2>
      <table><tr><th>Holding</th><th>Weight</th></tr>
             <tr><td>ICICI Bank</td><td>10.30%</td></tr></table>
    </div></body></html>
    """
    text = load.extract_text(_soup(html))
    assert "# HDFC Large Cap Fund" in text
    assert "# Exit load" in text
    assert "Holding: Weight" in text
    assert "ICICI Bank: 10.30%" in text


def test_extract_text_drops_link_heavy_chrome():
    links = "".join(
        f'<a href="/x{i}">Menu item number {i} with a few extra words</a>'
        for i in range(12)
    )
    html = f"""
    <html><body><div id="root">
      <div class="mega-menu">{links}</div>
      <h2>Exit load</h2>
      <p>Exit load is Nil for this scheme.</p>
    </div></body></html>
    """
    text = load.extract_text(_soup(html))
    assert "Menu item" not in text
    assert "# Exit load" in text
    assert "Exit load is Nil for this scheme." in text


def test_read_allowlist_rejects_wrong_count(tmp_path, monkeypatch):
    corpus = tmp_path / "corpus.json"
    corpus.write_text(json.dumps([{"id": "a", "title": "A", "url": "https://groww.in/a"}]))
    monkeypatch.setattr(load, "CORPUS_PATH", corpus)

    with pytest.raises(load.LoadError, match="exactly 5"):
        load.read_allowlist()


def test_read_allowlist_rejects_duplicate_urls(tmp_path, monkeypatch):
    records = [
        {"id": f"id{i}", "title": f"T{i}", "url": "https://groww.in/same"}
        for i in range(5)
    ]
    corpus = tmp_path / "corpus.json"
    corpus.write_text(json.dumps(records))
    monkeypatch.setattr(load, "CORPUS_PATH", corpus)

    with pytest.raises(load.LoadError, match="duplicate allowlist url"):
        load.read_allowlist()


def test_fetch_page_rejects_off_allowlist_redirect():
    page = {
        "id": "large-cap",
        "title": "HDFC Large Cap Fund Direct Growth",
        "url": "https://groww.in/mutual-funds/hdfc-large-cap-fund-direct-growth",
    }

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/mutual-funds/hdfc-large-cap-fund-direct-growth":
            return httpx.Response(302, headers={"location": "https://groww.in/elsewhere"})
        return httpx.Response(200, text="<html><body><p>elsewhere</p></body></html>")

    with httpx.Client(
        transport=httpx.MockTransport(handler), follow_redirects=True
    ) as client:
        with pytest.raises(load.LoadError, match="redirected to"):
            load.fetch_page(client, page)


def test_fetch_page_accepts_same_url_with_trailing_slash():
    page = {
        "id": "large-cap",
        "title": "HDFC Large Cap Fund Direct Growth",
        "url": "https://groww.in/mutual-funds/hdfc-large-cap-fund-direct-growth",
    }

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            text="<html><body><main><h2>Exit load</h2><p>Nil</p></main></body></html>",
        )

    with httpx.Client(
        transport=httpx.MockTransport(handler), follow_redirects=True
    ) as client:
        record = load.fetch_page(client, page)

    assert record["url"] == page["url"]
    assert "# Exit load" in record["text"]
    assert record["factsheet_url"] == ""
