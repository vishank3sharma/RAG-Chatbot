import importlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

EXPECTED_CORPUS = [
    {
        "id": "amc",
        "title": "AMC overview — HDFC Mutual Fund",
        "url": "https://groww.in/mutual-funds/amc/hdfc-mutual-funds",
    },
    {
        "id": "large-cap",
        "title": "HDFC Large Cap Fund Direct Growth",
        "url": "https://groww.in/mutual-funds/hdfc-large-cap-fund-direct-growth",
    },
    {
        "id": "flexi-cap",
        "title": "HDFC Flexi Cap Direct Plan Growth",
        "url": "https://groww.in/mutual-funds/hdfc-equity-fund-direct-growth",
    },
    {
        "id": "elss",
        "title": "HDFC ELSS Tax Saver Fund Direct Plan Growth",
        "url": "https://groww.in/mutual-funds/hdfc-elss-tax-saver-fund-direct-plan-growth",
    },
    {
        "id": "mid-cap",
        "title": "HDFC Mid Cap Fund Direct Growth",
        "url": "https://groww.in/mutual-funds/hdfc-mid-cap-fund-direct-growth",
    },
]

CONFIG_DEFAULTS = {
    "GROQ_API_KEY": "",
    "GROQ_MODEL": "qwen/qwen3.8-27b",
    "CHROMA_PATH": "store/chroma",
    "EMBEDDING_MODEL": "sentence-transformers/all-MiniLM-L6-v2",
    "EDUCATIONAL_LINK": "https://groww.in/mutual-funds",
    "TOP_K": 4,
    "MIN_SIMILARITY": 0.35,
    "COLLECTION": "hdfc_mf_faq",
}


def test_corpus_allowlist():
    records = json.loads((ROOT / "store" / "corpus.json").read_text())
    assert records == EXPECTED_CORPUS


def test_config_defaults(monkeypatch, capsys):
    for name in CONFIG_DEFAULTS:
        monkeypatch.delenv(name, raising=False)

    import config

    reloaded = importlib.reload(config)
    assert capsys.readouterr().out == ""
    for name, expected in CONFIG_DEFAULTS.items():
        assert getattr(reloaded, name) == expected


def test_packages_import():
    for module in (
        "api",
        "api.chat",
        "generate",
        "generate.answer",
        "guardrails",
        "guardrails.intent",
        "guardrails.pii",
        "pipeline",
        "pipeline.chunk",
        "pipeline.embed",
        "pipeline.load",
        "pipeline.retrieve",
    ):
        assert importlib.import_module(module) is not None
