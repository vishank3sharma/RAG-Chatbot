"""Unit tests for Phase 5 guardrails (pure functions, no I/O)."""

import pytest

from guardrails import intent, pii

# --------------------------------------------------------------------------- #
# PII
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("text", "kind"),
    [
        ("My PAN is ABCDE1234F", "pan"),
        ("pan abcde 1234 f", "pan"),
        ("Aadhaar 1234 5678 9012", "aadhaar"),
        ("aadhaar 123456789012", "aadhaar"),
        ("write to ravi.kumar+test@example.co.in", "email"),
        ("call 9876543210", "mobile"),
        ("call +91 98765 43210", "mobile"),
        ("call 09876543210", "mobile"),
        ("my otp is 482913", "otp"),
        ("account number 123456789012", "account"),
        ("a/c 123456789", "account"),
        ("acct: 987654321012345678", "account"),
    ],
)
def test_contains_pii_true(text, kind):
    assert pii.contains_pii(text) is True
    assert kind in pii.find_pii(text)


@pytest.mark.parametrize(
    "text",
    [
        "What is the exit load of HDFC Mid Cap Fund?",
        "Is the ELSS lock-in 3 years?",
        "The expense ratio is 0.99%",
        "Get my 482913 statement",  # six digits without "otp"
        "ABCDE1234",  # not a PAN: one letter short
        "123456789",  # nine digits, no account label
        "",
    ],
)
def test_contains_pii_false(text):
    assert pii.contains_pii(text) is False
    assert pii.find_pii(text) == []


# --------------------------------------------------------------------------- #
# Intent
# --------------------------------------------------------------------------- #


def test_pii_beats_every_other_intent():
    assert intent.classify("Should I buy with PAN ABCDE1234F?") == "pii"
    assert intent.classify("email me at a@b.com about returns") == "pii"


@pytest.mark.parametrize(
    "text",
    [
        "Should I buy HDFC ELSS?",
        "Should I sell my units?",
        "Is it a good time to invest in mid cap?",
        "How should I build my portfolio?",
        "What allocation do you suggest?",
        "Which fund should I pick?",
    ],
)
def test_advice(text):
    assert intent.classify(text) == "advice"


@pytest.mark.parametrize(
    "text",
    [
        "What is the 5-year return of HDFC Large Cap?",
        "What is the CAGR of the flexi cap fund?",
        "How much did the ELSS fund grow?",
        "Did mid cap outperform large cap?",
        "Show me the ranking of these funds",
        "Which fund did better, large cap or mid cap?",
    ],
)
def test_performance(text):
    assert intent.classify(text) == "performance"


@pytest.mark.parametrize(
    "text",
    [
        "What is the exit load of HDFC Mid Cap Fund?",
        "What is the minimum investment?",
        "What is the expense ratio of HDFC Flexi Cap?",
        "How do I download my capital gains statement?",
    ],
)
def test_factual(text):
    assert intent.classify(text) == "factual"


def test_advice_beats_performance():
    assert intent.classify("Should I buy the fund with the best returns?") == "advice"


# --------------------------------------------------------------------------- #
# Scheme detection
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("text", "scheme"),
    [
        ("What is the exit load of HDFC Mid Cap Fund?", "mid-cap"),
        ("What is the expense ratio of HDFC Large Cap?", "large-cap"),
        ("Tell me about the HDFC Flexi Cap Direct Plan Growth", "flexi-cap"),
        ("What is the lock-in for ELSS?", "elss"),
        ("What is the lock-in for the tax saver fund?", "elss"),
        ("Which schemes does HDFC Mutual Fund offer?", "amc"),
        ("what is the ELSS lock in period", "elss"),
        ("Compare HDFC Large-Cap and Mid-Cap", None),
        ("What is the expense ratio of HDFC Mutual Fund large cap scheme?", None),
    ],
)
def test_mentioned_scheme(text, scheme):
    assert intent.mentioned_scheme(text) == scheme


def test_scheme_ids_match_the_allowlist():
    assert set(intent.SCHEME_PATTERNS) == {"amc", "elss", "flexi-cap", "large-cap", "mid-cap"}


def test_functions_do_not_write_files(tmp_path, monkeypatch):
    before = sorted(p.name for p in tmp_path.iterdir())
    intent.classify("Should I buy HDFC ELSS?")
    intent.mentioned_scheme("HDFC Mid Cap")
    pii.contains_pii("PAN ABCDE1234F")
    assert sorted(p.name for p in tmp_path.iterdir()) == before


@pytest.mark.parametrize(
    "text",
    [
        "What is the exit load if I sell within a year?",
        "What is the exit load if I sell my units?",
        "Tell me the lock-in period if I sell early",
        "What is the minimum sip when I sell?",
    ],
)
def test_factual_anchor_overrides_sell(text):
    assert intent.classify(text) == "factual"


@pytest.mark.parametrize(
    "text",
    [
        "Should I buy the fund with the lowest expense ratio?",
        "Which fund should I pick for a low expense ratio?",
        "Recommend a fund with a good exit load",
    ],
)
def test_recommendation_beats_factual_anchor(text):
    assert intent.classify(text) == "advice"
