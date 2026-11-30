"""Personal-data detection.

``contains_pii`` decides whether a question must be refused before it is
logged, embedded, or sent to a model. Pure functions: no I/O, no network.
"""

from __future__ import annotations

import re

# Five letters, four digits, one letter — e.g. ABCDE1234F.
PAN_RE = re.compile(r"\b[A-Z]{5}\s?\d{4}\s?[A-Z]\b", re.IGNORECASE)

# Twelve digits, spaces allowed in groups of four — e.g. 1234 5678 9012.
AADHAAR_RE = re.compile(r"\b\d{4}\s?\d{4}\s?\d{4}\b")

EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")

# Indian mobile: ten digits starting 6-9, optional +91 / 91 / 0 prefix, spaces
# or hyphens allowed between digits (98765 43210).
MOBILE_RE = re.compile(r"(?<!\d)(?:(?:\+91|91|0)[\s-]?)?[6-9](?:[\s-]?\d){9}(?!\d)")

# A six-digit code is only treated as an OTP when the message says "otp".
OTP_WORD_RE = re.compile(r"\botp\b", re.IGNORECASE)
SIX_DIGITS_RE = re.compile(r"\b\d{6}\b")

# A 9-18 digit run introduced by "account", "a/c", or "acct".
ACCOUNT_RE = re.compile(r"\b(?:account|a/c|acct)\b[^\d]{0,15}\d{9,18}\b", re.IGNORECASE)

CHECKS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("pan", PAN_RE),
    ("aadhaar", AADHAAR_RE),
    ("email", EMAIL_RE),
    ("mobile", MOBILE_RE),
    ("account", ACCOUNT_RE),
)


def find_pii(text: str) -> list[str]:
    """Return the kinds of personal data found in *text*, in a stable order."""
    if not text:
        return []

    found = [kind for kind, pattern in CHECKS if pattern.search(text)]
    if OTP_WORD_RE.search(text) and SIX_DIGITS_RE.search(text):
        found.append("otp")
    return found


def contains_pii(text: str) -> bool:
    """True when *text* contains PAN, Aadhaar, email, mobile, OTP, or account."""
    return bool(find_pii(text))
