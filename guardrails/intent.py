"""Question intent and scheme detection.

``classify`` returns ``pii``, ``advice``, ``performance``, or ``factual``.
``mentioned_scheme`` returns the one page a question names, if any.

Pure functions: no I/O, no network.
"""

from __future__ import annotations

import re

from guardrails.pii import contains_pii

PII = "pii"
ADVICE = "advice"
PERFORMANCE = "performance"
FACTUAL = "factual"

# "Buy", "sell", "should I", portfolio/allocation talk, "which fund should".
# Investment is matched as a verb ("invest", "investing"), not as the noun
# "investment", so "What is the minimum investment?" stays factual.
ADVICE_RE = re.compile(
    r"\b(?:buy|buying|sell|selling"
    r"|invest(?:ing|ed|s)?"
    r"|should\s+i"
    r"|portfolio"
    r"|allocation"
    r"|recommend(?:s|ed|ing)?"
    r"|suggest(?:s|ed|ing)?"
    r"|advice"
    r"|which\s+fund\s+should)\b",
    re.IGNORECASE,
)

# Return talk, CAGR, comparisons, and rankings.
PERFORMANCE_RE = re.compile(
    r"\b(?:returns?|cagr|how\s+much\s+did|outperform(?:s|ed|ing)?|ranking|which\s+fund\s+did\s+better)\b",
    re.IGNORECASE,
)

# A question anchored on a documented field stays factual even if it says
# "sell": "What is the exit load if I sell within a year?" is a fact request.
FACTUAL_ANCHOR_RE = re.compile(
    r"\b(?:exit\s+load|expense\s+ratio|lock[\s-]?in|minimum\s+sip|min\.?\s+sip|benchmark|riskometer)\b",
    re.IGNORECASE,
)

# ...unless it also asks for a recommendation.
RECOMMENDATION_RE = re.compile(
    r"\b(?:should\s+i|which\s+fund\s+should|recommend|advice|suggest)\b",
    re.IGNORECASE,
)

# Distinctive phrases per allowlist page. "hdfc" alone is not an amc match:
# "HDFC Large Cap Fund" must resolve to large-cap, not the AMC overview.
SCHEME_PHRASES: dict[str, tuple[str, ...]] = {
    "large-cap": (r"large[\s-]?cap",),
    "flexi-cap": (r"flexi[\s-]?cap",),
    "elss": (r"elss", r"tax[\s-]?saver"),
    "mid-cap": (r"mid[\s-]?cap",),
    "amc": (r"hdfc\s+mutual\s+fund",),
}

SCHEME_PATTERNS: dict[str, tuple[re.Pattern[str], ...]] = {
    scheme: tuple(re.compile(rf"\b{phrase}\b", re.IGNORECASE) for phrase in phrases)
    for scheme, phrases in SCHEME_PHRASES.items()
}


def classify(text: str) -> str:
    """Classify a question. PII wins over advice, which wins over performance."""
    if contains_pii(text):
        return PII
    if ADVICE_RE.search(text or ""):
        if FACTUAL_ANCHOR_RE.search(text) and not RECOMMENDATION_RE.search(text):
            return FACTUAL
        return ADVICE
    if PERFORMANCE_RE.search(text or ""):
        return PERFORMANCE
    return FACTUAL


def detected_schemes(text: str) -> set[str]:
    """Return every allowlist page id named in *text*."""
    if not text:
        return set()
    return {
        scheme
        for scheme, patterns in SCHEME_PATTERNS.items()
        if any(pattern.search(text) for pattern in patterns)
    }


def mentioned_scheme(text: str) -> str | None:
    """Return the single page a question names, or ``None``.

    A question naming two schemes returns ``None`` so retrieval searches the
    whole collection instead of guessing.
    """
    schemes = detected_schemes(text)
    return schemes.pop() if len(schemes) == 1 else None
