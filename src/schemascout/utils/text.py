"""Text helpers: identifier splitting and tokenisation for BM25."""

from __future__ import annotations

import re

_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_NON_ALNUM = re.compile(r"[^A-Za-z0-9]+")
_DIGIT_EDGE = re.compile(r"(?<=[A-Za-z])(?=[0-9])|(?<=[0-9])(?=[A-Za-z])")


def split_identifier(name: str) -> str:
    """Split snake_case / CamelCase / digits into lowercase words.

    `AvgScrMath` -> "avg scr math", `cust_rep_xref` -> "cust rep xref",
    `FRPM Count (K-12)` -> "frpm count k 12".
    """
    spaced = _NON_ALNUM.sub(" ", name)
    spaced = _CAMEL.sub(" ", spaced)
    spaced = _DIGIT_EDGE.sub(" ", spaced)
    return " ".join(spaced.lower().split())


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens with identifiers split (used by BM25)."""
    return split_identifier(text).split()
