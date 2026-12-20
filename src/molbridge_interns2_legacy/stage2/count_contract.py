"""Canonical count domain shared by Stage 2 targets and evaluation."""

from __future__ import annotations

import re

from .hashing import canonical_json_sha256


COUNT_CONTRACT_VERSION = "canonical_count_v2"
MAX_GRAPH_ATOMS = 256
MAX_CANONICAL_COUNT = MAX_GRAPH_ATOMS * (MAX_GRAPH_ATOMS - 1) // 2
MAX_ENGLISH_COUNT = 256

_CANONICAL_COUNT_PATTERN = re.compile(r"(?:0|[1-9][0-9]*)")
_ENGLISH_COUNT_PATTERN = re.compile(r"[a-z]+(?:[ -][a-z]+)*")

COUNT_CONTRACT_SHA256 = canonical_json_sha256(
    {
        "version": COUNT_CONTRACT_VERSION,
        "numeric_format": "0|[1-9][0-9]*",
        "numeric_minimum": 0,
        "numeric_maximum": MAX_CANONICAL_COUNT,
        "english_minimum": 0,
        "english_maximum": MAX_ENGLISH_COUNT,
        "max_graph_atoms": MAX_GRAPH_ATOMS,
    }
)


def parse_canonical_count(text: str) -> int | None:
    """Return an in-domain canonical decimal count, or ``None``."""

    if not isinstance(text, str) or _CANONICAL_COUNT_PATTERN.fullmatch(text) is None:
        return None
    value = int(text)
    return value if value <= MAX_CANONICAL_COUNT else None


def normalize_registered_count_words(text: str) -> str | None:
    """Normalize one exact word separator while rejecting malformed hyphens."""

    if not isinstance(text, str) or _ENGLISH_COUNT_PATTERN.fullmatch(text) is None:
        return None
    return text.replace("-", " ")
