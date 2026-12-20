"""Deterministic, explanation-free Stage 2 answer parser."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

from .count_contract import (
    COUNT_CONTRACT_SHA256,
    COUNT_CONTRACT_VERSION,
    MAX_CANONICAL_COUNT,
    normalize_registered_count_words,
    parse_canonical_count,
)
from .hashing import canonical_json_sha256
from .schemas import PARSER_VERSION


PARSER_CONTRACT_SHA256 = canonical_json_sha256(
    {
        "parser_version": PARSER_VERSION,
        "count_contract_version": COUNT_CONTRACT_VERSION,
        "count_contract_sha256": COUNT_CONTRACT_SHA256,
    }
)


@dataclass(frozen=True)
class ParseResult:
    ok: bool
    value: bool | int | float | None
    error: str | None = None


def _number_words() -> dict[str, int]:
    ones = [
        "zero",
        "one",
        "two",
        "three",
        "four",
        "five",
        "six",
        "seven",
        "eight",
        "nine",
    ]
    teens = {
        10: "ten",
        11: "eleven",
        12: "twelve",
        13: "thirteen",
        14: "fourteen",
        15: "fifteen",
        16: "sixteen",
        17: "seventeen",
        18: "eighteen",
        19: "nineteen",
    }
    tens = {
        20: "twenty",
        30: "thirty",
        40: "forty",
        50: "fifty",
        60: "sixty",
        70: "seventy",
        80: "eighty",
        90: "ninety",
    }

    def render(value: int) -> str:
        if value < 10:
            return ones[value]
        if value < 20:
            return teens[value]
        if value < 100:
            base = value // 10 * 10
            return tens[base] if value == base else f"{tens[base]} {ones[value % 10]}"
        hundreds = f"{ones[value // 100]} hundred"
        remainder = value % 100
        return hundreds if remainder == 0 else f"{hundreds} {render(remainder)}"

    return {render(value): value for value in range(257)}


_NUMBER_WORDS = _number_words()
_FLOAT_PATTERN = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$")


class DeterministicParser:
    version = PARSER_VERSION

    def parse(self, text: str, answer_type: str) -> ParseResult:
        if not isinstance(text, str):
            return ParseResult(False, None, "answer is not text")
        normalized = " ".join(text.strip().casefold().split())
        if answer_type == "binary":
            mapping = {
                "yes": True,
                "present": True,
                "no": False,
                "absent": False,
            }
            if normalized in mapping:
                return ParseResult(True, mapping[normalized])
            return ParseResult(False, None, "binary form is not registered")
        if answer_type in {"count", "integer"}:
            value = parse_canonical_count(normalized)
            if value is None:
                count_form = normalize_registered_count_words(normalized)
                value = _NUMBER_WORDS.get(count_form, -1)
            if value >= 0:
                return ParseResult(True, value)
            return ParseResult(
                False,
                None,
                (
                    "count must be a canonical decimal from 0 to "
                    f"{MAX_CANONICAL_COUNT} or a registered English form"
                ),
            )
        if answer_type == "signed_integer":
            if not re.fullmatch(r"[+-]?\d{1,3}", normalized):
                return ParseResult(False, None, "signed integer is not an exact numeric form")
            value = int(normalized)
            if -256 <= value <= 256:
                return ParseResult(True, value)
            return ParseResult(False, None, "signed integer must be between -256 and 256")
        if answer_type in {"float", "descriptor"}:
            if not _FLOAT_PATTERN.fullmatch(normalized):
                return ParseResult(False, None, "descriptor is not a finite numeric form")
            value = float(normalized)
            if math.isfinite(value):
                return ParseResult(True, value)
            return ParseResult(False, None, "descriptor is not finite")
        return ParseResult(False, None, f"unsupported answer type: {answer_type}")
