"""Strict controlled-language parser shared by Stage 2 caption consumers."""

from __future__ import annotations

from dataclasses import dataclass

from .facts import build_structure_fact_registry
from .parsing import DeterministicParser


@dataclass(frozen=True)
class CaptionParseResult:
    ok: bool
    facts: frozenset[str]
    error: str | None = None


class ControlledCaptionParser:
    def __init__(self) -> None:
        self.registry = build_structure_fact_registry()
        self.value_parser = DeterministicParser()
        subjects = {}
        for fact_id in self.registry.fact_ids:
            subject = fact_id.removesuffix("_present").replace("_", " ")
            if subject in subjects:
                raise ValueError("caption fact subjects are not unique")
            subjects[subject] = fact_id
        self.subjects = subjects

    def parse(self, text: str) -> CaptionParseResult:
        if not isinstance(text, str):
            return CaptionParseResult(False, frozenset(), "caption is not text")
        normalized = " ".join(text.strip().casefold().split())
        if normalized.endswith("."):
            normalized = normalized[:-1]
        if not normalized:
            return CaptionParseResult(False, frozenset(), "caption is empty")
        facts = []
        for statement in normalized.split(";"):
            statement = statement.strip()
            if statement.count(" is ") != 1:
                return CaptionParseResult(
                    False, frozenset(), "caption statement is not controlled"
                )
            subject, raw_value = statement.split(" is ", 1)
            fact_id = self.subjects.get(subject)
            if fact_id is None:
                return CaptionParseResult(
                    False, frozenset(), "caption subject is not registered"
                )
            fact = self.registry.get(fact_id)
            parsed = self.value_parser.parse(raw_value, fact.answer_type)
            if not parsed.ok:
                return CaptionParseResult(
                    False, frozenset(), "caption value is not registered"
                )
            if fact.answer_type == "binary":
                value = "present" if parsed.value is True else "absent"
            else:
                value = str(parsed.value)
            facts.append(f"{fact_id}={value}")
        if len(set(facts)) != len(facts):
            return CaptionParseResult(False, frozenset(), "caption repeats a fact")
        return CaptionParseResult(True, frozenset(facts))
