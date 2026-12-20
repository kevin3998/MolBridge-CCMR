from __future__ import annotations

from typing import Iterable, List


FUNCTIONAL_LEAKAGE_TERMS = [
    "LiF-rich",
    "SEI",
    "CEI",
    "solvation regulation",
    "Li-ion coordination",
    "interphase stabilization",
    "performance improvement",
    "lithium metal stabilization",
    "suppress side reactions",
    "plating",
    "stripping",
    "Coulombic efficiency",
    "cycling performance",
    "dendrite suppression",
    "富LiF",
    "界面膜",
    "溶剂化调控",
    "锂离子配位",
    "性能提升",
    "稳定锂金属",
    "抑制副反应",
    "沉积",
    "剥离",
    "库伦效率",
    "枝晶抑制",
]

STAGE1_FORBIDDEN_TERMS = [
    "fluorinated",
    "fullerene",
    "macromolecular",
    "electron acceptor",
    "LiF-rich",
    "SEI",
    "CEI",
    "solvation regulation",
]

# Backwards-compatible alias: generic leakage means functional leakage.
LEAKAGE_TERMS = FUNCTIONAL_LEAKAGE_TERMS


def _check_terms(text: str, terms: Iterable[str]) -> dict:
    text = text or ""
    lowered = text.lower()
    matches: List[str] = []
    for term in terms:
        if term.lower() in lowered:
            matches.append(term)
    return {"leakage_flag": bool(matches), "matches": matches, "text": text}


def check_functional_leakage(text: str) -> dict:
    return _check_terms(text, FUNCTIONAL_LEAKAGE_TERMS)


def check_stage1_prompt_leakage(text: str) -> dict:
    return _check_terms(text, STAGE1_FORBIDDEN_TERMS)


def check_text_leakage(text: str) -> dict:
    return check_functional_leakage(text)


def assert_no_functional_leakage(text: str) -> None:
    report = check_functional_leakage(text)
    if report["leakage_flag"]:
        raise ValueError(f"Functional leakage terms detected: {report['matches']}")


def assert_no_stage1_prompt_leakage(text: str) -> None:
    report = check_stage1_prompt_leakage(text)
    if report["leakage_flag"]:
        raise ValueError(f"Stage 1 prompt leakage terms detected: {report['matches']}")


def assert_no_leakage(text: str) -> None:
    assert_no_functional_leakage(text)


def check_prompt_list(prompts: Iterable[str]) -> list:
    return [check_stage1_prompt_leakage(prompt) for prompt in prompts]
