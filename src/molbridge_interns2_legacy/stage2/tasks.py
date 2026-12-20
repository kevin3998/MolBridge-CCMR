"""Deterministic, exact-quota Stage 2 task scheduling."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Mapping, Sequence

from .count_contract import MAX_ENGLISH_COUNT, parse_canonical_count
from .facts import FactRegistry
from .hashing import is_sha256
from .schemas import FIXED_DATA_SEED
from .templates import TASK_TYPES, TemplateRegistry


TASK_RATIOS = {"caption": 0.1875, "binary": 0.25, "count": 0.25, "local": 0.1875, "preference": 0.125}


@dataclass(frozen=True)
class MoleculeTaskSource:
    molecule_hash: str
    scaffold_hash: str
    token_reference: str
    fact_targets: Mapping[str, str]
    preference_available: bool
    preference_fact_ids: tuple[str, ...]
    provenance_hashes: Mapping[str, str]


@dataclass(frozen=True)
class ScheduledTask:
    molecule_hash: str
    scaffold_hash: str
    token_reference: str
    assigned_task_type: str
    effective_task_type: str
    template_id: str
    fact_ids: tuple[str, ...]
    target: str
    answer_type: str
    preference_mask: bool
    provenance_hashes: Mapping[str, str]
    binary_polarity: str | None = None

    def to_training_record(self) -> dict:
        return {
            "molecule_hash": self.molecule_hash,
            "scaffold_hash": self.scaffold_hash,
            "token_reference": self.token_reference,
            "assigned_task_type": self.assigned_task_type,
            "effective_task_type": self.effective_task_type,
            "template_id": self.template_id,
            "fact_ids": list(self.fact_ids),
            "target": self.target,
            "answer_type": self.answer_type,
            "preference_mask": self.preference_mask,
            "provenance_hashes": dict(self.provenance_hashes),
        }


def _key(domain: str, molecule_hash: str, epoch: int, seed: int) -> str:
    payload = f"{domain}\0{molecule_hash}\0{epoch}\0{seed}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def task_quotas(
    record_count: int,
    ratios: Mapping[str, float] = TASK_RATIOS,
) -> dict[str, int]:
    if (
        record_count < 0
        or tuple(ratios) != tuple(TASK_RATIOS)
        or not math.isclose(sum(ratios.values()), 1.0, abs_tol=1e-12)
        or any(value < 0 for value in ratios.values())
    ):
        raise ValueError("task ratios must be ordered, nonnegative, and sum to one")
    raw = {task: record_count * ratio for task, ratio in ratios.items()}
    quotas = {task: math.floor(value) for task, value in raw.items()}
    remainder = record_count - sum(quotas.values())
    order = {task: index for index, task in enumerate(ratios)}
    ranked = sorted(
        ratios,
        key=lambda task: (-(raw[task] - quotas[task]), order[task]),
    )
    for task in ranked[:remainder]:
        quotas[task] += 1
    return quotas


def assign_task_types(
    sources: Sequence[MoleculeTaskSource],
    *,
    epoch: int,
    fixed_data_seed: int,
    task_ratios: Mapping[str, float] = TASK_RATIOS,
) -> dict[str, str]:
    ranked = sorted(
        sources,
        key=lambda source: _key("task", source.molecule_hash, epoch, fixed_data_seed),
    )
    quotas = task_quotas(len(ranked), task_ratios)
    assigned: dict[str, str] = {}
    cursor = 0
    for task_type in task_ratios:
        for source in ranked[cursor : cursor + quotas[task_type]]:
            assigned[source.molecule_hash] = task_type
        cursor += quotas[task_type]
    return assigned


def _choose(values: Sequence[str], key: str) -> str:
    if not values:
        raise ValueError("deterministic selection has no candidates")
    index = int(key, 16) % len(values)
    return sorted(values)[index]


def _validate_sources(
    sources: Sequence[MoleculeTaskSource],
    fact_registry: FactRegistry,
) -> None:
    hashes = [source.molecule_hash for source in sources]
    if len(set(hashes)) != len(hashes):
        raise ValueError("task sources contain duplicate molecule hashes")
    for source in sources:
        if (
            not is_sha256(source.molecule_hash)
            or not is_sha256(source.scaffold_hash)
            or not source.token_reference
            or not source.fact_targets
            or any(not is_sha256(value) for value in source.provenance_hashes.values())
            or len(set(source.preference_fact_ids)) != len(source.preference_fact_ids)
            or not set(source.preference_fact_ids).issubset(source.fact_targets)
            or source.preference_available != bool(source.preference_fact_ids)
        ):
            raise ValueError("task source violates the strict hash/data contract")
        for fact_id, target in source.fact_targets.items():
            fact = fact_registry.get(fact_id)
            if (
                fact.answer_type in {"count", "integer"}
                and parse_canonical_count(target) is None
            ):
                raise ValueError("count target violates the canonical count contract")


def _binary_value(answer_type: str, target: str) -> bool | None:
    normalized = target.strip().casefold()
    if answer_type == "binary":
        if normalized in {"yes", "present"}:
            return True
        if normalized in {"no", "absent"}:
            return False
        return None
    if answer_type in {"count", "integer"}:
        value = parse_canonical_count(normalized)
        if value is None:
            return None
        return value > 0 if value >= 0 else None
    return None


def _count_word(value: int) -> str:
    ones = (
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
    )
    teens = (
        "ten",
        "eleven",
        "twelve",
        "thirteen",
        "fourteen",
        "fifteen",
        "sixteen",
        "seventeen",
        "eighteen",
        "nineteen",
    )
    tens = (
        "",
        "",
        "twenty",
        "thirty",
        "forty",
        "fifty",
        "sixty",
        "seventy",
        "eighty",
        "ninety",
    )
    if value < 10:
        return ones[value]
    if value < 20:
        return teens[value - 10]
    if value < 100:
        base, remainder = divmod(value, 10)
        return tens[base] if remainder == 0 else f"{tens[base]} {ones[remainder]}"
    hundreds, remainder = divmod(value, 100)
    prefix = f"{ones[hundreds]} hundred"
    return prefix if remainder == 0 else f"{prefix} {_count_word(remainder)}"


def _verbalize_target(answer_type: str, target: str, key: str) -> str:
    if answer_type == "binary":
        value = _binary_value(answer_type, target)
        if value is None:
            raise ValueError("binary target has no registered verbalization")
        candidates = ("yes", "present") if value else ("no", "absent")
        return _choose(candidates, key)
    if answer_type in {"count", "integer"}:
        value = parse_canonical_count(target)
        if value is None:
            raise ValueError("count target violates the canonical count contract")
        if value > MAX_ENGLISH_COUNT:
            return str(value)
        return _choose((str(value), _count_word(value)), key)
    if answer_type == "signed_integer":
        try:
            value = int(target)
        except ValueError as error:
            raise ValueError("signed integer target is invalid") from error
        if value < -256 or value > 256:
            raise ValueError("signed integer target is outside -256..256")
        return str(value)
    return target


def _caption_candidate(
    fact_id: str,
    target: str,
    registry: FactRegistry,
) -> bool:
    fact = registry.get(fact_id)
    if fact.answer_type == "binary":
        return _binary_value(fact.answer_type, target) is True
    if fact.answer_type in {"count", "integer", "signed_integer"}:
        try:
            return int(target) > 0
        except ValueError:
            return False
    return False


def _fact_subject(fact_id: str) -> str:
    if fact_id.endswith("_present"):
        fact_id = fact_id.removesuffix("_present")
    return fact_id.replace("_", " ")


def _render_fact_set(
    source: MoleculeTaskSource,
    fact_ids: Sequence[str],
    registry: FactRegistry,
    *,
    epoch: int,
    fixed_data_seed: int,
    canonical_targets: bool = False,
) -> str:
    statements = []
    for fact_id in fact_ids:
        fact = registry.get(fact_id)
        raw_target = source.fact_targets[fact_id]
        subject = _fact_subject(fact_id)
        if fact.answer_type == "binary":
            value = _binary_value(fact.answer_type, raw_target)
            if value is None:
                raise ValueError("caption fact has an invalid binary target")
            statement = f"{subject} is {'present' if value else 'absent'}"
        else:
            value = (
                raw_target
                if canonical_targets
                else _verbalize_target(
                    fact.answer_type,
                    raw_target,
                    _key(
                        f"verbalization:{fact_id}",
                        source.molecule_hash,
                        epoch,
                        fixed_data_seed,
                    ),
                )
            )
            statement = f"{subject} is {value}"
        statements.append(statement)
    if not statements:
        raise ValueError("controlled fact target cannot be empty")
    return "; ".join(statements) + "."


def _fact_candidates(
    source: MoleculeTaskSource,
    registry: FactRegistry,
    task_type: str,
    polarity: str | None,
) -> list[str]:
    candidates = []
    for fact_id, target in source.fact_targets.items():
        fact = registry.get(fact_id)
        if task_type == "binary":
            value = _binary_value(fact.answer_type, target)
            matches = value is not None and fact.group != "local_environment"
            if polarity == "positive":
                matches = matches and value is True
            elif polarity == "negative":
                matches = matches and value is False
        elif task_type == "count":
            matches = (
                fact.answer_type in {"count", "integer", "signed_integer"}
                and fact.group
                in {"composition_count", "bond", "ring_topology"}
            )
        elif task_type == "local":
            matches = fact.group == "local_environment"
        else:
            matches = True
        if matches:
            candidates.append(fact_id)
    return candidates


def schedule_epoch_tasks(
    sources: Sequence[MoleculeTaskSource],
    *,
    epoch: int,
    fact_registry: FactRegistry,
    template_registry: TemplateRegistry,
    fixed_data_seed: int = FIXED_DATA_SEED,
    task_ratios: Mapping[str, float] = TASK_RATIOS,
    forced_fact_ids: Mapping[str, str] | None = None,
    assigned_task_types: Mapping[str, str] | None = None,
    forced_fact_sets: Mapping[str, Sequence[str]] | None = None,
    native_preference_answers: bool = False,
    canonical_targets: bool = False,
) -> list[ScheduledTask]:
    if epoch < 0:
        raise ValueError("epoch must be non-negative")
    _validate_sources(sources, fact_registry)
    if assigned_task_types is None:
        assigned = assign_task_types(
            sources,
            epoch=epoch,
            fixed_data_seed=fixed_data_seed,
            task_ratios=task_ratios,
        )
    else:
        assigned = dict(assigned_task_types)
        expected_hashes = {source.molecule_hash for source in sources}
        if (
            set(assigned) != expected_hashes
            or any(task_type not in task_ratios for task_type in assigned.values())
        ):
            raise ValueError("explicit task assignment is incomplete or invalid")
    forced = dict(forced_fact_ids or {})
    forced_sets = {
        identity: tuple(fact_ids)
        for identity, fact_ids in (forced_fact_sets or {}).items()
    }
    if not set(forced).issubset(assigned):
        raise ValueError("forced fact assignment contains an unknown molecule")
    if not set(forced_sets).issubset(assigned):
        raise ValueError("forced fact-set assignment contains an unknown molecule")

    binary_sources = sorted(
        [source for source in sources if assigned[source.molecule_hash] == "binary"],
        key=lambda source: _key(
            "polarity", source.molecule_hash, epoch, fixed_data_seed
        ),
    )
    positive_count = (
        (len(binary_sources) + 1) // 2
        if epoch % 2 == 0
        else len(binary_sources) // 2
    )
    polarities = {
        source.molecule_hash: (
            "positive" if index < positive_count else "negative"
        )
        for index, source in enumerate(binary_sources)
    }

    scheduled = []
    for source in sources:
        assigned_task = assigned[source.molecule_hash]
        polarity = polarities.get(source.molecule_hash)
        effective_task = assigned_task
        preference_mask = assigned_task == "preference"
        selection_task = assigned_task
        if assigned_task == "preference" and not source.preference_available:
            effective_task = "ordinary_qa"
            preference_mask = False
            selection_task = "count"
        if selection_task in {"caption", "preference"}:
            if source.molecule_hash in forced_sets:
                fact_ids = forced_sets[source.molecule_hash]
                if (
                    not fact_ids
                    or len(set(fact_ids)) != len(fact_ids)
                    or not set(fact_ids).issubset(source.fact_targets)
                    or (selection_task == "preference" and len(fact_ids) != 1)
                ):
                    raise ValueError("forced fact set is incompatible with its task")
            else:
                candidate_ids = (
                    [
                        fact_id for fact_id in source.preference_fact_ids
                        if fact_registry.get(fact_id).group != "descriptor_proxy"
                    ]
                    if selection_task == "preference"
                    else [
                        fact_id
                        for fact_id, target in source.fact_targets.items()
                        if _caption_candidate(fact_id, target, fact_registry)
                    ]
                )
                ordered_facts = sorted(
                    candidate_ids,
                    key=lambda fact_id: _key(
                        f"fact:{fact_id}",
                        source.molecule_hash,
                        epoch,
                        fixed_data_seed,
                    ),
                )
                fact_limit = 1 if selection_task == "preference" else 3
                fact_ids = tuple(
                    ordered_facts[: min(fact_limit, len(ordered_facts))]
                )
            if selection_task == "preference" and native_preference_answers:
                fact = fact_registry.get(fact_ids[0])
                raw_target = source.fact_targets[fact_ids[0]]
                if fact.answer_type == "binary":
                    value = _binary_value(fact.answer_type, raw_target)
                    if value is None:
                        raise ValueError("native preference binary target is invalid")
                    target = "yes" if value else "no"
                else:
                    target = raw_target
                answer_type = fact.answer_type
            else:
                target = _render_fact_set(
                    source,
                    fact_ids,
                    fact_registry,
                    epoch=epoch,
                    fixed_data_seed=fixed_data_seed,
                    canonical_targets=canonical_targets,
                )
                answer_type = (
                    "preference" if selection_task == "preference" else "caption"
                )
        else:
            candidate_ids = _fact_candidates(
                source,
                fact_registry,
                selection_task,
                polarity,
            )
            fact_id = forced.get(source.molecule_hash)
            if fact_id is not None and fact_id not in candidate_ids:
                raise ValueError("forced fact is incompatible with its assigned task")
            if fact_id is None:
                fact_id = _choose(
                    candidate_ids,
                    _key("fact", source.molecule_hash, epoch, fixed_data_seed),
                )
            fact_ids = (fact_id,)
            fact = fact_registry.get(fact_id)
            if selection_task == "binary":
                value = _binary_value(fact.answer_type, source.fact_targets[fact_id])
                if value is None:
                    raise RuntimeError("binary fact selection produced no truth value")
                target = "yes" if value else "no"
                answer_type = "binary"
            else:
                target = source.fact_targets[fact_id]
                answer_type = fact.answer_type
        if not canonical_targets:
            target = _verbalize_target(
                answer_type,
                target,
                _key("verbalization", source.molecule_hash, epoch, fixed_data_seed),
            )
        template_task = selection_task
        if selection_task == "preference" and native_preference_answers:
            subtype = (
                "preference_binary"
                if answer_type == "binary"
                else "preference_count"
                if answer_type in {"count", "integer", "signed_integer"}
                else "preference_descriptor"
            )
            templates = template_registry.for_subtype(subtype)
        else:
            templates = template_registry.for_task(template_task)
        template_ids = [template.template_id for template in templates]
        template_id = _choose(
            template_ids,
            _key("template", source.molecule_hash, epoch, fixed_data_seed),
        )
        scheduled.append(
            ScheduledTask(
                molecule_hash=source.molecule_hash,
                scaffold_hash=source.scaffold_hash,
                token_reference=source.token_reference,
                assigned_task_type=assigned_task,
                effective_task_type=effective_task,
                template_id=template_id,
                fact_ids=fact_ids,
                target=target,
                answer_type=answer_type,
                preference_mask=preference_mask,
                provenance_hashes=dict(source.provenance_hashes),
                binary_polarity=polarity,
            )
        )
    return sorted(
        scheduled,
        key=lambda item: _key(
            "order", item.molecule_hash, epoch, fixed_data_seed
        ),
    )
