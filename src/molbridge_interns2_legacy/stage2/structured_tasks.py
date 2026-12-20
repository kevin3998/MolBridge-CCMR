"""Deterministic v6 scheduling for qualitative captions and balanced numerics."""

from __future__ import annotations

import bisect
import hashlib
from collections import Counter
from dataclasses import dataclass
from typing import Mapping, Sequence

from .facts import FactRegistry
from .hashing import canonical_json_sha256
from .schemas import FIXED_DATA_SEED, STRUCTURED_FACTS_CAPTION_REGISTRY_VERSION
from .targeted_facts import TARGETED_FACTS_TASK_RATIOS
from .targeted_tasks import (
    COUNT_BINS,
    NUMERIC_SERIALIZATION_SHA256,
    _choose_by_deficit,
    _descriptor_boundaries,
    count_value_bin,
)
from .tasks import (
    MoleculeTaskSource,
    ScheduledTask,
    _binary_value,
    _fact_candidates,
    schedule_epoch_tasks,
    task_quotas,
)
from .templates import TemplateRegistry


CAPTION_GROUPS = frozenset(
    {"ring_topology", "functional_group", "local_environment"}
)
CAPTION_PATTERNS = ("2_present_1_absent", "1_present_2_absent")
STRUCTURED_SCHEDULING_ALGORITHM_SHA256 = canonical_json_sha256(
    {
        "version": "structured_facts_balanced_scheduler_v1",
        "task_assignment": "caption_eligible_then_sha256_largest_remainder",
        "caption": "three_binary_greedy_fact_polarity_deficit",
        "caption_patterns": CAPTION_PATTERNS,
        "count": "greedy_fact_then_available_bin_deficit",
        "descriptor": "greedy_fact_then_training_quintile_deficit",
        "binary": "deterministic_balanced_polarity",
    }
)


@dataclass(frozen=True)
class StructuredTaskPlan:
    tasks: tuple[ScheduledTask, ...]
    task_quotas: Mapping[str, int]
    task_counts: Mapping[str, int]
    count_fact_counts: Mapping[str, int]
    count_bin_counts: Mapping[str, int]
    descriptor_fact_counts: Mapping[str, int]
    descriptor_quantile_counts: Mapping[str, int]
    caption_pattern_counts: Mapping[str, int]
    caption_fact_polarity_counts: Mapping[str, int]
    caption_excluded_facts: Mapping[str, str]
    caption_registry_sha256: str
    numeric_serialization_sha256: str = NUMERIC_SERIALIZATION_SHA256
    scheduling_algorithm_sha256: str = STRUCTURED_SCHEDULING_ALGORITHM_SHA256


def _key(domain: str, molecule_hash: str, epoch: int, seed: int) -> str:
    return hashlib.sha256(
        f"{domain}\0{molecule_hash}\0{epoch}\0{seed}".encode("utf-8")
    ).hexdigest()


def qualitative_caption_fact_ids(registry: FactRegistry) -> tuple[str, ...]:
    fact_ids = tuple(
        fact.fact_id
        for fact in registry
        if fact.answer_type == "binary" and fact.group in CAPTION_GROUPS
    )
    if len(fact_ids) != 34 or len(set(fact_ids)) != 34:
        raise ValueError("qualitative caption registry must contain exactly 34 facts")
    return fact_ids


def qualitative_caption_registry_sha256(registry: FactRegistry) -> str:
    return canonical_json_sha256(
        {
            "version": STRUCTURED_FACTS_CAPTION_REGISTRY_VERSION,
            "facts": [
                {
                    "fact_id": fact_id,
                    "group": registry.get(fact_id).group,
                    "answer_type": registry.get(fact_id).answer_type,
                }
                for fact_id in qualitative_caption_fact_ids(registry)
            ],
        }
    )


def _caption_candidates(
    source: MoleculeTaskSource,
    allowed: frozenset[str],
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    positive = []
    negative = []
    for fact_id in allowed:
        if fact_id not in source.fact_targets:
            continue
        value = _binary_value("binary", source.fact_targets[fact_id])
        if value is True:
            positive.append(fact_id)
        elif value is False:
            negative.append(fact_id)
        else:
            raise ValueError("qualitative caption target is not binary")
    return tuple(sorted(positive)), tuple(sorted(negative))


def _select_caption_sources(
    sources: Sequence[MoleculeTaskSource],
    *,
    caption_quota: int,
    allowed: frozenset[str],
    epoch: int,
    seed: int,
) -> tuple[dict[str, str], dict[str, tuple[tuple[str, ...], tuple[str, ...]]]]:
    first_quota = (caption_quota + 1) // 2
    second_quota = caption_quota // 2
    candidates = {
        source.molecule_hash: _caption_candidates(source, allowed)
        for source in sources
    }
    first_only = []
    second_only = []
    flexible = []
    for source in sources:
        positive, negative = candidates[source.molecule_hash]
        supports_first = len(positive) >= 2 and len(negative) >= 1
        supports_second = len(positive) >= 1 and len(negative) >= 2
        if supports_first and supports_second:
            flexible.append(source)
        elif supports_first:
            first_only.append(source)
        elif supports_second:
            second_only.append(source)
    rank = lambda label, values: sorted(
        values,
        key=lambda source: _key(label, source.molecule_hash, epoch, seed),
    )
    selected_first = rank("caption-source:first", first_only)[:first_quota]
    selected_second = rank("caption-source:second", second_only)[:second_quota]
    need_first = first_quota - len(selected_first)
    need_second = second_quota - len(selected_second)
    ordered_flexible = rank("caption-source:flexible", flexible)
    if need_first < 0 or need_second < 0 or need_first + need_second > len(ordered_flexible):
        raise ValueError("caption quota cannot satisfy the frozen polarity patterns")
    selected_first.extend(ordered_flexible[:need_first])
    selected_second.extend(ordered_flexible[need_first : need_first + need_second])
    if len(selected_first) != first_quota or len(selected_second) != second_quota:
        raise ValueError("caption quota cannot satisfy the frozen polarity patterns")
    patterns = {
        source.molecule_hash: CAPTION_PATTERNS[0] for source in selected_first
    }
    patterns.update(
        {source.molecule_hash: CAPTION_PATTERNS[1] for source in selected_second}
    )
    if len(patterns) != caption_quota:
        raise ValueError("caption quota contains duplicate molecule identities")
    return patterns, candidates


def _assign_task_types(
    sources: Sequence[MoleculeTaskSource],
    *,
    quotas: Mapping[str, int],
    caption_patterns: Mapping[str, str],
    epoch: int,
    seed: int,
) -> dict[str, str]:
    assigned = {identity: "caption" for identity in caption_patterns}
    remaining = sorted(
        (source for source in sources if source.molecule_hash not in assigned),
        key=lambda source: _key("task", source.molecule_hash, epoch, seed),
    )
    cursor = 0
    for task_type in TARGETED_FACTS_TASK_RATIOS:
        if task_type == "caption":
            continue
        count = quotas[task_type]
        for source in remaining[cursor : cursor + count]:
            assigned[source.molecule_hash] = task_type
        cursor += count
    if cursor != len(remaining) or len(assigned) != len(sources):
        raise RuntimeError("structured task assignment did not consume the exact quotas")
    return assigned


def _choose_caption_fact(
    candidates: Sequence[str],
    *,
    polarity: str,
    molecule_hash: str,
    epoch: int,
    seed: int,
    used: set[str],
    fact_counts: Counter[str],
    polarity_counts: Counter[tuple[str, str]],
) -> str:
    available = [fact_id for fact_id in candidates if fact_id not in used]
    if not available:
        raise ValueError("caption quota cannot supply three unique qualitative facts")
    return min(
        available,
        key=lambda fact_id: (
            fact_counts[fact_id],
            polarity_counts[(fact_id, polarity)],
            hashlib.sha256(
                f"caption-fact\0{molecule_hash}\0{epoch}\0{seed}\0{polarity}\0{fact_id}".encode()
            ).hexdigest(),
        ),
    )


def _assign_caption_fact_sets(
    sources_by_hash: Mapping[str, MoleculeTaskSource],
    *,
    patterns: Mapping[str, str],
    candidates: Mapping[str, tuple[tuple[str, ...], tuple[str, ...]]],
    epoch: int,
    seed: int,
) -> tuple[dict[str, tuple[str, ...]], Counter[tuple[str, str]], set[str]]:
    fact_counts: Counter[str] = Counter()
    polarity_counts: Counter[tuple[str, str]] = Counter()
    selected: dict[str, tuple[str, ...]] = {}
    ordered = sorted(
        patterns,
        key=lambda identity: _key("caption-fact-order", identity, epoch, seed),
    )
    for identity in ordered:
        positive, negative = candidates[identity]
        desired = (
            ("present", "absent", "present")
            if patterns[identity] == CAPTION_PATTERNS[0]
            else ("absent", "present", "absent")
        )
        used: set[str] = set()
        fact_ids = []
        for polarity in desired:
            fact_id = _choose_caption_fact(
                positive if polarity == "present" else negative,
                polarity=polarity,
                molecule_hash=identity,
                epoch=epoch,
                seed=seed,
                used=used,
                fact_counts=fact_counts,
                polarity_counts=polarity_counts,
            )
            used.add(fact_id)
            fact_ids.append(fact_id)
            fact_counts[fact_id] += 1
            polarity_counts[(fact_id, polarity)] += 1
        selected[identity] = tuple(fact_ids)
    one_sided = {
        fact_id
        for fact_id in fact_counts
        if not (
            polarity_counts[(fact_id, "present")] > 0
            and polarity_counts[(fact_id, "absent")] > 0
        )
    }
    return selected, polarity_counts, one_sided


def _caption_plan(
    sources: Sequence[MoleculeTaskSource],
    *,
    caption_quota: int,
    registry: FactRegistry,
    epoch: int,
    seed: int,
) -> tuple[
    dict[str, str],
    dict[str, tuple[str, ...]],
    Counter[tuple[str, str]],
    dict[str, str],
]:
    allowed = set(qualitative_caption_fact_ids(registry))
    excluded: dict[str, str] = {}
    sources_by_hash = {source.molecule_hash: source for source in sources}
    while allowed:
        patterns, candidates = _select_caption_sources(
            sources,
            caption_quota=caption_quota,
            allowed=frozenset(allowed),
            epoch=epoch,
            seed=seed,
        )
        fact_sets, polarity_counts, one_sided = _assign_caption_fact_sets(
            sources_by_hash,
            patterns=patterns,
            candidates=candidates,
            epoch=epoch,
            seed=seed,
        )
        if not one_sided:
            return patterns, fact_sets, polarity_counts, excluded
        for fact_id in sorted(one_sided):
            excluded[fact_id] = "missing_bidirectional_coverage_after_assignment"
            allowed.remove(fact_id)
    raise ValueError("caption quota cannot be met after polarity exclusions")


def schedule_structured_epoch_tasks(
    sources: Sequence[MoleculeTaskSource],
    *,
    epoch: int,
    fact_registry: FactRegistry,
    template_registry: TemplateRegistry,
    fixed_data_seed: int = FIXED_DATA_SEED,
    balance_numeric_bins: bool = True,
) -> StructuredTaskPlan:
    quotas = task_quotas(len(sources), TARGETED_FACTS_TASK_RATIOS)
    patterns, caption_fact_sets, caption_polarity, excluded = _caption_plan(
        sources,
        caption_quota=quotas["caption"],
        registry=fact_registry,
        epoch=epoch,
        seed=fixed_data_seed,
    )
    assigned = _assign_task_types(
        sources,
        quotas=quotas,
        caption_patterns=patterns,
        epoch=epoch,
        seed=fixed_data_seed,
    )
    forced: dict[str, str] = {}
    count_primary: Counter[str] = Counter()
    count_secondary: Counter[tuple[str, str]] = Counter()
    for source in sorted(
        (source for source in sources if assigned[source.molecule_hash] == "count"),
        key=lambda source: _key("count-balance", source.molecule_hash, epoch, fixed_data_seed),
    ):
        candidates = []
        for fact_id in _fact_candidates(source, fact_registry, "count", None):
            value = int(source.fact_targets[fact_id])
            bucket = "signed" if value < 0 else count_value_bin(value)
            candidates.append((fact_id, bucket if balance_numeric_bins else "natural"))
        fact_id, bucket = _choose_by_deficit(
            candidates,
            primary=count_primary,
            secondary=count_secondary,
            tie_key=_key("count-fact", source.molecule_hash, epoch, fixed_data_seed),
        )
        forced[source.molecule_hash] = fact_id
        count_primary[fact_id] += 1
        count_secondary[(fact_id, bucket)] += 1

    descriptor_ids = tuple(
        fact_id
        for fact_id in fact_registry.fact_ids
        if fact_registry.get(fact_id).group == "descriptor_proxy"
    )
    boundaries = _descriptor_boundaries(sources, descriptor_ids)
    descriptor_primary: Counter[str] = Counter()
    descriptor_secondary: Counter[tuple[str, str]] = Counter()
    for source in sorted(
        (source for source in sources if assigned[source.molecule_hash] == "descriptor"),
        key=lambda source: _key("descriptor-balance", source.molecule_hash, epoch, fixed_data_seed),
    ):
        candidates = []
        for fact_id in descriptor_ids:
            if fact_id not in source.fact_targets:
                continue
            quantile = bisect.bisect_right(
                boundaries[fact_id], float(source.fact_targets[fact_id])
            )
            candidates.append((fact_id, str(quantile if balance_numeric_bins else "natural")))
        fact_id, bucket = _choose_by_deficit(
            candidates,
            primary=descriptor_primary,
            secondary=descriptor_secondary,
            tie_key=_key("descriptor-fact", source.molecule_hash, epoch, fixed_data_seed),
        )
        forced[source.molecule_hash] = fact_id
        descriptor_primary[fact_id] += 1
        descriptor_secondary[(fact_id, bucket)] += 1

    tasks = tuple(
        schedule_epoch_tasks(
            sources,
            epoch=epoch,
            fact_registry=fact_registry,
            template_registry=template_registry,
            fixed_data_seed=fixed_data_seed,
            task_ratios=TARGETED_FACTS_TASK_RATIOS,
            forced_fact_ids=forced,
            assigned_task_types=assigned,
            forced_fact_sets=caption_fact_sets,
            native_preference_answers=True,
            canonical_targets=True,
        )
    )
    counts = Counter(task.assigned_task_type for task in tasks)
    if dict(counts) != quotas:
        raise RuntimeError("structured-facts scheduler did not achieve exact task quotas")
    pattern_counts = Counter(patterns.values())
    return StructuredTaskPlan(
        tasks=tasks,
        task_quotas=quotas,
        task_counts={task: counts[task] for task in TARGETED_FACTS_TASK_RATIOS},
        count_fact_counts=dict(sorted(count_primary.items())),
        count_bin_counts={
            f"{fact}:{bucket}": count
            for (fact, bucket), count in sorted(count_secondary.items())
        },
        descriptor_fact_counts=dict(sorted(descriptor_primary.items())),
        descriptor_quantile_counts={
            f"{fact}:q{bucket}": count
            for (fact, bucket), count in sorted(descriptor_secondary.items())
        },
        caption_pattern_counts=dict(pattern_counts),
        caption_fact_polarity_counts={
            f"{fact}:{polarity}": count
            for (fact, polarity), count in sorted(caption_polarity.items())
        },
        caption_excluded_facts=excluded,
        caption_registry_sha256=qualitative_caption_registry_sha256(fact_registry),
    )
