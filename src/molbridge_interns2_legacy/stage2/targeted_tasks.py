"""Balanced deterministic scheduling for targeted-facts Stage 2."""

from __future__ import annotations

import bisect
import hashlib
from collections import Counter
from dataclasses import dataclass
from typing import Mapping, Sequence

from .facts import FactRegistry
from .hashing import canonical_json_sha256
from .schemas import FIXED_DATA_SEED
from .targeted_facts import TARGETED_FACTS_TASK_RATIOS
from .tasks import (
    MoleculeTaskSource,
    ScheduledTask,
    _fact_candidates,
    assign_task_types,
    schedule_epoch_tasks,
    task_quotas,
)
from .templates import TemplateRegistry


COUNT_BINS = ("0", "1", "2-3", "4-7", "8-15", "16+")
NUMERIC_SERIALIZATION_SHA256 = canonical_json_sha256(
    {
        "ordinary_count": "decimal_nonnegative_integer",
        "total_formal_charge": "decimal_signed_integer",
        "molecular_weight": 3,
        "tpsa": 2,
        "mol_log_p": 5,
        "fraction_csp3": 6,
        "h_bond_donor_count": "decimal_integer",
        "h_bond_acceptor_count": "decimal_integer",
    }
)
SCHEDULING_ALGORITHM_SHA256 = canonical_json_sha256(
    {
        "version": "targeted_facts_balanced_scheduler_v1",
        "task_assignment": "sha256_largest_remainder",
        "count": "greedy_fact_then_available_bin_deficit",
        "descriptor": "greedy_fact_then_training_quintile_deficit",
        "binary": "deterministic_balanced_polarity",
    }
)


@dataclass(frozen=True)
class TargetedTaskPlan:
    tasks: tuple[ScheduledTask, ...]
    task_quotas: Mapping[str, int]
    task_counts: Mapping[str, int]
    count_fact_counts: Mapping[str, int]
    count_bin_counts: Mapping[str, int]
    descriptor_fact_counts: Mapping[str, int]
    descriptor_quantile_counts: Mapping[str, int]
    numeric_serialization_sha256: str = NUMERIC_SERIALIZATION_SHA256
    scheduling_algorithm_sha256: str = SCHEDULING_ALGORITHM_SHA256


def _key(domain: str, molecule_hash: str, epoch: int, seed: int) -> str:
    return hashlib.sha256(
        f"{domain}\0{molecule_hash}\0{epoch}\0{seed}".encode("utf-8")
    ).hexdigest()


def count_value_bin(value: int | str) -> str:
    try:
        parsed = int(value)
    except (TypeError, ValueError) as error:
        raise ValueError("count bin requires a decimal integer") from error
    if parsed < 0:
        raise ValueError("ordinary count bin requires a nonnegative value")
    if parsed == 0:
        return "0"
    if parsed == 1:
        return "1"
    if parsed <= 3:
        return "2-3"
    if parsed <= 7:
        return "4-7"
    if parsed <= 15:
        return "8-15"
    return "16+"


def _choose_by_deficit(
    candidates: Sequence[tuple[str, str]],
    *,
    primary: Counter[str],
    secondary: Counter[tuple[str, str]],
    tie_key: str,
) -> tuple[str, str]:
    if not candidates:
        raise ValueError("balanced task has no eligible facts")
    return min(
        candidates,
        key=lambda item: (
            primary[item[0]],
            secondary[item],
            hashlib.sha256(f"{tie_key}\0{item[0]}\0{item[1]}".encode()).hexdigest(),
        ),
    )


def _descriptor_boundaries(
    sources: Sequence[MoleculeTaskSource],
    fact_ids: Sequence[str],
) -> dict[str, tuple[float, ...]]:
    boundaries: dict[str, tuple[float, ...]] = {}
    for fact_id in fact_ids:
        values = sorted(float(source.fact_targets[fact_id]) for source in sources if fact_id in source.fact_targets)
        if not values:
            raise ValueError(f"descriptor {fact_id} has no training values")
        boundaries[fact_id] = tuple(
            values[min(len(values) - 1, (len(values) * quantile) // 5)]
            for quantile in range(1, 5)
        )
    return boundaries


def schedule_targeted_epoch_tasks(
    sources: Sequence[MoleculeTaskSource],
    *,
    epoch: int,
    fact_registry: FactRegistry,
    template_registry: TemplateRegistry,
    fixed_data_seed: int = FIXED_DATA_SEED,
    balance_numeric_bins: bool = True,
) -> TargetedTaskPlan:
    assigned = assign_task_types(
        sources,
        epoch=epoch,
        fixed_data_seed=fixed_data_seed,
        task_ratios=TARGETED_FACTS_TASK_RATIOS,
    )
    forced: dict[str, str] = {}
    count_primary: Counter[str] = Counter()
    count_secondary: Counter[tuple[str, str]] = Counter()
    count_sources = sorted(
        (source for source in sources if assigned[source.molecule_hash] == "count"),
        key=lambda source: _key("count-balance", source.molecule_hash, epoch, fixed_data_seed),
    )
    for source in count_sources:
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
    descriptor_sources = sorted(
        (source for source in sources if assigned[source.molecule_hash] == "descriptor"),
        key=lambda source: _key("descriptor-balance", source.molecule_hash, epoch, fixed_data_seed),
    )
    for source in descriptor_sources:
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
            canonical_targets=True,
        )
    )
    counts = Counter(task.assigned_task_type for task in tasks)
    expected = task_quotas(len(sources), TARGETED_FACTS_TASK_RATIOS)
    if dict(counts) != expected:
        raise RuntimeError("targeted-facts scheduler did not achieve exact task quotas")
    return TargetedTaskPlan(
        tasks=tasks,
        task_quotas=expected,
        task_counts={task: counts[task] for task in TARGETED_FACTS_TASK_RATIOS},
        count_fact_counts=dict(sorted(count_primary.items())),
        count_bin_counts={f"{fact}:{bucket}": count for (fact, bucket), count in sorted(count_secondary.items())},
        descriptor_fact_counts=dict(sorted(descriptor_primary.items())),
        descriptor_quantile_counts={f"{fact}:q{bucket}": count for (fact, bucket), count in sorted(descriptor_secondary.items())},
    )
