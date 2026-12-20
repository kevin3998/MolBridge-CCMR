"""Deterministic task-balanced record ordering for Stage 2 v7."""

from __future__ import annotations

import hashlib
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Mapping, Sequence

from torch.utils.data import Dataset

from .ddp_training import PlannedSample
from .hashing import canonical_json_sha256, is_sha256, sha256_file
from .targeted_facts import TARGETED_FACTS_TASK_RATIOS


BALANCED_BATCH_ORDER_STRATEGY = "balanced_task_interleaver_v1"
LEGACY_BATCH_ORDER_STRATEGY = "legacy_record_order"
SUPPORTED_BATCH_ORDER_STRATEGIES = frozenset(
    {LEGACY_BATCH_ORDER_STRATEGY, BALANCED_BATCH_ORDER_STRATEGY}
)
TASK_ORDER = tuple(TARGETED_FACTS_TASK_RATIOS)


def batch_order_source_sha256() -> str:
    return sha256_file(Path(__file__).resolve())


@dataclass(frozen=True)
class StructuredBatchOrder:
    indices: tuple[int, ...]
    task_multiset_sha256: str
    ordered_task_sha256: str
    strategy: str
    task_counts: Mapping[str, int]
    full_batch_task_counts: tuple[Mapping[str, int], ...]
    repair_applied: bool
    full_batch_violation_count_before: int


def _rank(candidate_id: str, epoch: int, task: str, molecule_hash: str) -> str:
    return hashlib.sha256(
        f"v7-batch\0{candidate_id}\0{epoch}\0{task}\0{molecule_hash}".encode()
    ).hexdigest()


def _validate_records(records: Sequence[Mapping]) -> Counter[str]:
    identities = [record.get("molecule_hash") for record in records]
    tasks = [record.get("assigned_task_type") for record in records]
    if (
        not records
        or len(set(identities)) != len(identities)
        or any(not is_sha256(value) for value in identities)
        or any(task not in TASK_ORDER for task in tasks)
    ):
        raise ValueError("v7 batch-order records are invalid")
    counts = Counter(str(task) for task in tasks)
    if set(counts) != set(TASK_ORDER):
        raise ValueError("v7 batch-order records do not cover every task")
    return counts


def structured_task_multiset_sha256(records: Sequence[Mapping]) -> str:
    """Hash complete task records independently of their training order."""

    _validate_records(records)
    return canonical_json_sha256(
        [
            dict(record)
            for record in sorted(
                records, key=lambda record: str(record["molecule_hash"])
            )
        ]
    )


def _prefix_deficit_tasks(
    counts: Mapping[str, int], total: int
) -> tuple[str, ...]:
    cursors = {task: 0 for task in TASK_ORDER}
    ordered = []
    for position in range(total):
        available = [
            task for task in TASK_ORDER if cursors[task] < counts[task]
        ]
        task = max(
            available,
            key=lambda value: (
                (position + 1) * counts[value] / total - cursors[value],
                -TASK_ORDER.index(value),
            ),
        )
        ordered.append(task)
        cursors[task] += 1
    if any(cursors[task] != counts[task] for task in TASK_ORDER):
        raise RuntimeError("v7 balanced task sequence lost records")
    return tuple(ordered)


def _full_batch_counts(
    ordered_tasks: Sequence[str], global_batch_size: int
) -> tuple[Mapping[str, int], ...]:
    return tuple(
        dict(Counter(ordered_tasks[start : start + global_batch_size]))
        for start in range(
            0,
            len(ordered_tasks) - global_batch_size + 1,
            global_batch_size,
        )
    )


def _batch_violations(
    allocations: Sequence[Mapping[str, int]],
    counts: Mapping[str, int],
    total: int,
    global_batch_size: int,
) -> tuple[int, ...]:
    return tuple(
        batch_index
        for batch_index, allocation in enumerate(allocations)
        if any(
            abs(
                Fraction(allocation.get(task, 0), 1)
                - Fraction(global_batch_size * counts[task], total)
            )
            > 1
            for task in TASK_ORDER
        )
    )


def _quota_bounds(
    *, count: int, total: int, global_batch_size: int
) -> tuple[int, int]:
    numerator = global_batch_size * count
    lower = max(0, -(-(numerator - total) // total))
    upper = (numerator + total) // total
    return lower, upper


def _interleave_batch(allocation: Mapping[str, int]) -> tuple[str, ...]:
    total = sum(allocation.values())
    cursors = {task: 0 for task in TASK_ORDER}
    ordered = []
    for position in range(total):
        available = [
            task
            for task in TASK_ORDER
            if cursors[task] < allocation.get(task, 0)
        ]
        task = max(
            available,
            key=lambda value: (
                Fraction((position + 1) * allocation[value], total)
                - cursors[value],
                -TASK_ORDER.index(value),
            ),
        )
        ordered.append(task)
        cursors[task] += 1
    return tuple(ordered)


def _batch_aware_tasks(
    counts: Mapping[str, int], total: int, global_batch_size: int
) -> tuple[str, ...]:
    """Meet the frozen per-full-batch tolerance while preserving exact quotas."""

    full_batches = total // global_batch_size
    committed = {task: 0 for task in TASK_ORDER}
    ordered = []
    bounds = {
        task: _quota_bounds(
            count=counts[task],
            total=total,
            global_batch_size=global_batch_size,
        )
        for task in TASK_ORDER
    }
    for batch_index in range(full_batches):
        allocation = {task: bounds[task][0] for task in TASK_ORDER}
        slots = global_batch_size - sum(allocation.values())
        if slots < 0:
            raise RuntimeError("v7 balanced batch lower bounds exceed batch size")
        target_position = (batch_index + 1) * global_batch_size
        for _ in range(slots):
            available = [
                task
                for task in TASK_ORDER
                if allocation[task] < bounds[task][1]
                and committed[task] + allocation[task] < counts[task]
            ]
            if not available:
                raise RuntimeError("v7 balanced batch has no quota-safe task")
            task = max(
                available,
                key=lambda value: (
                    Fraction(target_position * counts[value], total)
                    - committed[value]
                    - allocation[value],
                    -TASK_ORDER.index(value),
                ),
            )
            allocation[task] += 1
        ordered.extend(_interleave_batch(allocation))
        for task in TASK_ORDER:
            committed[task] += allocation[task]
    remaining = {
        task: counts[task] - committed[task] for task in TASK_ORDER
    }
    if any(value < 0 for value in remaining.values()):
        raise RuntimeError("v7 balanced full batches exceeded a task quota")
    tail_count = total - len(ordered)
    if sum(remaining.values()) != tail_count:
        raise RuntimeError("v7 balanced tail quota differs")
    if tail_count:
        ordered.extend(_prefix_deficit_tasks(remaining, tail_count))
    return tuple(ordered)


def build_structured_batch_order(
    records: Sequence[Mapping],
    *,
    candidate_id: str,
    epoch: int,
    strategy: str,
    global_batch_size: int = 128,
) -> StructuredBatchOrder:
    """Return a content-preserving legacy or task-balanced record order."""

    if (
        not candidate_id
        or epoch < 0
        or strategy not in SUPPORTED_BATCH_ORDER_STRATEGIES
        or global_batch_size <= 0
    ):
        raise ValueError("v7 batch-order configuration is invalid")
    counts = _validate_records(records)
    task_multiset_sha256 = structured_task_multiset_sha256(records)
    if strategy == LEGACY_BATCH_ORDER_STRATEGY:
        indices = tuple(range(len(records)))
        repair_applied = False
        violation_count_before = 0
    else:
        per_task = {
            task: sorted(
                (
                    index
                    for index, record in enumerate(records)
                    if record["assigned_task_type"] == task
                ),
                key=lambda index: _rank(
                    candidate_id,
                    epoch,
                    task,
                    str(records[index]["molecule_hash"]),
                ),
            )
            for task in TASK_ORDER
        }
        total = len(records)
        original_tasks = _prefix_deficit_tasks(counts, total)
        original_allocations = _full_batch_counts(
            original_tasks, global_batch_size
        )
        violations = _batch_violations(
            original_allocations,
            counts,
            total,
            global_batch_size,
        )
        repair_applied = bool(violations)
        violation_count_before = len(violations)
        ordered_tasks = (
            _batch_aware_tasks(counts, total, global_batch_size)
            if repair_applied
            else original_tasks
        )
        cursors = {task: 0 for task in TASK_ORDER}
        ordered = []
        for task in ordered_tasks:
            ordered.append(per_task[task][cursors[task]])
            cursors[task] += 1
        if (
            len(ordered) != total
            or len(set(ordered)) != total
            or any(cursors[task] != counts[task] for task in TASK_ORDER)
        ):
            raise RuntimeError("v7 balanced order lost or duplicated records")
        repaired_allocations = _full_batch_counts(
            ordered_tasks, global_batch_size
        )
        if _batch_violations(
            repaired_allocations,
            counts,
            total,
            global_batch_size,
        ):
            raise RuntimeError("v7 balanced full batch exceeds quota tolerance")
        indices = tuple(ordered)
    ordered_task_sha256 = canonical_json_sha256(
        [
            (
                str(records[index]["molecule_hash"]),
                str(records[index]["assigned_task_type"]),
            )
            for index in indices
        ]
    )
    full_batch_task_counts = tuple(
        dict(
            Counter(
                str(records[index]["assigned_task_type"])
                for index in indices[start : start + global_batch_size]
            )
        )
        for start in range(0, len(indices) - global_batch_size + 1, global_batch_size)
    )
    return StructuredBatchOrder(
        indices=indices,
        task_multiset_sha256=task_multiset_sha256,
        ordered_task_sha256=ordered_task_sha256,
        strategy=strategy,
        task_counts={task: counts[task] for task in TASK_ORDER},
        full_batch_task_counts=full_batch_task_counts,
        repair_applied=repair_applied,
        full_batch_violation_count_before=violation_count_before,
    )


class ReindexedStage2Dataset(Dataset):
    """A zero-copy dataset view whose indices follow a frozen batch order."""

    def __init__(self, dataset, indices: Sequence[int]) -> None:
        normalized = tuple(int(index) for index in indices)
        if (
            len(normalized) != len(dataset)
            or set(normalized) != set(range(len(dataset)))
        ):
            raise ValueError("v7 dataset view indices are not a permutation")
        self.dataset = dataset
        self.indices = normalized
        self.records = tuple(dataset.records[index] for index in normalized)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item):
        if isinstance(item, PlannedSample):
            mapped = PlannedSample(
                self.indices[item.dataset_index],
                item.sample_weight,
            )
            return self.dataset[mapped]
        return self.dataset[self.indices[int(item)]]
