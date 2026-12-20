from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping

import torch
import torch.distributed as dist

from .stage1b_training import _autocast


VALIDATION_LOSS_GROUPS = (
    "atom",
    "bond",
    "descriptor",
    "fingerprint",
    "graph_preference",
    "explicit_motif",
    "slot_matching",
    "slot_contrastive",
    "motif_aggregate",
)


@dataclass(frozen=True)
class CanonicalValidationBatch:
    batch_id: int
    start: int
    stop: int
    sample_count: int


@dataclass(frozen=True)
class ValidationBatchContribution:
    batch_id: int
    sample_count: int
    weighted_loss_sums: Mapping[str, float]
    preference_correct: int
    preference_total: int


def canonical_validation_batch_plan(
    *,
    sample_count: int,
    batch_size: int,
    world_size: int,
    rank: int,
) -> tuple[CanonicalValidationBatch, ...]:
    if sample_count <= 0 or batch_size <= 0:
        raise ValueError("validation sample count and batch size must be positive")
    if world_size <= 0 or not 0 <= rank < world_size:
        raise ValueError("invalid validation rank/world size")
    batch_count = math.ceil(sample_count / batch_size)
    values = []
    for batch_id in range(batch_count):
        if batch_id % world_size != rank:
            continue
        start = batch_id * batch_size
        stop = min(start + batch_size, sample_count)
        values.append(
            CanonicalValidationBatch(
                batch_id=batch_id,
                start=start,
                stop=stop,
                sample_count=stop - start,
            )
        )
    return tuple(values)


def aggregate_validation_contributions(
    contributions: list[ValidationBatchContribution],
) -> dict[str, float]:
    if not contributions:
        raise RuntimeError("validation produced no batch contributions")
    ordered = sorted(contributions, key=lambda item: item.batch_id)
    ids = [item.batch_id for item in ordered]
    if len(ids) != len(set(ids)):
        raise ValueError("validation batch IDs must be unique")
    if ids != list(range(len(ids))):
        raise ValueError("validation batch IDs must be contiguous from zero")
    sample_count = sum(item.sample_count for item in ordered)
    if sample_count <= 0:
        raise RuntimeError("validation sample count is zero")
    sums = {name: 0.0 for name in VALIDATION_LOSS_GROUPS}
    preference_correct = 0
    preference_total = 0
    for item in ordered:
        if set(item.weighted_loss_sums) != set(VALIDATION_LOSS_GROUPS):
            raise ValueError("validation contribution loss groups differ")
        for name in VALIDATION_LOSS_GROUPS:
            sums[name] += float(item.weighted_loss_sums[name])
        preference_correct += int(item.preference_correct)
        preference_total += int(item.preference_total)
    metrics = {name: value / sample_count for name, value in sums.items()}
    metrics["preference_accuracy"] = preference_correct / max(preference_total, 1)
    metrics["sample_count"] = float(sample_count)
    metrics["batch_count"] = float(len(ordered))
    return metrics


@torch.no_grad()
def evaluate_stage1b_v2_distributed(
    model,
    dataset,
    collator,
    *,
    device: torch.device,
    precision: str,
    batch_size: int,
    rank: int,
    world_size: int,
    max_batches: int | None = None,
) -> dict[str, float] | None:
    """Evaluate canonical batches in parallel without changing their boundaries."""

    if hasattr(collator, "set_target_window_epoch"):
        collator.set_target_window_epoch(0)
    model.eval()
    plan = canonical_validation_batch_plan(
        sample_count=len(dataset),
        batch_size=batch_size,
        world_size=world_size,
        rank=rank,
    )
    contributions = []
    for item in plan:
        if max_batches is not None and item.batch_id >= max_batches:
            continue
        records = [dataset[index] for index in range(item.start, item.stop)]
        batch = collator(records).to(device)
        with _autocast(device, precision):
            output = model(batch)
        weighted = {
            name: float(output.losses[name].detach().float().item())
            * item.sample_count
            for name in VALIDATION_LOSS_GROUPS
        }
        preference_correct = 0
        preference_total = 0
        if output.corrupted_auxiliary is not None:
            correct = output.auxiliary["preference_score"][batch.corruption_indices]
            corrupted = output.corrupted_auxiliary["preference_score"]
            preference_correct = int((correct > corrupted).sum().item())
            preference_total = int(correct.numel())
        contributions.append(
            ValidationBatchContribution(
                batch_id=item.batch_id,
                sample_count=item.sample_count,
                weighted_loss_sums=weighted,
                preference_correct=preference_correct,
                preference_total=preference_total,
            )
        )
    if world_size == 1:
        return aggregate_validation_contributions(contributions)
    gathered = [None for _ in range(world_size)] if rank == 0 else None
    dist.gather_object(contributions, gathered, dst=0)
    if rank != 0:
        return None
    flattened = [item for rank_items in gathered for item in rank_items]
    return aggregate_validation_contributions(flattened)
