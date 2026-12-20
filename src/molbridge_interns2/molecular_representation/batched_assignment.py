from __future__ import annotations

import itertools
from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class BatchedAssignmentResult:
    target_to_slot: Tensor
    best_cost: Tensor
    second_best_cost: Tensor
    normalized_margin: Tensor


_LEXICOGRAPHIC_PERMUTATIONS = {
    target_count: torch.tensor(
        list(itertools.permutations(range(6), target_count)),
        dtype=torch.long,
    )
    for target_count in range(1, 7)
}


def solve_batched_top2_assignment(
    costs: Tensor,
    target_mask: Tensor,
) -> BatchedAssignmentResult:
    """Solve the fixed six-slot assignment problem without host synchronization.

    Candidate permutations are registered in lexicographic order. Stable sorting
    therefore reproduces the reference solver's path tie-break exactly.
    """

    if costs.ndim != 3 or tuple(costs.shape[1:]) != (6, 6):
        raise ValueError("assignment costs must have shape [B,6,6]")
    if target_mask.shape != (costs.shape[0], 6):
        raise ValueError("target mask must have shape [B,6]")
    if target_mask.dtype != torch.bool:
        raise TypeError("target mask must be boolean")
    target_counts = target_mask.sum(dim=-1)
    if bool((target_counts == 0).any()):
        raise ValueError("every assignment requires at least one target")

    with torch.no_grad():
        detached_costs = costs.detach().to(dtype=torch.float64)
        batch_size = costs.shape[0]
        target_to_slot = torch.full(
            (batch_size, 6), -1, dtype=torch.long, device=costs.device
        )
        best_cost = torch.empty(batch_size, dtype=torch.float64, device=costs.device)
        second_best_cost = torch.empty_like(best_cost)
        normalized_margin = torch.empty_like(best_cost)

        for target_count in range(1, 7):
            group = (target_counts == target_count).nonzero(as_tuple=False).flatten()
            if group.numel() == 0:
                continue
            group_mask = target_mask[group]
            target_positions = group_mask.nonzero(as_tuple=False)[:, 1].reshape(
                group.shape[0], target_count
            )
            selected = detached_costs[group].gather(
                dim=2,
                index=target_positions[:, None, :].expand(-1, 6, -1),
            )
            permutations = _LEXICOGRAPHIC_PERMUTATIONS[target_count].to(
                device=costs.device
            )
            target_axis = torch.arange(target_count, device=costs.device)
            pieces = selected[:, permutations, target_axis]
            accumulated = torch.zeros(
                (group.shape[0], permutations.shape[0]),
                dtype=torch.float64,
                device=costs.device,
            )
            for target_index in range(target_count):
                accumulated = accumulated + pieces[:, :, target_index]
            sorted_cost, sorted_index = torch.sort(
                accumulated, dim=1, stable=True
            )
            best_index = sorted_index[:, 0]
            best_path = permutations[best_index]
            target_to_slot[group[:, None], target_positions] = best_path
            current_best = sorted_cost[:, 0]
            current_second = sorted_cost[:, 1]
            denominator = torch.maximum(
                current_best.abs(), current_second.abs()
            ).clamp_min(1e-12)
            best_cost[group] = current_best
            second_best_cost[group] = current_second
            normalized_margin[group] = (
                current_second - current_best
            ) / denominator

    return BatchedAssignmentResult(
        target_to_slot=target_to_slot,
        best_cost=best_cost,
        second_best_cost=second_best_cost,
        normalized_margin=normalized_margin,
    )
