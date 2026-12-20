from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .hierarchy_schema import HierarchicalGraphBatch
from .stage1b_structure_targets import (
    ATOM_FEATURE_CARDINALITIES,
    BOND_FEATURE_CARDINALITIES,
)
from .stage1b_v2_motif_relations import MotifTargetWindow
from .stage1b_v2_batched_assignment import solve_batched_top2_assignment


@dataclass
class ExplicitMotifTargets:
    atom_histogram: Tensor
    bond_histogram: Tensor
    bond_histogram_mask: Tensor
    log_counts: Tensor
    motif_ptr: Tensor
    molecule_ids: tuple[str, ...]

    def to(self, device: Any) -> "ExplicitMotifTargets":
        self.atom_histogram = self.atom_histogram.to(device)
        self.bond_histogram = self.bond_histogram.to(device)
        self.bond_histogram_mask = self.bond_histogram_mask.to(device)
        self.log_counts = self.log_counts.to(device)
        self.motif_ptr = self.motif_ptr.to(device)
        return self


@dataclass(frozen=True)
class BitmaskAssignmentResult:
    target_to_slot: Tensor
    best_cost: float
    second_best_cost: float
    normalized_margin: float


@dataclass
class PackedSlotAssignment:
    target_motif_index: Tensor
    target_ptr: Tensor
    target_to_slot: Tensor
    best_cost: Tensor
    second_best_cost: Tensor
    normalized_margin: Tensor

    def to(self, device: Any) -> "PackedSlotAssignment":
        self.target_motif_index = self.target_motif_index.to(device)
        self.target_ptr = self.target_ptr.to(device)
        self.target_to_slot = self.target_to_slot.to(device)
        self.best_cost = self.best_cost.to(device)
        self.second_best_cost = self.second_best_cost.to(device)
        self.normalized_margin = self.normalized_margin.to(device)
        return self


def _categorical_histogram(values: Tensor, cardinalities: tuple[int, ...]) -> Tensor:
    histograms = []
    for field, cardinality in enumerate(cardinalities):
        counts = torch.bincount(values[:, field], minlength=cardinality).float()
        histograms.append(counts / counts.sum().clamp_min(1))
    return torch.cat(histograms)


def _unique_undirected_edges(
    hierarchy: HierarchicalGraphBatch,
) -> dict[tuple[int, int], Tensor]:
    edges: dict[tuple[int, int], Tensor] = {}
    for edge_position, (left, right) in enumerate(
        hierarchy.graphs.edge_index.detach().cpu().t().tolist()
    ):
        if left == right:
            continue
        key = (min(left, right), max(left, right))
        attributes = hierarchy.graphs.edge_attr[edge_position]
        if key in edges and not torch.equal(edges[key], attributes):
            raise ValueError("opposite directed edges have inconsistent features")
        edges[key] = attributes
    return edges


def build_explicit_motif_targets(
    hierarchy: HierarchicalGraphBatch,
) -> ExplicitMotifTargets:
    """Build local structure facts without reading rule-source labels."""

    device = hierarchy.graphs.x.device
    membership = hierarchy.motif_atom_index.detach().cpu().tolist()
    member_ptr = hierarchy.motif_atom_ptr.detach().cpu().tolist()
    edges = _unique_undirected_edges(hierarchy)
    atom_histograms = []
    bond_histograms = []
    bond_masks = []
    counts = []
    for motif_index in range(len(member_ptr) - 1):
        atoms = set(membership[member_ptr[motif_index] : member_ptr[motif_index + 1]])
        if not atoms:
            raise ValueError("explicit motifs cannot be empty")
        atom_indices = torch.tensor(sorted(atoms), dtype=torch.long, device=device)
        atom_histograms.append(
            _categorical_histogram(
                hierarchy.graphs.x[atom_indices], ATOM_FEATURE_CARDINALITIES
            )
        )
        internal = []
        boundary_count = 0
        for (left, right), attributes in edges.items():
            left_inside = left in atoms
            right_inside = right in atoms
            if left_inside and right_inside:
                internal.append(attributes)
            elif left_inside != right_inside:
                boundary_count += 1
        if internal:
            internal_attributes = torch.stack(internal)
            bond_histograms.append(
                _categorical_histogram(
                    internal_attributes, BOND_FEATURE_CARDINALITIES
                )
            )
            bond_masks.append(True)
        else:
            bond_histograms.append(
                torch.zeros(
                    sum(BOND_FEATURE_CARDINALITIES),
                    dtype=torch.float32,
                    device=device,
                )
            )
            bond_masks.append(False)
        counts.append((len(atoms), len(internal), boundary_count))
    return ExplicitMotifTargets(
        atom_histogram=torch.stack(atom_histograms),
        bond_histogram=torch.stack(bond_histograms),
        bond_histogram_mask=torch.tensor(bond_masks, dtype=torch.bool, device=device),
        log_counts=torch.log1p(
            torch.tensor(counts, dtype=torch.float32, device=device)
        ),
        motif_ptr=hierarchy.motif_ptr.clone(),
        molecule_ids=tuple(hierarchy.molecule_ids),
    )


class _PredictionHead(nn.Module):
    def __init__(self, hidden_dim: int, output_dim: int):
        super().__init__()
        self.layers = nn.Sequential(
            nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, output_dim)
        )

    def forward(self, values: Tensor) -> Tensor:
        return self.layers(values)


class _LocalMotifHead(nn.Module):
    def __init__(self, hidden_dim: int, teacher_dim: int, *, objectness: bool):
        super().__init__()
        self.atom = _PredictionHead(hidden_dim, sum(ATOM_FEATURE_CARDINALITIES))
        self.bond = _PredictionHead(hidden_dim, sum(BOND_FEATURE_CARDINALITIES))
        self.counts = _PredictionHead(hidden_dim, 3)
        self.teacher = _PredictionHead(hidden_dim, teacher_dim)
        self.objectness = _PredictionHead(hidden_dim, 1) if objectness else None

    def forward(self, values: Tensor, prefix: str) -> dict[str, Tensor]:
        output = {
            f"{prefix}_atom_logits": self.atom(values),
            f"{prefix}_bond_logits": self.bond(values),
            f"{prefix}_log_counts": self.counts(values),
            f"{prefix}_teacher_prediction": self.teacher(values),
        }
        if self.objectness is not None:
            output[f"{prefix}_objectness_logits"] = self.objectness(values).squeeze(-1)
        return output


class Stage1BV2AuxiliaryHeads(nn.Module):
    """Read local structure from local tokens and global tasks from final tokens."""

    def __init__(self, *, hidden_dim: int = 768, teacher_dim: int = 600):
        super().__init__()
        self.atom_head = _PredictionHead(hidden_dim, sum(ATOM_FEATURE_CARDINALITIES) + 1)
        self.bond_head = _PredictionHead(hidden_dim, sum(BOND_FEATURE_CARDINALITIES) + 1)
        self.motif_aggregate_head = _PredictionHead(hidden_dim, 17)
        self.descriptor_head = _PredictionHead(hidden_dim, 10)
        self.fingerprint_head = _PredictionHead(hidden_dim, 512)
        self.preference_head = _PredictionHead(hidden_dim, 1)
        self.slot_head = _LocalMotifHead(hidden_dim, teacher_dim, objectness=True)
        self.explicit_head = _LocalMotifHead(hidden_dim, teacher_dim, objectness=False)

    def forward(
        self,
        local_tokens: Tensor,
        final_tokens: Tensor,
        explicit_motif_memory: Tensor,
    ) -> dict[str, Tensor]:
        if local_tokens.ndim != 3 or local_tokens.shape[1] != 16:
            raise ValueError("local token tensor must have shape [B,16,H]")
        if final_tokens.shape != local_tokens.shape:
            raise ValueError("final and local token shapes differ")
        if explicit_motif_memory.ndim != 2 or (
            explicit_motif_memory.shape[-1] != local_tokens.shape[-1]
        ):
            raise ValueError("explicit motif memory must have shape [M,H]")

        atom = self.atom_head(local_tokens[:, :8].mean(dim=1))
        bond = self.bond_head(local_tokens[:, :14].mean(dim=1))
        aggregate = self.motif_aggregate_head(local_tokens[:, 8:14].mean(dim=1))
        final_summary = final_tokens.mean(dim=1)
        output = {
            "atom_logits": atom[:, :-1],
            "atom_count_prediction": atom[:, -1],
            "bond_logits": bond[:, :-1],
            "bond_count_prediction": bond[:, -1],
            "motif_presence_logits": aggregate[:, :3],
            "motif_count_prediction": aggregate[:, 3:6],
            "motif_coverage_prediction": aggregate[:, 6:9],
            "motif_size_logits": aggregate[:, 9:17],
            "descriptor_prediction": self.descriptor_head(
                local_tokens[:, 14:16].mean(dim=1)
            ),
            "fingerprint_logits": self.fingerprint_head(final_summary),
            "preference_score": self.preference_head(final_summary).squeeze(-1),
            "slot_embeddings": local_tokens[:, 8:14],
            "explicit_embeddings": explicit_motif_memory,
        }
        output.update(self.slot_head(local_tokens[:, 8:14], "slot"))
        output.update(self.explicit_head(explicit_motif_memory, "explicit"))
        return output


def solve_bitmask_assignment(cost: Tensor) -> BitmaskAssignmentResult:
    """Match every target to a distinct slot using a top-two bitmask DP."""

    if cost.ndim != 2:
        raise ValueError("assignment cost must have shape [slots,targets]")
    slot_count, target_count = cost.shape
    if target_count <= 0 or target_count > slot_count:
        raise ValueError("assignment requires 1 <= targets <= slots")
    values = cost.detach().cpu().double()
    # Each state retains the two lowest distinct paths so the assignment margin
    # is available without a second solver or a deletion-dependent rematch.
    states: dict[int, list[tuple[float, tuple[int, ...]]]] = {0: [(0.0, ())]}
    for target_index in range(target_count):
        next_states: dict[int, list[tuple[float, tuple[int, ...]]]] = {}
        for mask, candidates in states.items():
            for accumulated, path in candidates:
                for slot_index in range(slot_count):
                    if mask & (1 << slot_index):
                        continue
                    new_mask = mask | (1 << slot_index)
                    candidate = (
                        accumulated + float(values[slot_index, target_index].item()),
                        path + (slot_index,),
                    )
                    bucket = next_states.setdefault(new_mask, [])
                    bucket.append(candidate)
                    bucket.sort(key=lambda item: (item[0], item[1]))
                    del bucket[2:]
        states = next_states
    finalists = sorted(
        (candidate for candidates in states.values() for candidate in candidates),
        key=lambda item: (item[0], item[1]),
    )
    best_cost, best_path = finalists[0]
    second_best_cost = finalists[1][0] if len(finalists) > 1 else float("inf")
    denominator = max(abs(best_cost), abs(second_best_cost), 1e-12)
    margin = (second_best_cost - best_cost) / denominator
    return BitmaskAssignmentResult(
        target_to_slot=torch.tensor(best_path, dtype=torch.long, device=cost.device),
        best_cost=best_cost,
        second_best_cost=second_best_cost,
        normalized_margin=margin,
    )


def _pairwise_histogram_cost(
    logits: Tensor,
    targets: Tensor,
    cardinalities: tuple[int, ...],
) -> Tensor:
    logits = logits.float()
    targets = targets.float()
    pieces = []
    offset = 0
    for cardinality in cardinalities:
        log_probability = F.log_softmax(
            logits[:, offset : offset + cardinality], dim=-1
        )
        target = targets[:, offset : offset + cardinality]
        pieces.append(-(log_probability[:, None, :] * target[None, :, :]).sum(dim=-1))
        offset += cardinality
    return torch.stack(pieces).mean(dim=0)


def _matching_cost(
    predictions: Mapping[str, Tensor],
    molecule_index: int,
    targets: ExplicitMotifTargets,
    teacher_targets: Tensor,
    target_indices: Tensor,
    *,
    atom_weight: float,
    bond_weight: float,
    count_weight: float,
    teacher_weight: float,
) -> Tensor:
    atom = _pairwise_histogram_cost(
        predictions["slot_atom_logits"][molecule_index],
        targets.atom_histogram[target_indices],
        ATOM_FEATURE_CARDINALITIES,
    )
    bond = _pairwise_histogram_cost(
        predictions["slot_bond_logits"][molecule_index],
        targets.bond_histogram[target_indices],
        BOND_FEATURE_CARDINALITIES,
    )
    bond = bond * targets.bond_histogram_mask[target_indices].to(bond.dtype)[None, :]
    slot_counts = predictions["slot_log_counts"][molecule_index]
    target_counts = targets.log_counts[target_indices]
    counts = F.smooth_l1_loss(
        slot_counts[:, None, :].expand(-1, target_counts.shape[0], -1),
        target_counts[None, :, :].expand(slot_counts.shape[0], -1, -1),
        reduction="none",
    ).mean(dim=-1)
    slot_teacher = F.normalize(
        predictions["slot_teacher_prediction"][molecule_index].float(), dim=-1
    )
    target_teacher = F.normalize(teacher_targets[target_indices].float(), dim=-1)
    teacher = 1.0 - (
        slot_teacher[:, None, :] * target_teacher[None, :, :]
    ).sum(dim=-1)
    return (
        atom_weight * atom
        + bond_weight * bond
        + count_weight * counts
        + teacher_weight * teacher
    )


def build_detached_slot_assignment(
    correct_graph_predictions: Mapping[str, Tensor],
    targets: ExplicitMotifTargets,
    teacher_targets: Tensor,
    target_window: MotifTargetWindow,
    *,
    atom_weight: float = 1.0,
    bond_weight: float = 1.0,
    count_weight: float = 0.25,
    teacher_weight: float = 0.5,
) -> PackedSlotAssignment:
    """Assign correct-graph slots; counterfactual outputs cannot enter this API."""

    batch_size = int(target_window.target_ptr.shape[0] - 1)
    if targets.motif_ptr.shape[0] != batch_size + 1:
        raise ValueError("target window and explicit target batches differ")
    if teacher_targets.shape[0] != targets.atom_histogram.shape[0]:
        raise ValueError("teacher target count differs from explicit motifs")
    assignments = []
    best_costs = []
    second_costs = []
    margins = []
    for molecule_index in range(batch_size):
        start = int(target_window.target_ptr[molecule_index].item())
        stop = int(target_window.target_ptr[molecule_index + 1].item())
        target_indices = target_window.target_motif_index[start:stop]
        with torch.no_grad(), torch.autocast(
            device_type=target_indices.device.type, enabled=False
        ):
            cost = _matching_cost(
                correct_graph_predictions,
                molecule_index,
                targets,
                teacher_targets,
                target_indices,
                atom_weight=atom_weight,
                bond_weight=bond_weight,
                count_weight=count_weight,
                teacher_weight=teacher_weight,
            )
            result = solve_bitmask_assignment(cost)
        assignments.append(result.target_to_slot)
        best_costs.append(result.best_cost)
        second_costs.append(result.second_best_cost)
        margins.append(result.normalized_margin)
    device = target_window.target_motif_index.device
    return PackedSlotAssignment(
        target_motif_index=target_window.target_motif_index.detach().clone(),
        target_ptr=target_window.target_ptr.detach().clone(),
        target_to_slot=torch.cat(assignments).to(device=device),
        best_cost=torch.tensor(best_costs, dtype=torch.float32, device=device),
        second_best_cost=torch.tensor(second_costs, dtype=torch.float32, device=device),
        normalized_margin=torch.tensor(margins, dtype=torch.float32, device=device),
    )


def _padded_target_indices(
    target_window: MotifTargetWindow,
    *,
    width: int = 6,
) -> tuple[Tensor, Tensor]:
    lengths = target_window.target_ptr[1:] - target_window.target_ptr[:-1]
    if torch.any(lengths <= 0) or torch.any(lengths > width):
        raise ValueError("optimized target windows require one through six motifs")
    batch_size = lengths.shape[0]
    molecule_index = torch.repeat_interleave(
        torch.arange(batch_size, device=lengths.device), lengths
    )
    local_position = torch.arange(
        target_window.target_motif_index.shape[0], device=lengths.device
    ) - torch.repeat_interleave(target_window.target_ptr[:-1], lengths)
    padded = torch.zeros(
        (batch_size, width),
        dtype=torch.long,
        device=target_window.target_motif_index.device,
    )
    mask = torch.zeros((batch_size, width), dtype=torch.bool, device=lengths.device)
    padded[molecule_index, local_position] = target_window.target_motif_index
    mask[molecule_index, local_position] = True
    return padded, mask


def _batched_histogram_cost(
    logits: Tensor,
    targets: Tensor,
    cardinalities: tuple[int, ...],
) -> Tensor:
    logits = logits.float()
    targets = targets.float()
    total = torch.zeros(
        (logits.shape[0], logits.shape[1], targets.shape[1]),
        dtype=logits.dtype,
        device=logits.device,
    )
    offset = 0
    for cardinality in cardinalities:
        log_probability = F.log_softmax(
            logits[:, :, offset : offset + cardinality], dim=-1
        )
        target = targets[:, :, offset : offset + cardinality]
        total = total - (
            log_probability[:, :, None, :] * target[:, None, :, :]
        ).sum(dim=-1)
        offset += cardinality
    return total / len(cardinalities)


def build_batched_detached_slot_assignment(
    correct_graph_predictions: Mapping[str, Tensor],
    targets: ExplicitMotifTargets,
    teacher_targets: Tensor,
    target_window: MotifTargetWindow,
    *,
    atom_weight: float = 1.0,
    bond_weight: float = 1.0,
    count_weight: float = 0.25,
    teacher_weight: float = 0.5,
) -> PackedSlotAssignment:
    """GPU-only production assignment with reference top-two semantics."""

    target_indices, target_mask = _padded_target_indices(target_window)
    batch_size = target_indices.shape[0]
    if targets.motif_ptr.shape[0] != batch_size + 1:
        raise ValueError("target window and explicit target batches differ")
    if teacher_targets.shape[0] != targets.atom_histogram.shape[0]:
        raise ValueError("teacher target count differs from explicit motifs")
    with torch.no_grad(), torch.autocast(
        device_type=target_indices.device.type, enabled=False
    ):
        atom_targets = targets.atom_histogram[target_indices].float()
        bond_targets = targets.bond_histogram[target_indices].float()
        atom = _batched_histogram_cost(
            correct_graph_predictions["slot_atom_logits"],
            atom_targets,
            ATOM_FEATURE_CARDINALITIES,
        )
        bond = _batched_histogram_cost(
            correct_graph_predictions["slot_bond_logits"],
            bond_targets,
            BOND_FEATURE_CARDINALITIES,
        )
        bond = bond * targets.bond_histogram_mask[target_indices].to(bond.dtype)[:, None, :]
        slot_counts = correct_graph_predictions["slot_log_counts"].float()
        target_counts = targets.log_counts[target_indices].float()
        counts = F.smooth_l1_loss(
            slot_counts[:, :, None, :].expand(-1, -1, 6, -1),
            target_counts[:, None, :, :].expand(-1, 6, -1, -1),
            reduction="none",
        ).mean(dim=-1)
        slot_teacher = F.normalize(
            correct_graph_predictions["slot_teacher_prediction"].float(), dim=-1
        )
        target_teacher = F.normalize(teacher_targets[target_indices].float(), dim=-1)
        teacher = 1.0 - (
            slot_teacher[:, :, None, :] * target_teacher[:, None, :, :]
        ).sum(dim=-1)
        cost = (
            atom_weight * atom
            + bond_weight * bond
            + count_weight * counts
            + teacher_weight * teacher
        )
        result = solve_batched_top2_assignment(cost, target_mask)
        packed_slots = result.target_to_slot[target_mask]
    return PackedSlotAssignment(
        target_motif_index=target_window.target_motif_index.detach().clone(),
        target_ptr=target_window.target_ptr.detach().clone(),
        target_to_slot=packed_slots,
        best_cost=result.best_cost,
        second_best_cost=result.second_best_cost,
        normalized_margin=result.normalized_margin,
    )
