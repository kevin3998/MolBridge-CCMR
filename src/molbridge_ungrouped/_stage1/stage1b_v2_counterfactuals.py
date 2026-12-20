from __future__ import annotations

import dataclasses
import hashlib
from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F

from .hierarchy_schema import HierarchicalGraphBatch
from .stage1b_v2_model import Stage1BV2GraphTokenModel, Stage1BV2Memory
from .stage1b_v2_motif_relations import PackedMotifRelations
from .stage1b_v2_supervision import PackedSlotAssignment


@dataclass(frozen=True)
class MotifFamilyDeletion:
    target_motif_index: int
    molecule_index: int
    removed_motif_indices: Tensor
    eligible: bool
    reason: str | None = None


@dataclass(frozen=True)
class AssignedSlotEffects:
    target_to_slot: Tensor
    real_target_distance: Tensor
    real_non_target_median: Tensor
    sham_target_distance: Tensor
    sham_non_target_median: Tensor
    positive_target_distance: Tensor
    positive_non_target_median: Tensor
    real_locality: Tensor
    sham_locality: Tensor
    positive_locality: Tensor
    paired_real_locality: Tensor
    paired_positive_locality: Tensor


@dataclass(frozen=True)
class AssignedCounterfactualRun:
    baseline_tokens: Tensor
    real_deletion_tokens: Tensor
    sham_tokens: Tensor
    positive_control_tokens: Tensor
    assignment: PackedSlotAssignment
    effects: AssignedSlotEffects
    donor_motif_indices: Tensor
    removed_family_sizes: Tensor
    assignment_reused_without_rematching: bool = True


def _motif_atom_sets(hierarchy: HierarchicalGraphBatch) -> list[set[int]]:
    membership = hierarchy.motif_atom_index.detach().cpu().tolist()
    ptr = hierarchy.motif_atom_ptr.detach().cpu().tolist()
    return [set(membership[ptr[index] : ptr[index + 1]]) for index in range(len(ptr) - 1)]


def build_motif_family_deletion(
    hierarchy: HierarchicalGraphBatch,
    *,
    target_motif_index: int,
) -> MotifFamilyDeletion:
    motif_count = int(hierarchy.motif_batch.shape[0])
    if not 0 <= target_motif_index < motif_count:
        raise IndexError(target_motif_index)
    molecule_index = int(hierarchy.motif_batch[target_motif_index].item())
    atom_sets = _motif_atom_sets(hierarchy)
    target_atoms = atom_sets[target_motif_index]
    same_molecule = [
        index
        for index in range(motif_count)
        if int(hierarchy.motif_batch[index].item()) == molecule_index
    ]
    removed = [
        index for index in same_molecule if atom_sets[index] & target_atoms
    ]
    eligible = len(removed) < len(same_molecule)
    return MotifFamilyDeletion(
        target_motif_index=target_motif_index,
        molecule_index=molecule_index,
        removed_motif_indices=torch.tensor(
            removed, dtype=torch.long, device=hierarchy.motif_batch.device
        ),
        eligible=eligible,
        reason=None if eligible else "would_remove_all_motifs",
    )


def _updated_ptr(ptr: Tensor, keep: Tensor) -> Tensor:
    values = [0]
    for molecule_index in range(int(ptr.shape[0] - 1)):
        start = int(ptr[molecule_index].item())
        stop = int(ptr[molecule_index + 1].item())
        values.append(values[-1] + int(keep[start:stop].sum().item()))
    return torch.tensor(values, dtype=torch.long, device=ptr.device)


def apply_motif_family_deletion(
    memory: Stage1BV2Memory,
    relations: PackedMotifRelations,
    plan: MotifFamilyDeletion,
) -> tuple[Stage1BV2Memory, PackedMotifRelations]:
    if not plan.eligible:
        raise ValueError(f"ineligible motif deletion: {plan.reason}")
    motif_count = memory.motif_memory.shape[0]
    keep = torch.ones(motif_count, dtype=torch.bool, device=memory.motif_memory.device)
    keep[plan.removed_motif_indices.to(keep.device)] = False
    old_to_new = torch.full(
        (motif_count,), -1, dtype=torch.long, device=memory.motif_memory.device
    )
    old_to_new[keep] = torch.arange(int(keep.sum().item()), device=keep.device)
    motif_ptr = _updated_ptr(memory.motif_ptr, keep)
    deleted_memory = dataclasses.replace(
        memory,
        motif_memory=memory.motif_memory[keep],
        motif_teacher=memory.motif_teacher[keep],
        motif_ptr=motif_ptr,
    )

    left, right = relations.relation_index
    edge_keep = keep[left] & keep[right]
    relation_index = torch.stack(
        (old_to_new[left[edge_keep]], old_to_new[right[edge_keep]]), dim=0
    )
    old_diversity = relations.diversity_order
    diversity_keep = keep[old_diversity]
    diversity_order = old_to_new[old_diversity[diversity_keep]]
    diversity_ptr_values = [0]
    for molecule_index in range(int(relations.diversity_ptr.shape[0] - 1)):
        start = int(relations.diversity_ptr[molecule_index].item())
        stop = int(relations.diversity_ptr[molecule_index + 1].item())
        diversity_ptr_values.append(
            diversity_ptr_values[-1]
            + int(diversity_keep[start:stop].sum().item())
        )
    deleted_relations = PackedMotifRelations(
        relation_index=relation_index,
        relation_attr=relations.relation_attr[edge_keep],
        motif_ptr=motif_ptr.clone(),
        diversity_order=diversity_order,
        diversity_ptr=torch.tensor(
            diversity_ptr_values,
            dtype=torch.long,
            device=relations.diversity_ptr.device,
        ),
        molecule_ids=relations.molecule_ids,
    )
    return deleted_memory, deleted_relations


def select_deterministic_substitution_donor(
    hierarchy: HierarchicalGraphBatch,
    *,
    target_motif_index: int,
    atom_count_tolerance: int = 1,
) -> int | None:
    if atom_count_tolerance < 0:
        raise ValueError("atom count tolerance must be non-negative")
    target_molecule = int(hierarchy.motif_batch[target_motif_index].item())
    sizes = hierarchy.motif_atom_ptr[1:] - hierarchy.motif_atom_ptr[:-1]
    target_size = int(sizes[target_motif_index].item())
    candidates = []
    for motif_index in range(int(sizes.shape[0])):
        molecule_index = int(hierarchy.motif_batch[motif_index].item())
        if molecule_index == target_molecule:
            continue
        difference = abs(int(sizes[motif_index].item()) - target_size)
        if difference > atom_count_tolerance:
            continue
        identity = (
            f"{hierarchy.graphs.canonical_smiles[molecule_index]}:{motif_index}"
        )
        tie_break = hashlib.sha256(identity.encode("utf-8")).hexdigest()
        candidates.append((difference, tie_break, motif_index))
    return min(candidates)[2] if candidates else None


def apply_motif_substitution(
    memory: Stage1BV2Memory,
    *,
    target_motif_index: int,
    donor_motif_index: int,
) -> Stage1BV2Memory:
    if target_motif_index == donor_motif_index:
        raise ValueError("motif substitution donor must differ from target")
    changed = memory.motif_memory.clone()
    changed[target_motif_index] = memory.motif_memory[donor_motif_index]
    return dataclasses.replace(memory, motif_memory=changed)


def _slice_memory(memory: Stage1BV2Memory, molecule_index: int) -> Stage1BV2Memory:
    atom_start = int(memory.atom_ptr[molecule_index].item())
    atom_stop = int(memory.atom_ptr[molecule_index + 1].item())
    motif_start = int(memory.motif_ptr[molecule_index].item())
    motif_stop = int(memory.motif_ptr[molecule_index + 1].item())
    device = memory.atom_ptr.device
    return Stage1BV2Memory(
        atom_memory=memory.atom_memory[atom_start:atom_stop],
        atom_ptr=torch.tensor([0, atom_stop - atom_start], dtype=torch.long, device=device),
        motif_memory=memory.motif_memory[motif_start:motif_stop],
        motif_ptr=torch.tensor(
            [0, motif_stop - motif_start], dtype=torch.long, device=device
        ),
        motif_teacher=memory.motif_teacher[motif_start:motif_stop],
        global_memory=memory.global_memory[molecule_index : molecule_index + 1],
        molecule_ids=(memory.molecule_ids[molecule_index],),
        encoder_provenance=memory.encoder_provenance,
        encoder_frozen=memory.encoder_frozen,
    )


def _slice_relations(
    relations: PackedMotifRelations,
    molecule_index: int,
) -> PackedMotifRelations:
    motif_start = int(relations.motif_ptr[molecule_index].item())
    motif_stop = int(relations.motif_ptr[molecule_index + 1].item())
    left, right = relations.relation_index
    keep = (
        (left >= motif_start)
        & (left < motif_stop)
        & (right >= motif_start)
        & (right < motif_stop)
    )
    diversity_start = int(relations.diversity_ptr[molecule_index].item())
    diversity_stop = int(relations.diversity_ptr[molecule_index + 1].item())
    device = relations.motif_ptr.device
    return PackedMotifRelations(
        relation_index=relations.relation_index[:, keep] - motif_start,
        relation_attr=relations.relation_attr[keep],
        motif_ptr=torch.tensor(
            [0, motif_stop - motif_start], dtype=torch.long, device=device
        ),
        diversity_order=(
            relations.diversity_order[diversity_start:diversity_stop] - motif_start
        ),
        diversity_ptr=torch.tensor(
            [0, diversity_stop - diversity_start], dtype=torch.long, device=device
        ),
        molecule_ids=(relations.molecule_ids[molecule_index],),
    )


def _cumulative_ptr(lengths: list[int], *, reference: Tensor) -> Tensor:
    values = [0]
    for length in lengths:
        values.append(values[-1] + length)
    return torch.tensor(values, dtype=torch.long, device=reference.device)


def _concat_memories(memories: list[Stage1BV2Memory]) -> Stage1BV2Memory:
    if not memories:
        raise ValueError("cannot concatenate an empty memory list")
    reference = memories[0]
    if any(memory.encoder_frozen != reference.encoder_frozen for memory in memories):
        raise ValueError("counterfactual memory freeze provenance differs")
    return Stage1BV2Memory(
        atom_memory=torch.cat([memory.atom_memory for memory in memories], dim=0),
        atom_ptr=_cumulative_ptr(
            [int(memory.atom_ptr[-1].item()) for memory in memories],
            reference=reference.atom_ptr,
        ),
        motif_memory=torch.cat([memory.motif_memory for memory in memories], dim=0),
        motif_ptr=_cumulative_ptr(
            [int(memory.motif_ptr[-1].item()) for memory in memories],
            reference=reference.motif_ptr,
        ),
        motif_teacher=torch.cat(
            [memory.motif_teacher for memory in memories], dim=0
        ),
        global_memory=torch.cat(
            [memory.global_memory for memory in memories], dim=0
        ),
        molecule_ids=tuple(
            molecule_id for memory in memories for molecule_id in memory.molecule_ids
        ),
        encoder_provenance=reference.encoder_provenance,
        encoder_frozen=reference.encoder_frozen,
    )


def _concat_relations(
    relations: list[PackedMotifRelations],
) -> PackedMotifRelations:
    if not relations:
        raise ValueError("cannot concatenate an empty relation list")
    reference = relations[0]
    motif_lengths = [int(item.motif_ptr[-1].item()) for item in relations]
    motif_ptr = _cumulative_ptr(motif_lengths, reference=reference.motif_ptr)
    relation_indices = []
    diversity_orders = []
    diversity_lengths = []
    offset = 0
    for item, motif_length in zip(relations, motif_lengths):
        relation_indices.append(item.relation_index + offset)
        diversity_orders.append(item.diversity_order + offset)
        diversity_lengths.append(int(item.diversity_order.shape[0]))
        offset += motif_length
    return PackedMotifRelations(
        relation_index=torch.cat(relation_indices, dim=1),
        relation_attr=torch.cat([item.relation_attr for item in relations], dim=0),
        motif_ptr=motif_ptr,
        diversity_order=torch.cat(diversity_orders, dim=0),
        diversity_ptr=_cumulative_ptr(
            diversity_lengths, reference=reference.diversity_ptr
        ),
        molecule_ids=tuple(
            molecule_id for item in relations for molecule_id in item.molecule_ids
        ),
    )


def _bridge_variant_batches(
    model: Stage1BV2GraphTokenModel,
    memories: list[Stage1BV2Memory],
    relations: list[PackedMotifRelations],
    *,
    batch_size: int,
) -> Tensor:
    if batch_size <= 0:
        raise ValueError("counterfactual variant batch size must be positive")
    outputs = []
    for start in range(0, len(memories), batch_size):
        stop = min(len(memories), start + batch_size)
        output = model.bridge(
            _concat_memories(memories[start:stop]),
            _concat_relations(relations[start:stop]),
        )
        outputs.append(output.tokens)
    return torch.cat(outputs, dim=0)


def _slot_cosine_distances(baseline: Tensor, changed: Tensor) -> Tensor:
    return 1.0 - F.cosine_similarity(baseline, changed, dim=-1).clamp(-1.0, 1.0)


def _target_and_non_target(
    distances: Tensor,
    target_to_slot: Tensor,
) -> tuple[Tensor, Tensor]:
    row = torch.arange(distances.shape[0], device=distances.device)
    target = distances[row, target_to_slot]
    mask = torch.ones_like(distances, dtype=torch.bool)
    mask[row, target_to_slot] = False
    non_target_values = distances[mask].reshape(distances.shape[0], -1)
    median_index = (non_target_values.shape[1] - 1) // 2
    non_target = non_target_values.sort(dim=1).values[:, median_index]
    return target, non_target


def compute_assigned_slot_effects(
    baseline_tokens: Tensor,
    real_deletion_tokens: Tensor,
    sham_tokens: Tensor,
    positive_control_tokens: Tensor,
    assignment: PackedSlotAssignment,
) -> AssignedSlotEffects:
    """Measure counterfactual effects under the frozen correct-graph assignment."""

    target_count = int(assignment.target_to_slot.shape[0])
    expected_changed_shape = (target_count,) + tuple(baseline_tokens.shape[1:])
    for name, values in (
        ("real deletion", real_deletion_tokens),
        ("sham", sham_tokens),
        ("positive control", positive_control_tokens),
    ):
        if tuple(values.shape) != expected_changed_shape:
            raise ValueError(f"{name} token tensor does not align with assignment")
    molecule_index = torch.repeat_interleave(
        torch.arange(
            baseline_tokens.shape[0], device=assignment.target_ptr.device
        ),
        assignment.target_ptr[1:] - assignment.target_ptr[:-1],
    )
    baseline_motif = baseline_tokens[molecule_index, 8:14]
    real_distance = _slot_cosine_distances(
        baseline_motif, real_deletion_tokens[:, 8:14]
    )
    sham_distance = _slot_cosine_distances(
        baseline_motif, sham_tokens[:, 8:14]
    )
    positive_distance = _slot_cosine_distances(
        baseline_motif, positive_control_tokens[:, 8:14]
    )
    target_slots = assignment.target_to_slot.to(real_distance.device)
    real_target, real_non_target = _target_and_non_target(real_distance, target_slots)
    sham_target, sham_non_target = _target_and_non_target(sham_distance, target_slots)
    positive_target, positive_non_target = _target_and_non_target(
        positive_distance, target_slots
    )
    real_locality = real_target - real_non_target
    sham_locality = sham_target - sham_non_target
    positive_locality = positive_target - positive_non_target
    return AssignedSlotEffects(
        target_to_slot=assignment.target_to_slot,
        real_target_distance=real_target,
        real_non_target_median=real_non_target,
        sham_target_distance=sham_target,
        sham_non_target_median=sham_non_target,
        positive_target_distance=positive_target,
        positive_non_target_median=positive_non_target,
        real_locality=real_locality,
        sham_locality=sham_locality,
        positive_locality=positive_locality,
        paired_real_locality=real_locality - sham_locality,
        paired_positive_locality=positive_locality - sham_locality,
    )


@torch.no_grad()
def run_assigned_motif_counterfactuals(
    model: Stage1BV2GraphTokenModel,
    hierarchy: HierarchicalGraphBatch,
    relations: PackedMotifRelations,
    assignment: PackedSlotAssignment,
    *,
    substitution_atom_count_tolerance: int = 1,
    variant_batch_size: int = 64,
) -> AssignedCounterfactualRun:
    """Run real, sham, and positive controls under one frozen assignment."""

    if model.training:
        raise RuntimeError("formal motif counterfactuals require eval mode")
    encoded = model.encode_graph(hierarchy)
    memory = model.fusion(encoded, hierarchy)
    if relations.molecule_ids != tuple(hierarchy.molecule_ids):
        raise ValueError("counterfactual relations and hierarchy order differ")
    baseline = model.bridge(memory, relations)
    target_ptr = assignment.target_ptr.detach().cpu().tolist()
    kept_positions = []
    kept_counts = []
    real_memories = []
    real_relations = []
    sham_memories = []
    sham_relations = []
    positive_memories = []
    positive_relations = []
    donor_indices = []
    removed_sizes = []
    for molecule_index in range(len(hierarchy.molecule_ids)):
        molecule_kept = 0
        start, stop = target_ptr[molecule_index : molecule_index + 2]
        for target_position in range(start, stop):
            target_motif = int(
                assignment.target_motif_index[target_position].item()
            )
            plan = build_motif_family_deletion(
                hierarchy, target_motif_index=target_motif
            )
            donor = select_deterministic_substitution_donor(
                hierarchy,
                target_motif_index=target_motif,
                atom_count_tolerance=substitution_atom_count_tolerance,
            )
            if not plan.eligible or donor is None:
                continue
            molecule_memory = _slice_memory(memory, molecule_index)
            molecule_relations = _slice_relations(relations, molecule_index)
            motif_start = int(memory.motif_ptr[molecule_index].item())
            local_target = target_motif - motif_start
            local_plan = MotifFamilyDeletion(
                target_motif_index=local_target,
                molecule_index=0,
                removed_motif_indices=(plan.removed_motif_indices - motif_start),
                eligible=True,
            )
            deleted_memory, deleted_relations = apply_motif_family_deletion(
                molecule_memory, molecule_relations, local_plan
            )
            substituted_motifs = molecule_memory.motif_memory.clone()
            substituted_motifs[local_target] = memory.motif_memory[donor]
            substituted_memory = dataclasses.replace(
                molecule_memory,
                motif_memory=substituted_motifs,
            )
            real_memories.append(deleted_memory)
            real_relations.append(deleted_relations)
            sham_memories.append(molecule_memory)
            sham_relations.append(molecule_relations)
            positive_memories.append(substituted_memory)
            positive_relations.append(molecule_relations)
            donor_indices.append(donor)
            removed_sizes.append(int(plan.removed_motif_indices.shape[0]))
            kept_positions.append(target_position)
            molecule_kept += 1
        kept_counts.append(molecule_kept)
    if not kept_positions:
        raise RuntimeError("no eligible motif counterfactuals in the batch")
    device = assignment.target_to_slot.device
    position = torch.tensor(kept_positions, dtype=torch.long, device=device)
    filtered_ptr = [0]
    for count in kept_counts:
        filtered_ptr.append(filtered_ptr[-1] + count)
    filtered_assignment = PackedSlotAssignment(
        target_motif_index=assignment.target_motif_index[position],
        target_ptr=torch.tensor(filtered_ptr, dtype=torch.long, device=device),
        target_to_slot=assignment.target_to_slot[position],
        best_cost=assignment.best_cost,
        second_best_cost=assignment.second_best_cost,
        normalized_margin=assignment.normalized_margin,
    )
    real_tensor = _bridge_variant_batches(
        model,
        real_memories,
        real_relations,
        batch_size=variant_batch_size,
    )
    sham_tensor = _bridge_variant_batches(
        model,
        sham_memories,
        sham_relations,
        batch_size=variant_batch_size,
    )
    positive_tensor = _bridge_variant_batches(
        model,
        positive_memories,
        positive_relations,
        batch_size=variant_batch_size,
    )
    effects = compute_assigned_slot_effects(
        baseline.tokens,
        real_tensor,
        sham_tensor,
        positive_tensor,
        filtered_assignment,
    )
    return AssignedCounterfactualRun(
        baseline_tokens=baseline.tokens,
        real_deletion_tokens=real_tensor,
        sham_tokens=sham_tensor,
        positive_control_tokens=positive_tensor,
        assignment=filtered_assignment,
        effects=effects,
        donor_motif_indices=torch.tensor(
            donor_indices, dtype=torch.long, device=device
        ),
        removed_family_sizes=torch.tensor(
            removed_sizes, dtype=torch.long, device=device
        ),
    )
