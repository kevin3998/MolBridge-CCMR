from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .stage1b_pretraining import Stage1BTrainingBatch
from .stage1b_v2_optimized_batch import Stage1BV2OptimizedBatch
from .stage1b_v2_static_supervision import materialize_explicit_motif_targets
from .stage1b_structure_targets import (
    ATOM_FEATURE_CARDINALITIES,
    BOND_FEATURE_CARDINALITIES,
)
from .stage1b_v2_model import Stage1BV2GraphTokenModel, Stage1BV2TokenOutput
from .stage1b_v2_motif_relations import (
    MotifTargetWindow,
    build_packed_motif_relations,
    select_motif_target_window,
)
from .stage1b_v2_supervision import (
    ExplicitMotifTargets,
    PackedSlotAssignment,
    Stage1BV2AuxiliaryHeads,
    build_batched_detached_slot_assignment,
    build_detached_slot_assignment,
    build_explicit_motif_targets,
)


def _soft_histogram_loss(
    logits: Tensor,
    targets: Tensor,
    cardinalities: tuple[int, ...],
    mask: Tensor | None = None,
) -> Tensor:
    losses = []
    offset = 0
    for cardinality in cardinalities:
        field_logits = logits[:, offset : offset + cardinality]
        field_targets = targets[:, offset : offset + cardinality]
        per_item = -(field_targets * F.log_softmax(field_logits, dim=-1)).sum(dim=-1)
        if mask is not None:
            selected = per_item[mask]
            losses.append(selected.mean() if selected.numel() else per_item.sum() * 0)
        else:
            losses.append(per_item.mean())
        offset += cardinality
    return torch.stack(losses).mean()


def _soft_histogram_loss_per_sample(
    logits: Tensor,
    targets: Tensor,
    cardinalities: tuple[int, ...],
    mask: Tensor | None = None,
) -> Tensor:
    losses = []
    offset = 0
    for cardinality in cardinalities:
        field_logits = logits[:, offset : offset + cardinality]
        field_targets = targets[:, offset : offset + cardinality]
        per_item = -(field_targets * F.log_softmax(field_logits, dim=-1)).sum(dim=-1)
        if mask is not None:
            per_item = torch.where(mask, per_item, torch.zeros_like(per_item))
        losses.append(per_item)
        offset += cardinality
    return torch.stack(losses, dim=1).mean(dim=1)


def _local_structure_loss(
    *,
    atom_logits: Tensor,
    bond_logits: Tensor,
    log_counts: Tensor,
    teacher_prediction: Tensor,
    targets: ExplicitMotifTargets,
    target_indices: Tensor,
    teacher_targets: Tensor,
) -> Tensor:
    atom = _soft_histogram_loss(
        atom_logits,
        targets.atom_histogram[target_indices],
        ATOM_FEATURE_CARDINALITIES,
    )
    bond_mask = targets.bond_histogram_mask[target_indices]
    bond = _soft_histogram_loss(
        bond_logits,
        targets.bond_histogram[target_indices],
        BOND_FEATURE_CARDINALITIES,
        bond_mask,
    )
    counts = F.smooth_l1_loss(log_counts, targets.log_counts[target_indices])
    teacher = (
        1.0
        - F.cosine_similarity(
            teacher_prediction,
            teacher_targets[target_indices],
            dim=-1,
        )
    ).mean()
    return torch.stack((atom, bond, counts, teacher)).mean()


def _motif_aggregate_loss(
    predictions: Mapping[str, Tensor],
    batch: Stage1BTrainingBatch,
) -> Tensor:
    targets = batch.targets
    presence = F.binary_cross_entropy_with_logits(
        predictions["motif_presence_logits"], targets["motif_presence"]
    )
    counts = F.smooth_l1_loss(
        predictions["motif_count_prediction"], targets["motif_log_counts"]
    )
    coverage = F.smooth_l1_loss(
        predictions["motif_coverage_prediction"], targets["motif_coverage"]
    )
    size = -(
        targets["motif_size_histogram"]
        * F.log_softmax(predictions["motif_size_logits"], dim=-1)
    ).sum(dim=-1).mean()
    return presence + counts + coverage + size


def _motif_aggregate_loss_per_sample(
    predictions: Mapping[str, Tensor],
    batch: Stage1BTrainingBatch,
) -> Tensor:
    targets = batch.targets
    presence = F.binary_cross_entropy_with_logits(
        predictions["motif_presence_logits"],
        targets["motif_presence"],
        reduction="none",
    ).mean(dim=-1)
    counts = F.smooth_l1_loss(
        predictions["motif_count_prediction"],
        targets["motif_log_counts"],
        reduction="none",
    ).mean(dim=-1)
    coverage = F.smooth_l1_loss(
        predictions["motif_coverage_prediction"],
        targets["motif_coverage"],
        reduction="none",
    ).mean(dim=-1)
    size = -(
        targets["motif_size_histogram"]
        * F.log_softmax(predictions["motif_size_logits"], dim=-1)
    ).sum(dim=-1)
    return presence + counts + coverage + size


def _slot_matching_loss(
    predictions: Mapping[str, Tensor],
    targets: ExplicitMotifTargets,
    teacher_targets: Tensor,
    assignment: PackedSlotAssignment,
) -> Tensor:
    batch_size, slot_count = predictions["slot_objectness_logits"].shape
    molecule_index = torch.repeat_interleave(
        torch.arange(batch_size, device=assignment.target_ptr.device),
        assignment.target_ptr[1:] - assignment.target_ptr[:-1],
    )
    objectness_target = torch.zeros_like(predictions["slot_objectness_logits"])
    objectness_target[molecule_index, assignment.target_to_slot] = 1.0
    objectness = F.binary_cross_entropy_with_logits(
        predictions["slot_objectness_logits"], objectness_target
    )
    selected = {
        key: predictions[key][molecule_index, assignment.target_to_slot]
        for key in (
            "slot_atom_logits",
            "slot_bond_logits",
            "slot_log_counts",
            "slot_teacher_prediction",
        )
    }
    structure = _local_structure_loss(
        atom_logits=selected["slot_atom_logits"],
        bond_logits=selected["slot_bond_logits"],
        log_counts=selected["slot_log_counts"],
        teacher_prediction=selected["slot_teacher_prediction"],
        targets=targets,
        target_indices=assignment.target_motif_index,
        teacher_targets=teacher_targets,
    )
    if torch.any(assignment.target_to_slot >= slot_count):
        raise ValueError("assignment references an unavailable motif slot")
    return objectness + structure


def _slot_contrastive_loss_reference(
    predictions: Mapping[str, Tensor],
    targets: ExplicitMotifTargets,
    assignment: PackedSlotAssignment,
    *,
    temperature: float,
) -> Tensor:
    if temperature <= 0:
        raise ValueError("slot contrastive temperature must be positive")
    device_type = predictions["slot_embeddings"].device.type
    compute_dtype = torch.float32
    with torch.autocast(device_type=device_type, enabled=False):
        losses = []
        batch_size = int(assignment.target_ptr.shape[0] - 1)
        explicit_embeddings = predictions["explicit_embeddings"].to(compute_dtype)
        slot_embeddings = predictions["slot_embeddings"].to(compute_dtype)
        normalized_explicit = F.normalize(explicit_embeddings, dim=-1)
        normalized_slots = F.normalize(slot_embeddings, dim=-1)
        for molecule_index in range(batch_size):
            target_start = int(assignment.target_ptr[molecule_index].item())
            target_stop = int(assignment.target_ptr[molecule_index + 1].item())
            motif_start = int(targets.motif_ptr[molecule_index].item())
            motif_stop = int(targets.motif_ptr[molecule_index + 1].item())
            slots = assignment.target_to_slot[target_start:target_stop]
            queries = normalized_slots[molecule_index, slots]
            candidates = normalized_explicit[motif_start:motif_stop]
            logits = queries @ candidates.t() / temperature
            labels = (
                assignment.target_motif_index[target_start:target_stop]
                - motif_start
            )
            losses.append(F.cross_entropy(logits, labels, reduction="none"))
        return torch.cat(losses).mean().float()


def _slot_contrastive_loss_vectorized(
    predictions: Mapping[str, Tensor],
    targets: ExplicitMotifTargets,
    assignment: PackedSlotAssignment,
    *,
    temperature: float,
) -> Tensor:
    if temperature <= 0:
        raise ValueError("slot contrastive temperature must be positive")
    device_type = predictions["slot_embeddings"].device.type
    compute_dtype = torch.float32
    with torch.autocast(device_type=device_type, enabled=False):
        motif_lengths = targets.motif_ptr[1:] - targets.motif_ptr[:-1]
        target_lengths = assignment.target_ptr[1:] - assignment.target_ptr[:-1]
        batch_size = motif_lengths.shape[0]
        max_motifs = int(motif_lengths.max())
        explicit_embeddings = predictions["explicit_embeddings"].to(compute_dtype)
        slot_embeddings = predictions["slot_embeddings"].to(compute_dtype)
        normalized_explicit = F.normalize(explicit_embeddings, dim=-1)
        normalized_slots = F.normalize(slot_embeddings, dim=-1)
        hidden_dim = explicit_embeddings.shape[-1]
        motif_molecule = torch.repeat_interleave(
            torch.arange(batch_size, device=motif_lengths.device), motif_lengths
        )
        motif_local = torch.arange(
            explicit_embeddings.shape[0], device=motif_lengths.device
        ) - torch.repeat_interleave(targets.motif_ptr[:-1], motif_lengths)
        candidates = torch.zeros(
            (batch_size, max_motifs, hidden_dim),
            dtype=compute_dtype,
            device=explicit_embeddings.device,
        )
        candidate_mask = torch.zeros(
            (batch_size, max_motifs), dtype=torch.bool, device=motif_lengths.device
        )
        candidates[motif_molecule, motif_local] = normalized_explicit
        candidate_mask[motif_molecule, motif_local] = True

        target_molecule = torch.repeat_interleave(
            torch.arange(batch_size, device=target_lengths.device), target_lengths
        )
        target_local = torch.arange(
            assignment.target_to_slot.shape[0], device=target_lengths.device
        ) - torch.repeat_interleave(assignment.target_ptr[:-1], target_lengths)
        slot_index = torch.zeros(
            (batch_size, 6), dtype=torch.long, device=target_lengths.device
        )
        target_mask = torch.zeros(
            (batch_size, 6), dtype=torch.bool, device=target_lengths.device
        )
        labels = torch.zeros(
            (batch_size, 6), dtype=torch.long, device=target_lengths.device
        )
        slot_index[target_molecule, target_local] = assignment.target_to_slot
        target_mask[target_molecule, target_local] = True
        labels[target_molecule, target_local] = (
            assignment.target_motif_index - targets.motif_ptr[target_molecule]
        )
        queries = normalized_slots.gather(
            1, slot_index[:, :, None].expand(-1, -1, hidden_dim)
        )
        logits = torch.einsum("bqh,bmh->bqm", queries, candidates) / temperature
        logits = logits.masked_fill(~candidate_mask[:, None, :], float("-inf"))
        losses = F.cross_entropy(
            logits.reshape(batch_size * 6, max_motifs),
            labels.reshape(-1),
            reduction="none",
        ).reshape(batch_size, 6)
        return losses[target_mask].mean().float()


def compute_stage1b_v2_molecule_losses(
    correct: Mapping[str, Tensor],
    batch: Stage1BTrainingBatch,
) -> dict[str, Tensor]:
    """Losses whose labels live at molecule level.

    Keeping these losses independent from explicit motif assignment allows the
    evaluation protocol to shuffle one hierarchy memory while retaining the
    receiving molecule's labels.  Local motif heads are assessed separately
    under their frozen correct-graph assignment.
    """

    targets = batch.targets
    atom = _soft_histogram_loss(
        correct["atom_logits"], targets["atom_histogram"], ATOM_FEATURE_CARDINALITIES
    ) + F.smooth_l1_loss(
        correct["atom_count_prediction"],
        torch.log1p(targets["atom_count"].squeeze(-1)),
    )
    bond_mask = targets["bond_histogram_mask"].squeeze(-1).bool()
    bond = _soft_histogram_loss(
        correct["bond_logits"],
        targets["bond_histogram"],
        BOND_FEATURE_CARDINALITIES,
        bond_mask,
    ) + F.smooth_l1_loss(
        correct["bond_count_prediction"],
        torch.log1p(targets["bond_count"].squeeze(-1)),
    )
    standardized_descriptors = (
        targets["descriptors"] - batch.descriptor_mean
    ) / batch.descriptor_std.clamp_min(1e-8)
    descriptor = F.smooth_l1_loss(
        correct["descriptor_prediction"], standardized_descriptors
    )
    fingerprint = F.binary_cross_entropy_with_logits(
        correct["fingerprint_logits"], targets["morgan_fingerprint"]
    )
    motif_aggregate = _motif_aggregate_loss(correct, batch)
    weighted_total = (
        atom
        + bond
        + 0.5 * descriptor
        + fingerprint
        + 0.25 * motif_aggregate
    )
    return {
        "atom": atom,
        "bond": bond,
        "descriptor": descriptor,
        "fingerprint": fingerprint,
        "motif_aggregate": motif_aggregate,
        "weighted_total": weighted_total,
    }


def compute_stage1b_v2_molecule_losses_per_sample(
    correct: Mapping[str, Tensor],
    batch: Stage1BTrainingBatch,
) -> dict[str, Tensor]:
    """Paired molecule-level losses for shuffle effect statistics."""

    targets = batch.targets
    atom = _soft_histogram_loss_per_sample(
        correct["atom_logits"], targets["atom_histogram"], ATOM_FEATURE_CARDINALITIES
    ) + F.smooth_l1_loss(
        correct["atom_count_prediction"],
        torch.log1p(targets["atom_count"].squeeze(-1)),
        reduction="none",
    )
    bond_mask = targets["bond_histogram_mask"].squeeze(-1).bool()
    bond = _soft_histogram_loss_per_sample(
        correct["bond_logits"],
        targets["bond_histogram"],
        BOND_FEATURE_CARDINALITIES,
        bond_mask,
    ) + F.smooth_l1_loss(
        correct["bond_count_prediction"],
        torch.log1p(targets["bond_count"].squeeze(-1)),
        reduction="none",
    )
    standardized_descriptors = (
        targets["descriptors"] - batch.descriptor_mean
    ) / batch.descriptor_std.clamp_min(1e-8)
    descriptor = F.smooth_l1_loss(
        correct["descriptor_prediction"],
        standardized_descriptors,
        reduction="none",
    ).mean(dim=-1)
    fingerprint = F.binary_cross_entropy_with_logits(
        correct["fingerprint_logits"],
        targets["morgan_fingerprint"],
        reduction="none",
    ).mean(dim=-1)
    motif_aggregate = _motif_aggregate_loss_per_sample(correct, batch)
    weighted_total = (
        atom
        + bond
        + 0.5 * descriptor
        + fingerprint
        + 0.25 * motif_aggregate
    )
    return {
        "atom": atom,
        "bond": bond,
        "descriptor": descriptor,
        "fingerprint": fingerprint,
        "motif_aggregate": motif_aggregate,
        "weighted_total": weighted_total,
    }


def compute_stage1b_v2_losses(
    correct: Mapping[str, Tensor],
    corrupted: Mapping[str, Tensor] | None,
    batch: Stage1BTrainingBatch,
    explicit_targets: ExplicitMotifTargets,
    teacher_targets: Tensor,
    assignment: PackedSlotAssignment,
    *,
    slot_contrastive_temperature: float = 0.1,
    vectorized_contrastive: bool = True,
) -> dict[str, Tensor]:
    molecule_losses = compute_stage1b_v2_molecule_losses(correct, batch)
    if corrupted is not None and batch.corruption_indices.numel():
        graph_preference = F.softplus(
            0.2
            - correct["preference_score"][batch.corruption_indices]
            + corrupted["preference_score"]
        ).mean()
    else:
        graph_preference = correct["preference_score"].sum() * 0
    all_motifs = torch.arange(
        explicit_targets.atom_histogram.shape[0],
        device=explicit_targets.atom_histogram.device,
    )
    explicit_motif = _local_structure_loss(
        atom_logits=correct["explicit_atom_logits"],
        bond_logits=correct["explicit_bond_logits"],
        log_counts=correct["explicit_log_counts"],
        teacher_prediction=correct["explicit_teacher_prediction"],
        targets=explicit_targets,
        target_indices=all_motifs,
        teacher_targets=teacher_targets,
    )
    slot_matching = _slot_matching_loss(
        correct, explicit_targets, teacher_targets, assignment
    )
    contrastive_loss = (
        _slot_contrastive_loss_vectorized
        if vectorized_contrastive
        else _slot_contrastive_loss_reference
    )
    slot_contrastive = contrastive_loss(
        correct,
        explicit_targets,
        assignment,
        temperature=slot_contrastive_temperature,
    )
    atom = molecule_losses["atom"]
    bond = molecule_losses["bond"]
    descriptor = molecule_losses["descriptor"]
    fingerprint = molecule_losses["fingerprint"]
    motif_aggregate = molecule_losses["motif_aggregate"]
    total = (
        atom
        + bond
        + 0.5 * descriptor
        + fingerprint
        + graph_preference
        + explicit_motif
        + slot_matching
        + 0.5 * slot_contrastive
        + 0.25 * motif_aggregate
    )
    return {
        "atom": atom,
        "bond": bond,
        "descriptor": descriptor,
        "fingerprint": fingerprint,
        "graph_preference": graph_preference,
        "explicit_motif": explicit_motif,
        "slot_matching": slot_matching,
        "slot_contrastive": slot_contrastive,
        "motif_aggregate": motif_aggregate,
        "total": total,
    }


@dataclass(frozen=True)
class Stage1BV2PretrainingOutput:
    token_output: Stage1BV2TokenOutput
    auxiliary: Mapping[str, Tensor]
    corrupted_token_output: Stage1BV2TokenOutput | None
    corrupted_auxiliary: Mapping[str, Tensor] | None
    target_window: MotifTargetWindow
    assignment: PackedSlotAssignment
    corrupted_assignment: None
    losses: Mapping[str, Tensor]


class Stage1BV2PretrainingModel(nn.Module):
    def __init__(
        self,
        *,
        token_model: Stage1BV2GraphTokenModel,
        heads: Stage1BV2AuxiliaryHeads,
        target_window_size: int = 6,
        slot_contrastive_temperature: float = 0.1,
    ):
        super().__init__()
        self.token_model = token_model
        self.heads = heads
        self.target_window_size = target_window_size
        self.slot_contrastive_temperature = slot_contrastive_temperature

    def forward(
        self,
        batch: Stage1BV2OptimizedBatch,
    ) -> Stage1BV2PretrainingOutput:
        if not isinstance(batch, Stage1BV2OptimizedBatch):
            raise TypeError("formal Stage 1B-v2 execution requires an optimized batch")
        if batch.target_window.window_size != self.target_window_size:
            raise ValueError("optimized target-window size differs from model config")
        token_output = self.token_model(batch.hierarchy, batch.relations)
        auxiliary = self.heads(
            token_output.local_tokens,
            token_output.tokens,
            token_output.explicit_motif_memory,
        )
        explicit_targets = materialize_explicit_motif_targets(batch.motif_counts)
        target_window = batch.target_window
        assignment = build_batched_detached_slot_assignment(
            auxiliary,
            explicit_targets,
            token_output.explicit_motif_teacher,
            target_window,
        )

        corrupted_token_output = None
        corrupted_auxiliary = None
        if batch.corrupted_hierarchy is not None:
            if batch.corrupted_relations is None:
                raise RuntimeError("corrupted hierarchy lacks static relations")
            corrupted_token_output = self.token_model(
                batch.corrupted_hierarchy, batch.corrupted_relations
            )
            corrupted_auxiliary = self.heads(
                corrupted_token_output.local_tokens,
                corrupted_token_output.tokens,
                corrupted_token_output.explicit_motif_memory,
            )
        losses = compute_stage1b_v2_losses(
            auxiliary,
            corrupted_auxiliary,
            batch,
            explicit_targets,
            token_output.explicit_motif_teacher,
            assignment,
            slot_contrastive_temperature=self.slot_contrastive_temperature,
        )
        return Stage1BV2PretrainingOutput(
            token_output=token_output,
            auxiliary=auxiliary,
            corrupted_token_output=corrupted_token_output,
            corrupted_auxiliary=corrupted_auxiliary,
            target_window=target_window,
            assignment=assignment,
            corrupted_assignment=None,
            losses=losses,
        )

    def forward_reference(
        self,
        batch: Stage1BTrainingBatch,
        *,
        epoch: int,
    ) -> Stage1BV2PretrainingOutput:
        """Online scalar reference retained only for audit/equivalence tests."""

        token_output = self.token_model.forward_reference(batch.hierarchy)
        auxiliary = self.heads(
            token_output.local_tokens,
            token_output.tokens,
            token_output.explicit_motif_memory,
        )
        explicit_targets = build_explicit_motif_targets(batch.hierarchy)
        relations = build_packed_motif_relations(batch.hierarchy)
        target_window = select_motif_target_window(
            relations,
            batch.hierarchy,
            epoch=epoch,
            window_size=self.target_window_size,
        )
        assignment = build_detached_slot_assignment(
            auxiliary,
            explicit_targets,
            token_output.explicit_motif_teacher,
            target_window,
        )
        corrupted_token_output = None
        corrupted_auxiliary = None
        if batch.corrupted_hierarchy is not None:
            corrupted_token_output = self.token_model.forward_reference(
                batch.corrupted_hierarchy
            )
            corrupted_auxiliary = self.heads(
                corrupted_token_output.local_tokens,
                corrupted_token_output.tokens,
                corrupted_token_output.explicit_motif_memory,
            )
        losses = compute_stage1b_v2_losses(
            auxiliary,
            corrupted_auxiliary,
            batch,
            explicit_targets,
            token_output.explicit_motif_teacher,
            assignment,
            slot_contrastive_temperature=self.slot_contrastive_temperature,
            vectorized_contrastive=False,
        )
        return Stage1BV2PretrainingOutput(
            token_output=token_output,
            auxiliary=auxiliary,
            corrupted_token_output=corrupted_token_output,
            corrupted_auxiliary=corrupted_auxiliary,
            target_window=target_window,
            assignment=assignment,
            corrupted_assignment=None,
            losses=losses,
        )
