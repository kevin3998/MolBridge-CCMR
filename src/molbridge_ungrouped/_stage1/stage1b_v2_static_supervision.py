from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

from .hierarchy_schema import HierarchicalGraphBatch
from .stage1b_structure_targets import (
    ATOM_FEATURE_CARDINALITIES,
    BOND_FEATURE_CARDINALITIES,
)
from .stage1b_v2_motif_relations import (
    MotifTargetWindow,
    PackedMotifRelations,
    _window_offset,
    build_packed_motif_relations,
)
from .stage1b_v2_supervision import ExplicitMotifTargets


@dataclass
class PackedMotifSupervisionCounts:
    """Raw integer motif facts used by the optimized execution path."""

    atom_counts: Tensor
    bond_counts: Tensor
    bond_mask: Tensor
    structural_counts: Tensor
    motif_ptr: Tensor
    molecule_ids: tuple[str, ...]

    def to(self, device: Any) -> "PackedMotifSupervisionCounts":
        self.atom_counts = self.atom_counts.to(device)
        self.bond_counts = self.bond_counts.to(device)
        self.bond_mask = self.bond_mask.to(device)
        self.structural_counts = self.structural_counts.to(device)
        self.motif_ptr = self.motif_ptr.to(device)
        return self


@dataclass
class StaticMotifSupervision:
    counts: PackedMotifSupervisionCounts
    relations: PackedMotifRelations
    target_base_window: Tensor

    def to(self, device: Any) -> "StaticMotifSupervision":
        self.counts.to(device)
        self.relations.to(device)
        self.target_base_window = self.target_base_window.to(device)
        return self

    @property
    def atom_counts(self) -> Tensor:
        return self.counts.atom_counts

    @property
    def bond_counts(self) -> Tensor:
        return self.counts.bond_counts

    @property
    def bond_mask(self) -> Tensor:
        return self.counts.bond_mask

    @property
    def structural_counts(self) -> Tensor:
        return self.counts.structural_counts


def _field_counts(values: Tensor, cardinalities: tuple[int, ...]) -> Tensor:
    pieces = [
        torch.bincount(values[:, field], minlength=cardinality)
        for field, cardinality in enumerate(cardinalities)
    ]
    return torch.cat(pieces).to(dtype=torch.int32)


def _unique_undirected_edges(
    hierarchy: HierarchicalGraphBatch,
) -> list[dict[tuple[int, int], Tensor]]:
    edges: list[dict[tuple[int, int], Tensor]] = [
        {} for _ in hierarchy.molecule_ids
    ]
    edge_index = hierarchy.graphs.edge_index.detach().cpu()
    edge_attr = hierarchy.graphs.edge_attr.detach().cpu()
    atom_batch = hierarchy.graphs.batch.detach().cpu()
    for edge_position, (left, right) in enumerate(edge_index.t().tolist()):
        if left == right:
            continue
        molecule_index = int(atom_batch[left])
        if int(atom_batch[right]) != molecule_index:
            raise ValueError("a graph edge crosses packed molecule boundaries")
        key = (min(left, right), max(left, right))
        attributes = edge_attr[edge_position]
        molecule_edges = edges[molecule_index]
        if key in molecule_edges and not torch.equal(molecule_edges[key], attributes):
            raise ValueError("opposite directed edges have inconsistent features")
        molecule_edges[key] = attributes
    return edges


def _build_raw_counts(
    hierarchy: HierarchicalGraphBatch,
) -> PackedMotifSupervisionCounts:
    membership = hierarchy.motif_atom_index.detach().cpu().tolist()
    member_ptr = hierarchy.motif_atom_ptr.detach().cpu().tolist()
    atom_features = hierarchy.graphs.x.detach().cpu()
    edges = _unique_undirected_edges(hierarchy)
    atom_counts = []
    bond_counts = []
    bond_masks = []
    structural_counts = []
    for motif_index in range(len(member_ptr) - 1):
        atoms = set(membership[member_ptr[motif_index] : member_ptr[motif_index + 1]])
        if not atoms:
            raise ValueError("explicit motifs cannot be empty")
        atom_indices = torch.tensor(sorted(atoms), dtype=torch.long)
        atom_counts.append(
            _field_counts(atom_features[atom_indices], ATOM_FEATURE_CARDINALITIES)
        )
        internal = []
        boundary_count = 0
        molecule_index = int(hierarchy.motif_batch[motif_index])
        for (left, right), attributes in edges[molecule_index].items():
            left_inside = left in atoms
            right_inside = right in atoms
            if left_inside and right_inside:
                internal.append(attributes)
            elif left_inside != right_inside:
                boundary_count += 1
        if internal:
            bond_counts.append(
                _field_counts(torch.stack(internal), BOND_FEATURE_CARDINALITIES)
            )
            bond_masks.append(True)
        else:
            bond_counts.append(
                torch.zeros(sum(BOND_FEATURE_CARDINALITIES), dtype=torch.int32)
            )
            bond_masks.append(False)
        structural_counts.append((len(atoms), len(internal), boundary_count))
    return PackedMotifSupervisionCounts(
        atom_counts=torch.stack(atom_counts),
        bond_counts=torch.stack(bond_counts),
        bond_mask=torch.tensor(bond_masks, dtype=torch.bool),
        structural_counts=torch.tensor(structural_counts, dtype=torch.int32),
        motif_ptr=hierarchy.motif_ptr.detach().cpu().clone(),
        molecule_ids=tuple(hierarchy.molecule_ids),
    )


def build_static_motif_supervision(
    hierarchy: HierarchicalGraphBatch,
    *,
    window_size: int = 6,
) -> StaticMotifSupervision:
    """Reference-only builder used while atomically migrating schema-v2 shards."""

    if window_size != 6:
        raise ValueError("Stage 1B-v2 static execution fixes the target window at six")
    counts = _build_raw_counts(hierarchy)
    relations = build_packed_motif_relations(hierarchy)
    motif_ptr = hierarchy.motif_ptr.detach().cpu().tolist()
    base_windows = []
    for molecule_index, smiles in enumerate(hierarchy.graphs.canonical_smiles):
        motif_count = motif_ptr[molecule_index + 1] - motif_ptr[molecule_index]
        window_count = math.ceil(motif_count / window_size)
        base_windows.append(_window_offset(smiles, window_count))
    return StaticMotifSupervision(
        counts=counts,
        relations=relations,
        target_base_window=torch.tensor(base_windows, dtype=torch.long),
    )


def _normalize_raw_counts(values: Tensor, cardinalities: tuple[int, ...]) -> Tensor:
    pieces = []
    offset = 0
    values_float = values.to(dtype=torch.float32)
    for cardinality in cardinalities:
        field = values_float[:, offset : offset + cardinality]
        pieces.append(field / field.sum(dim=-1, keepdim=True).clamp_min(1))
        offset += cardinality
    return torch.cat(pieces, dim=-1)


def materialize_explicit_motif_targets(
    counts: PackedMotifSupervisionCounts | StaticMotifSupervision,
) -> ExplicitMotifTargets:
    """Materialize normalized targets without a loop over motifs."""

    packed = counts.counts if isinstance(counts, StaticMotifSupervision) else counts
    return ExplicitMotifTargets(
        atom_histogram=_normalize_raw_counts(
            packed.atom_counts, ATOM_FEATURE_CARDINALITIES
        ),
        bond_histogram=_normalize_raw_counts(
            packed.bond_counts, BOND_FEATURE_CARDINALITIES
        ),
        bond_histogram_mask=packed.bond_mask,
        log_counts=torch.log1p(packed.structural_counts.to(dtype=torch.float32)),
        motif_ptr=packed.motif_ptr,
        molecule_ids=packed.molecule_ids,
    )


def select_static_motif_target_window(
    static: StaticMotifSupervision,
    *,
    epoch: int,
    window_size: int = 6,
) -> MotifTargetWindow:
    if epoch < 0:
        raise ValueError("epoch must be non-negative")
    if window_size != 6:
        raise ValueError("Stage 1B-v2 static execution fixes the target window at six")
    order = static.relations.diversity_order.detach().cpu().tolist()
    ptr = static.relations.diversity_ptr.detach().cpu().tolist()
    bases = static.target_base_window.detach().cpu().tolist()
    selected: list[int] = []
    target_ptr = [0]
    for molecule_index, base_window in enumerate(bases):
        start, stop = ptr[molecule_index : molecule_index + 2]
        ordered = order[start:stop]
        window_count = math.ceil(len(ordered) / window_size)
        window_index = (int(base_window) + epoch) % window_count
        selected.extend(
            ordered[window_index * window_size : (window_index + 1) * window_size]
        )
        target_ptr.append(len(selected))
    device = static.relations.diversity_order.device
    return MotifTargetWindow(
        target_motif_index=torch.tensor(selected, dtype=torch.long, device=device),
        target_ptr=torch.tensor(target_ptr, dtype=torch.long, device=device),
        epoch=epoch,
        window_size=window_size,
        molecule_ids=static.counts.molecule_ids,
    )
