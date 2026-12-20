from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import torch
from torch import Tensor

from .stage1b_pretraining import Stage1BCollator
from .stage1b_v2_motif_relations import MotifTargetWindow, PackedMotifRelations
from .stage1b_v2_optimized_data import STATIC_FIELD_REGISTRY
from .stage1b_v2_static_supervision import PackedMotifSupervisionCounts


@dataclass
class Stage1BV2OptimizedBatch:
    hierarchy: Any
    relations: PackedMotifRelations
    corrupted_hierarchy: Any | None
    corrupted_relations: PackedMotifRelations | None
    corruption_indices: Tensor
    molecule_targets: dict[str, Tensor]
    motif_counts: PackedMotifSupervisionCounts
    target_window: MotifTargetWindow
    descriptor_mean: Tensor
    descriptor_std: Tensor
    target_window_epoch: int

    @property
    def targets(self) -> dict[str, Tensor]:
        return self.molecule_targets

    def to(self, device: Any) -> "Stage1BV2OptimizedBatch":
        self.hierarchy.to(device)
        self.relations.to(device)
        if self.corrupted_hierarchy is not None:
            self.corrupted_hierarchy.to(device)
        if self.corrupted_relations is not None:
            self.corrupted_relations.to(device)
        self.corruption_indices = self.corruption_indices.to(device)
        self.molecule_targets = {
            key: value.to(device) for key, value in self.molecule_targets.items()
        }
        self.motif_counts.to(device)
        self.target_window.to(device)
        self.descriptor_mean = self.descriptor_mean.to(device)
        self.descriptor_std = self.descriptor_std.to(device)
        return self


def _pack_relations(
    records: Sequence[Mapping[str, Any]],
    hierarchy: Any,
    *,
    prefix: str,
) -> PackedMotifRelations:
    relation_indices = []
    relation_attributes = []
    diversity_orders = []
    diversity_ptr = [0]
    motif_offset = 0
    for record in records:
        relation_index = record[f"{prefix}static_relation_index"]
        relation_attr = record[f"{prefix}static_relation_attr"]
        diversity_order = record[f"{prefix}static_diversity_order"]
        motif_count = int(diversity_order.numel())
        if relation_index.shape[0] != 2 or relation_attr.shape != (
            relation_index.shape[1],
            4,
        ):
            raise ValueError("invalid static motif relation tensors")
        if motif_count <= 0:
            raise ValueError("every optimized molecule must contain a motif")
        if relation_index.numel() and (
            int(relation_index.min()) < 0 or int(relation_index.max()) >= motif_count
        ):
            raise ValueError("static relation index is outside the local motif range")
        relation_indices.append(relation_index.to(dtype=torch.long) + motif_offset)
        relation_attributes.append(relation_attr.to(dtype=torch.float32))
        diversity_orders.append(diversity_order.to(dtype=torch.long) + motif_offset)
        motif_offset += motif_count
        diversity_ptr.append(motif_offset)
    if motif_offset != int(hierarchy.motif_ptr[-1]):
        raise ValueError("static motif count differs from packed hierarchy")
    return PackedMotifRelations(
        relation_index=torch.cat(relation_indices, dim=1),
        relation_attr=torch.cat(relation_attributes, dim=0),
        motif_ptr=hierarchy.motif_ptr.clone(),
        diversity_order=torch.cat(diversity_orders),
        diversity_ptr=torch.tensor(diversity_ptr, dtype=torch.long),
        molecule_ids=tuple(hierarchy.molecule_ids),
    )


def _pack_counts(
    records: Sequence[Mapping[str, Any]],
    hierarchy: Any,
) -> PackedMotifSupervisionCounts:
    return PackedMotifSupervisionCounts(
        atom_counts=torch.cat(
            [record["static_motif_atom_counts"] for record in records], dim=0
        ).to(dtype=torch.int32),
        bond_counts=torch.cat(
            [record["static_motif_bond_counts"] for record in records], dim=0
        ).to(dtype=torch.int32),
        bond_mask=torch.cat(
            [record["static_motif_bond_mask"] for record in records], dim=0
        ).to(dtype=torch.bool),
        structural_counts=torch.cat(
            [record["static_motif_structural_counts"] for record in records], dim=0
        ).to(dtype=torch.int32),
        motif_ptr=hierarchy.motif_ptr.clone(),
        molecule_ids=tuple(hierarchy.molecule_ids),
    )


def _select_target_window(
    records: Sequence[Mapping[str, Any]],
    relations: PackedMotifRelations,
    *,
    epoch: int,
    window_size: int,
) -> MotifTargetWindow:
    selected = []
    target_ptr = [0]
    diversity_ptr = relations.diversity_ptr.tolist()
    diversity_order = relations.diversity_order.tolist()
    for molecule_index, record in enumerate(records):
        start, stop = diversity_ptr[molecule_index : molecule_index + 2]
        ordered = diversity_order[start:stop]
        window_count = math.ceil(len(ordered) / window_size)
        base = int(record["static_target_base_window"])
        window_index = (base + epoch) % window_count
        selected.extend(
            ordered[window_index * window_size : (window_index + 1) * window_size]
        )
        target_ptr.append(len(selected))
    return MotifTargetWindow(
        target_motif_index=torch.tensor(selected, dtype=torch.long),
        target_ptr=torch.tensor(target_ptr, dtype=torch.long),
        epoch=epoch,
        window_size=window_size,
        molecule_ids=relations.molecule_ids,
    )


class Stage1BV2OptimizedCollator:
    def __init__(
        self,
        descriptor_mean: Tensor,
        descriptor_std: Tensor,
        *,
        target_window_size: int = 6,
    ):
        if target_window_size != 6:
            raise ValueError("optimized Stage 1B-v2 fixes target_window_size=6")
        self._base = Stage1BCollator(descriptor_mean, descriptor_std)
        self.target_window_size = target_window_size
        self._target_window_epoch = 0

    @property
    def target_window_epoch(self) -> int:
        return self._target_window_epoch

    def set_target_window_epoch(self, epoch: int) -> None:
        if epoch < 0:
            raise ValueError("target-window epoch must be non-negative")
        self._target_window_epoch = int(epoch)

    def __call__(
        self, records: Sequence[Mapping[str, Any]]
    ) -> Stage1BV2OptimizedBatch:
        if not records:
            raise ValueError("Stage1BV2OptimizedCollator requires records")
        for record in records:
            missing = set(STATIC_FIELD_REGISTRY) - record.keys()
            if missing:
                raise KeyError(
                    f"record lacks static execution fields: {sorted(missing)}"
                )
        base = self._base(records)
        relations = _pack_relations(records, base.hierarchy, prefix="")
        motif_counts = _pack_counts(records, base.hierarchy)
        target_window = _select_target_window(
            records,
            relations,
            epoch=self._target_window_epoch,
            window_size=self.target_window_size,
        )
        corrupted_records = [
            record for record in records if bool(record["corruption_available"])
        ]
        corrupted_relations = None
        if base.corrupted_hierarchy is not None:
            corrupted_relations = _pack_relations(
                corrupted_records,
                base.corrupted_hierarchy,
                prefix="corrupted_",
            )
        return Stage1BV2OptimizedBatch(
            hierarchy=base.hierarchy,
            relations=relations,
            corrupted_hierarchy=base.corrupted_hierarchy,
            corrupted_relations=corrupted_relations,
            corruption_indices=base.corruption_indices,
            molecule_targets=base.targets,
            motif_counts=motif_counts,
            target_window=target_window,
            descriptor_mean=base.descriptor_mean,
            descriptor_std=base.descriptor_std,
            target_window_epoch=self._target_window_epoch,
        )
