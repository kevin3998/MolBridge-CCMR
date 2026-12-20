from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Any, Sequence

import torch
from torch import Tensor

from .hierarchy_schema import HierarchicalGraphBatch


@dataclass
class PackedMotifRelations:
    """Sparse, directed motif relations for a packed molecule batch.

    Relation attributes have the fixed order
    ``[jaccard, bond_adjacent, left_contains_right,
    right_contains_left]``.  Rule-derived motif source masks are deliberately
    absent from this contract.
    """

    relation_index: Tensor
    relation_attr: Tensor
    motif_ptr: Tensor
    diversity_order: Tensor
    diversity_ptr: Tensor
    molecule_ids: tuple[str, ...]

    def to(self, device: Any) -> "PackedMotifRelations":
        self.relation_index = self.relation_index.to(device)
        self.relation_attr = self.relation_attr.to(device)
        self.motif_ptr = self.motif_ptr.to(device)
        self.diversity_order = self.diversity_order.to(device)
        self.diversity_ptr = self.diversity_ptr.to(device)
        return self


@dataclass
class MotifTargetWindow:
    """Packed indices of motifs selected for local supervision this epoch."""

    target_motif_index: Tensor
    target_ptr: Tensor
    epoch: int
    window_size: int
    molecule_ids: tuple[str, ...]

    def to(self, device: Any) -> "MotifTargetWindow":
        self.target_motif_index = self.target_motif_index.to(device)
        self.target_ptr = self.target_ptr.to(device)
        return self


def _motif_atom_sets(batch: HierarchicalGraphBatch) -> list[frozenset[int]]:
    atom_index = batch.motif_atom_index.detach().cpu().tolist()
    atom_ptr = batch.motif_atom_ptr.detach().cpu().tolist()
    return [
        frozenset(atom_index[atom_ptr[index] : atom_ptr[index + 1]])
        for index in range(len(atom_ptr) - 1)
    ]


def _undirected_bonds(batch: HierarchicalGraphBatch) -> set[tuple[int, int]]:
    edge_index = batch.graphs.edge_index.detach().cpu()
    bonds: set[tuple[int, int]] = set()
    for left, right in edge_index.t().tolist():
        if left != right:
            bonds.add((min(left, right), max(left, right)))
    return bonds


def _has_cross_bond(
    left: frozenset[int],
    right: frozenset[int],
    bonds: set[tuple[int, int]],
) -> bool:
    for left_atom in left:
        for right_atom in right:
            if left_atom == right_atom:
                continue
            if (min(left_atom, right_atom), max(left_atom, right_atom)) in bonds:
                return True
    return False


def _relation_features(
    left: frozenset[int],
    right: frozenset[int],
    bonds: set[tuple[int, int]],
    *,
    self_relation: bool,
) -> tuple[float, float, float, float]:
    if self_relation:
        return 1.0, 0.0, 0.0, 0.0

    intersection = left & right
    union = left | right
    left_contains_right = right < left
    right_contains_left = left < right
    containment = left_contains_right or right_contains_left
    jaccard = len(intersection) / len(union)
    bond_adjacent = (not containment) and _has_cross_bond(left, right, bonds)
    return (
        float(jaccard),
        float(bond_adjacent),
        float(left_contains_right),
        float(right_contains_left),
    )


def _diversity_order(
    motif_indices: Sequence[int],
    atom_sets: Sequence[frozenset[int]],
) -> list[int]:
    """Greedily order motifs by coverage and set-level structural diversity."""

    remaining = set(motif_indices)
    selected: list[int] = []
    covered: set[int] = set()

    while remaining:
        if not selected:
            choice = min(remaining, key=lambda index: (-len(atom_sets[index]), index))
        else:
            def rank(index: int) -> tuple[float, float, float, int]:
                atoms = atom_sets[index]
                new_coverage = len(atoms - covered)
                max_jaccard = max(
                    len(atoms & atom_sets[chosen]) / len(atoms | atom_sets[chosen])
                    for chosen in selected
                )
                return (-new_coverage, max_jaccard, -len(atoms), index)

            choice = min(remaining, key=rank)
        selected.append(choice)
        covered.update(atom_sets[choice])
        remaining.remove(choice)
    return selected


def build_packed_motif_relations(
    batch: HierarchicalGraphBatch,
) -> PackedMotifRelations:
    """Build deterministic motif relations without reading motif source labels."""

    device = batch.motif_atom_index.device
    motif_ptr = batch.motif_ptr.detach().cpu().tolist()
    if len(motif_ptr) != len(batch.molecule_ids) + 1:
        raise ValueError("motif_ptr does not match the molecule batch")

    atom_sets = _motif_atom_sets(batch)
    if len(atom_sets) != motif_ptr[-1]:
        raise ValueError("motif atom membership does not match motif_ptr")
    if any(not atoms for atoms in atom_sets):
        raise ValueError("empty motifs are not supported")
    if any(motif_ptr[i] == motif_ptr[i + 1] for i in range(len(motif_ptr) - 1)):
        raise ValueError("every molecule must contain at least one motif")

    bonds = _undirected_bonds(batch)
    relation_left: list[int] = []
    relation_right: list[int] = []
    relation_attr: list[tuple[float, float, float, float]] = []
    diversity_order: list[int] = []
    diversity_ptr = [0]

    for molecule_index in range(len(batch.molecule_ids)):
        start, stop = motif_ptr[molecule_index : molecule_index + 2]
        molecule_motifs = list(range(start, stop))
        diversity_order.extend(_diversity_order(molecule_motifs, atom_sets))
        diversity_ptr.append(len(diversity_order))

        for left_index in molecule_motifs:
            for right_index in molecule_motifs:
                features = _relation_features(
                    atom_sets[left_index],
                    atom_sets[right_index],
                    bonds,
                    self_relation=left_index == right_index,
                )
                if left_index == right_index or any(features):
                    relation_left.append(left_index)
                    relation_right.append(right_index)
                    relation_attr.append(features)

    relation_index = torch.tensor(
        [relation_left, relation_right], dtype=torch.long, device=device
    )
    relation_features = torch.tensor(
        relation_attr, dtype=torch.float32, device=device
    ).reshape(-1, 4)
    return PackedMotifRelations(
        relation_index=relation_index,
        relation_attr=relation_features,
        motif_ptr=batch.motif_ptr.clone(),
        diversity_order=torch.tensor(
            diversity_order, dtype=torch.long, device=device
        ),
        diversity_ptr=torch.tensor(diversity_ptr, dtype=torch.long, device=device),
        molecule_ids=tuple(batch.molecule_ids),
    )


def _window_offset(canonical_smiles: str, window_count: int) -> int:
    digest = hashlib.sha256(canonical_smiles.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], byteorder="big") % window_count


def select_motif_target_window(
    relations: PackedMotifRelations,
    batch: HierarchicalGraphBatch,
    *,
    epoch: int,
    window_size: int = 6,
) -> MotifTargetWindow:
    """Select rotating local-supervision targets while retaining all memories."""

    if epoch < 0:
        raise ValueError("epoch must be non-negative")
    if window_size <= 0:
        raise ValueError("window_size must be positive")
    if relations.molecule_ids != tuple(batch.molecule_ids):
        raise ValueError("relation and hierarchy molecule order differs")

    device = relations.diversity_order.device
    diversity_order = relations.diversity_order.detach().cpu().tolist()
    diversity_ptr = relations.diversity_ptr.detach().cpu().tolist()
    selected: list[int] = []
    target_ptr = [0]

    for molecule_index, canonical_smiles in enumerate(batch.graphs.canonical_smiles):
        start, stop = diversity_ptr[molecule_index : molecule_index + 2]
        ordered = diversity_order[start:stop]
        window_count = math.ceil(len(ordered) / window_size)
        window_index = (
            _window_offset(canonical_smiles, window_count) + epoch
        ) % window_count
        selected.extend(
            ordered[window_index * window_size : (window_index + 1) * window_size]
        )
        target_ptr.append(len(selected))

    return MotifTargetWindow(
        target_motif_index=torch.tensor(selected, dtype=torch.long, device=device),
        target_ptr=torch.tensor(target_ptr, dtype=torch.long, device=device),
        epoch=epoch,
        window_size=window_size,
        molecule_ids=relations.molecule_ids,
    )
