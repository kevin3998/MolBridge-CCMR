from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from enum import Enum
from itertools import combinations
from typing import Callable

from rdkit import Chem, rdBase

from .data_schema import MolecularGraph
from .graph_builder import build_molecular_graph


class GraphCorruptionStatus(str, Enum):
    OK = "ok"
    NO_VALID_CORRUPTION = "no_valid_corruption"


@dataclass(frozen=True)
class GraphCorruptionResult:
    status: GraphCorruptionStatus
    molecule_id: str
    corrupted_graph: MolecularGraph | None = None
    corruption_type: str | None = None
    attempts: int = 0

    @property
    def ok(self) -> bool:
        return self.status is GraphCorruptionStatus.OK


def _seed(smiles: str) -> int:
    return int(hashlib.sha256(smiles.encode("utf-8")).hexdigest()[:16], 16)


def _validate_candidate(
    candidate,
    original: MolecularGraph,
    original_atomic_numbers: tuple[int, ...],
) -> MolecularGraph | None:
    try:
        with rdBase.BlockLogs():
            Chem.SanitizeMol(candidate)
    except Exception:
        return None
    if len(Chem.GetMolFrags(candidate)) != 1 or candidate.GetNumAtoms() != len(
        original_atomic_numbers
    ):
        return None
    candidate_atomic_numbers = tuple(sorted(atom.GetAtomicNum() for atom in candidate.GetAtoms()))
    if candidate_atomic_numbers != original_atomic_numbers:
        return None
    smiles = Chem.MolToSmiles(candidate, canonical=True, isomericSmiles=True)
    if smiles == original.canonical_smiles:
        return None
    result = build_molecular_graph(smiles, molecule_id=f"{original.molecule_id}__corrupted")
    if not result.ok or result.graph is None:
        return None
    return result.graph


def _bond_order_proposals(mol) -> list[Callable[[], object]]:
    proposals: list[Callable[[], object]] = []
    target_types = (Chem.BondType.SINGLE, Chem.BondType.DOUBLE, Chem.BondType.TRIPLE)
    for bond in mol.GetBonds():
        if bond.GetIsAromatic():
            continue
        bond_index = bond.GetIdx()
        current = bond.GetBondType()
        for target in target_types:
            if target == current:
                continue

            def proposal(index=bond_index, bond_type=target):
                editable = Chem.RWMol(Chem.Mol(mol))
                editable.GetBondWithIdx(index).SetBondType(bond_type)
                return editable.GetMol()

            proposals.append(proposal)
    return proposals


def _rewiring_proposals(mol) -> list[Callable[[], object]]:
    bonds = [
        bond
        for bond in mol.GetBonds()
        if bond.GetBondType() == Chem.BondType.SINGLE
        and not bond.GetIsAromatic()
        and not bond.IsInRing()
    ]
    proposals: list[Callable[[], object]] = []
    for first, second in combinations(bonds, 2):
        a, b = first.GetBeginAtomIdx(), first.GetEndAtomIdx()
        c, d = second.GetBeginAtomIdx(), second.GetEndAtomIdx()
        if len({a, b, c, d}) != 4:
            continue
        for new_edges in (((a, c), (b, d)), ((a, d), (b, c))):
            if any(mol.GetBondBetweenAtoms(*edge) is not None for edge in new_edges):
                continue

            def proposal(
                old_edges=((a, b), (c, d)),
                replacements=new_edges,
            ):
                editable = Chem.RWMol(Chem.Mol(mol))
                for begin, end in old_edges:
                    editable.RemoveBond(begin, end)
                for begin, end in replacements:
                    editable.AddBond(begin, end, Chem.BondType.SINGLE)
                return editable.GetMol()

            proposals.append(proposal)
    return proposals


def generate_valid_graph_corruption(
    graph: MolecularGraph,
    *,
    max_attempts: int = 32,
) -> GraphCorruptionResult:
    if max_attempts <= 0:
        raise ValueError("max_attempts must be positive.")
    mol = Chem.MolFromSmiles(graph.canonical_smiles)
    if mol is None:
        return GraphCorruptionResult(
            GraphCorruptionStatus.NO_VALID_CORRUPTION, graph.molecule_id
        )
    original_atomic_numbers = tuple(sorted(atom.GetAtomicNum() for atom in mol.GetAtoms()))
    groups = (
        ("bond_order_change", _bond_order_proposals(mol)),
        ("degree_preserving_rewire", _rewiring_proposals(mol)),
    )
    rng = random.Random(_seed(graph.canonical_smiles))
    attempts = 0
    for corruption_type, proposals in groups:
        rng.shuffle(proposals)
        for proposal in proposals:
            if attempts >= max_attempts:
                return GraphCorruptionResult(
                    GraphCorruptionStatus.NO_VALID_CORRUPTION,
                    graph.molecule_id,
                    attempts=attempts,
                )
            attempts += 1
            corrupted = _validate_candidate(
                proposal(), graph, original_atomic_numbers
            )
            if corrupted is not None:
                return GraphCorruptionResult(
                    GraphCorruptionStatus.OK,
                    graph.molecule_id,
                    corrupted_graph=corrupted,
                    corruption_type=corruption_type,
                    attempts=attempts,
                )
    return GraphCorruptionResult(
        GraphCorruptionStatus.NO_VALID_CORRUPTION,
        graph.molecule_id,
        attempts=attempts,
    )
