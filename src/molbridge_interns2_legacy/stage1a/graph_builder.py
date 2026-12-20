from __future__ import annotations

from typing import Sequence

import torch

from ..data_schema import (
    GraphBuildResult,
    GraphBuildStatus,
    MolecularGraph,
    MolecularGraphBatch,
)

try:  # dependency failure is reported as data, never replaced with a fake graph
    from rdkit import Chem
except Exception:  # pragma: no cover - exercised through dependency monkeypatching
    Chem = None

try:
    from ogb.utils.features import atom_to_feature_vector, bond_to_feature_vector
except Exception:  # pragma: no cover - handled by the same explicit failure path
    atom_to_feature_vector = None
    bond_to_feature_vector = None


ATOM_FEATURE_DIM = 9
BOND_FEATURE_DIM = 3
DEFAULT_MAX_ATOMS = 256


def _failure(
    status: GraphBuildStatus,
    molecule_id: str,
    *,
    error: str,
    num_atoms: int | None = None,
) -> GraphBuildResult:
    return GraphBuildResult(
        status=status,
        molecule_id=molecule_id,
        error=error,
        num_atoms=num_atoms,
    )


def build_molecular_graph(
    smiles: str | None,
    *,
    molecule_id: str = "molecule",
    max_atoms: int = DEFAULT_MAX_ATOMS,
) -> GraphBuildResult:
    if smiles is None or not str(smiles).strip():
        return _failure(
            GraphBuildStatus.MISSING_SMILES,
            molecule_id,
            error="SMILES is missing or blank.",
        )
    if Chem is None or atom_to_feature_vector is None or bond_to_feature_vector is None:
        return _failure(
            GraphBuildStatus.RDKIT_UNAVAILABLE,
            molecule_id,
            error="RDKit and OGB molecular features are required; no fallback graph is allowed.",
        )

    raw_smiles = str(smiles).strip()
    mol = Chem.MolFromSmiles(raw_smiles)
    if mol is None:
        return _failure(
            GraphBuildStatus.RDKIT_PARSE_FAILED,
            molecule_id,
            error=f"RDKit could not parse SMILES: {raw_smiles}",
        )
    if len(Chem.GetMolFrags(mol)) != 1:
        return _failure(
            GraphBuildStatus.UNSUPPORTED_MULTICOMPONENT,
            molecule_id,
            error="Route B additive graphs must contain exactly one connected component.",
            num_atoms=mol.GetNumAtoms(),
        )

    canonical_smiles = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
    canonical_mol = Chem.MolFromSmiles(canonical_smiles)
    if canonical_mol is None:  # defensive: canonical RDKit output should always reparse
        return _failure(
            GraphBuildStatus.RDKIT_PARSE_FAILED,
            molecule_id,
            error="RDKit canonical SMILES could not be reparsed.",
        )
    num_atoms = canonical_mol.GetNumAtoms()
    if num_atoms > max_atoms:
        return _failure(
            GraphBuildStatus.UNSUPPORTED_OVERSIZED_GRAPH,
            molecule_id,
            error=f"Graph has {num_atoms} atoms; the explicit limit is {max_atoms}.",
            num_atoms=num_atoms,
        )

    try:
        x = torch.tensor(
            [atom_to_feature_vector(atom) for atom in canonical_mol.GetAtoms()],
            dtype=torch.long,
        )
        edges: list[tuple[int, int]] = []
        edge_features: list[list[int]] = []
        for bond in canonical_mol.GetBonds():
            begin = bond.GetBeginAtomIdx()
            end = bond.GetEndAtomIdx()
            feature = bond_to_feature_vector(bond)
            edges.extend(((begin, end), (end, begin)))
            edge_features.extend((feature, feature))
        edge_index = (
            torch.tensor(edges, dtype=torch.long).t().contiguous()
            if edges
            else torch.empty((2, 0), dtype=torch.long)
        )
        edge_attr = (
            torch.tensor(edge_features, dtype=torch.long)
            if edge_features
            else torch.empty((0, BOND_FEATURE_DIM), dtype=torch.long)
        )
    except Exception as exc:
        return _failure(
            GraphBuildStatus.FEATURE_ENCODING_FAILED,
            molecule_id,
            error=f"OGB feature encoding failed: {exc}",
            num_atoms=num_atoms,
        )

    graph = MolecularGraph(
        x=x,
        edge_index=edge_index,
        edge_attr=edge_attr,
        molecule_id=molecule_id,
        canonical_smiles=canonical_smiles,
        net_charge=sum(atom.GetFormalCharge() for atom in canonical_mol.GetAtoms()),
    )
    return GraphBuildResult(
        status=GraphBuildStatus.OK,
        molecule_id=molecule_id,
        graph=graph,
        num_atoms=num_atoms,
    )


def collate_graphs(
    graphs: Sequence[MolecularGraph | GraphBuildResult],
) -> MolecularGraphBatch:
    if not graphs:
        raise ValueError("collate_graphs requires at least one valid graph.")

    unpacked: list[MolecularGraph] = []
    for item in graphs:
        if isinstance(item, GraphBuildResult):
            if not item.ok or item.graph is None:
                raise ValueError(
                    f"Cannot collate molecule {item.molecule_id!r}: {item.status.value}."
                )
            unpacked.append(item.graph)
        elif isinstance(item, MolecularGraph):
            unpacked.append(item)
        else:
            raise TypeError(f"Unsupported graph item: {type(item).__name__}")

    atom_parts: list[torch.Tensor] = []
    edge_parts: list[torch.Tensor] = []
    edge_attr_parts: list[torch.Tensor] = []
    atom_batch: list[torch.Tensor] = []
    ptr = [0]
    atom_offset = 0
    for graph_index, graph in enumerate(unpacked):
        num_atoms = graph.x.shape[0]
        atom_parts.append(graph.x)
        atom_batch.append(torch.full((num_atoms,), graph_index, dtype=torch.long))
        if graph.edge_index.numel():
            edge_parts.append(graph.edge_index + atom_offset)
            edge_attr_parts.append(graph.edge_attr)
        atom_offset += num_atoms
        ptr.append(atom_offset)

    return MolecularGraphBatch(
        x=torch.cat(atom_parts, dim=0),
        edge_index=(
            torch.cat(edge_parts, dim=1)
            if edge_parts
            else torch.empty((2, 0), dtype=torch.long)
        ),
        edge_attr=(
            torch.cat(edge_attr_parts, dim=0)
            if edge_attr_parts
            else torch.empty((0, BOND_FEATURE_DIM), dtype=torch.long)
        ),
        batch=torch.cat(atom_batch, dim=0),
        ptr=torch.tensor(ptr, dtype=torch.long),
        molecule_ids=tuple(graph.molecule_id for graph in unpacked),
        canonical_smiles=tuple(graph.canonical_smiles for graph in unpacked),
        net_charges=torch.tensor([graph.net_charge for graph in unpacked], dtype=torch.long),
    )
