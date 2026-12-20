from __future__ import annotations

from collections.abc import Sequence

import torch

from .data_schema import MolecularGraph
from .graph_builder import collate_graphs
from .hierarchy_schema import (
    HierarchicalGraphBatch,
    HierarchicalMotif,
    MotifBuildResult,
    MotifBuildStatus,
)

try:
    from rdkit import Chem
    from rdkit.Chem import BRICS
except Exception:  # pragma: no cover - explicit dependency failure path
    Chem = None
    BRICS = None

try:
    from ogb.utils.features import atom_to_feature_vector
except Exception:  # pragma: no cover - explicit dependency failure path
    atom_to_feature_vector = None


MOTIF_SOURCE_BRICS = 1
MOTIF_SOURCE_RING = 2
MOTIF_SOURCE_HETEROATOM = 4
DEFAULT_MAX_MOTIFS = 512


def _failure(
    status: MotifBuildStatus,
    molecule_id: str,
    error: str,
    *,
    graph: MolecularGraph | None = None,
    raw_motif_count: int = 0,
) -> MotifBuildResult:
    return MotifBuildResult(
        status=status,
        molecule_id=molecule_id,
        graph=graph,
        error=error,
        raw_motif_count=raw_motif_count,
    )


def _brics_fragments(mol) -> list[tuple[set[int], int]]:
    bonds = sorted(
        {tuple(sorted(atom_pair)) for atom_pair, _labels in BRICS.FindBRICSBonds(mol)}
    )
    if not bonds:
        return [(set(range(mol.GetNumAtoms())), MOTIF_SOURCE_BRICS)]
    editable = Chem.RWMol(mol)
    for begin, end in bonds:
        editable.RemoveBond(begin, end)
    fragments = Chem.GetMolFrags(editable.GetMol(), asMols=False, sanitizeFrags=False)
    return [(set(int(index) for index in fragment), MOTIF_SOURCE_BRICS) for fragment in fragments]


def _ring_systems(mol) -> list[tuple[set[int], int]]:
    systems = [set(int(index) for index in ring) for ring in Chem.GetSymmSSSR(mol)]
    merged: list[set[int]] = []
    for ring in systems:
        overlapping = [index for index, system in enumerate(merged) if system & ring]
        if not overlapping:
            merged.append(set(ring))
            continue
        combined = set(ring)
        for index in reversed(overlapping):
            combined.update(merged.pop(index))
        changed = True
        while changed:
            changed = False
            for index in range(len(merged) - 1, -1, -1):
                if merged[index] & combined:
                    combined.update(merged.pop(index))
                    changed = True
        merged.append(combined)
    return [(system, MOTIF_SOURCE_RING) for system in merged]


def _heteroatom_neighborhoods(mol) -> list[tuple[set[int], int]]:
    motifs: list[tuple[set[int], int]] = []
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() in (1, 6):
            continue
        indices = {atom.GetIdx()}
        indices.update(
            neighbor.GetIdx()
            for neighbor in atom.GetNeighbors()
            if neighbor.GetAtomicNum() != 1
        )
        motifs.append((indices, MOTIF_SOURCE_HETEROATOM))
    return motifs


def build_hierarchical_motifs(
    graph: MolecularGraph | None,
    *,
    max_motifs: int = DEFAULT_MAX_MOTIFS,
) -> MotifBuildResult:
    molecule_id = graph.molecule_id if isinstance(graph, MolecularGraph) else "unknown"
    if Chem is None or BRICS is None or atom_to_feature_vector is None:
        return _failure(
            MotifBuildStatus.RDKIT_UNAVAILABLE,
            molecule_id,
            "RDKit and OGB are required for hierarchical motif construction.",
            graph=graph,
        )
    if not isinstance(graph, MolecularGraph):
        return _failure(
            MotifBuildStatus.MOTIF_ENCODING_FAILED,
            molecule_id,
            "A valid MolecularGraph is required.",
        )
    try:
        mol = Chem.MolFromSmiles(graph.canonical_smiles)
        if mol is None:
            raise ValueError("canonical SMILES could not be reparsed")
        expected = torch.tensor(
            [atom_to_feature_vector(atom) for atom in mol.GetAtoms()],
            dtype=torch.long,
        )
        if expected.shape != graph.x.shape or not torch.equal(expected, graph.x.cpu()):
            return _failure(
                MotifBuildStatus.ATOM_MAPPING_MISMATCH,
                molecule_id,
                "RDKit/OGB atom order does not match the Stage 1A graph.",
                graph=graph,
            )

        raw = _brics_fragments(mol) + _ring_systems(mol) + _heteroatom_neighborhoods(mol)
        if len(raw) > max_motifs:
            return _failure(
                MotifBuildStatus.UNSUPPORTED_OVERSIZED_MOTIF_SET,
                molecule_id,
                f"Graph generated {len(raw)} motifs; the explicit limit is {max_motifs}.",
                graph=graph,
                raw_motif_count=len(raw),
            )

        merged: dict[tuple[int, ...], int] = {}
        for atom_set, source in raw:
            atom_indices = tuple(sorted(atom_set))
            if not atom_indices:
                continue
            merged[atom_indices] = merged.get(atom_indices, 0) | source
        motifs = tuple(
            HierarchicalMotif(atom_indices=atom_indices, source_mask=merged[atom_indices])
            for atom_indices in sorted(
                merged,
                key=lambda indices: (indices[0], len(indices), indices),
            )
        )
        if not motifs:
            raise ValueError("motif construction produced an empty motif set")
    except Exception as exc:
        return _failure(
            MotifBuildStatus.MOTIF_ENCODING_FAILED,
            molecule_id,
            f"Hierarchical motif construction failed: {exc}",
            graph=graph,
        )

    return MotifBuildResult(
        status=MotifBuildStatus.OK,
        molecule_id=molecule_id,
        motifs=motifs,
        graph=graph,
        raw_motif_count=len(raw),
    )


def collate_hierarchical_graphs(
    results: Sequence[MotifBuildResult],
) -> HierarchicalGraphBatch:
    if not results:
        raise ValueError("collate_hierarchical_graphs requires at least one result.")
    for result in results:
        if not result.ok or result.graph is None:
            raise ValueError(
                f"Cannot collate molecule {result.molecule_id!r}: {result.status.value}."
            )

    graph_batch = collate_graphs([result.graph for result in results if result.graph is not None])
    motif_atom_index: list[int] = []
    motif_atom_ptr = [0]
    motif_batch: list[int] = []
    motif_ptr = [0]
    motif_source_mask: list[int] = []
    atom_offset = 0
    motif_count = 0
    for graph_index, result in enumerate(results):
        assert result.graph is not None
        for motif in result.motifs:
            motif_atom_index.extend(atom_offset + index for index in motif.atom_indices)
            motif_atom_ptr.append(len(motif_atom_index))
            motif_batch.append(graph_index)
            motif_source_mask.append(motif.source_mask)
            motif_count += 1
        motif_ptr.append(motif_count)
        atom_offset += result.graph.x.shape[0]

    return HierarchicalGraphBatch(
        graphs=graph_batch,
        motif_atom_index=torch.tensor(motif_atom_index, dtype=torch.long),
        motif_atom_ptr=torch.tensor(motif_atom_ptr, dtype=torch.long),
        motif_batch=torch.tensor(motif_batch, dtype=torch.long),
        motif_ptr=torch.tensor(motif_ptr, dtype=torch.long),
        motif_source_mask=torch.tensor(motif_source_mask, dtype=torch.long),
    )
