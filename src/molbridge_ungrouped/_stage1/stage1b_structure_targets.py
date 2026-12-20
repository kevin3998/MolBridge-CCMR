from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from .data_schema import MolecularGraph
from .hierarchical_motif_builder import (
    MOTIF_SOURCE_BRICS,
    MOTIF_SOURCE_HETEROATOM,
    MOTIF_SOURCE_RING,
)
from .hierarchy_schema import MotifBuildResult

from rdkit import Chem
from rdkit.Chem import Crippen, Descriptors, Lipinski, rdFingerprintGenerator, rdMolDescriptors


ATOM_FEATURE_CARDINALITIES = (119, 4, 12, 12, 10, 6, 6, 2, 2)
BOND_FEATURE_CARDINALITIES = (5, 6, 2)
MOTIF_SOURCE_BITS = (
    MOTIF_SOURCE_BRICS,
    MOTIF_SOURCE_RING,
    MOTIF_SOURCE_HETEROATOM,
)
MOTIF_SIZE_BINS = 8
MORGAN_BITS = 512


@dataclass(frozen=True)
class StructureTargets:
    atom_histogram: Tensor
    atom_count: Tensor
    bond_histogram: Tensor
    bond_count: Tensor
    bond_histogram_mask: Tensor
    motif_presence: Tensor
    motif_log_counts: Tensor
    motif_coverage: Tensor
    motif_size_histogram: Tensor
    descriptors: Tensor
    morgan_fingerprint: Tensor

    def to_tensor_dict(self) -> dict[str, Tensor]:
        return {
            field: getattr(self, field)
            for field in self.__dataclass_fields__
        }


def _categorical_histograms(values: Tensor, cardinalities: tuple[int, ...]) -> Tensor:
    if values.ndim != 2 or values.shape[1] != len(cardinalities):
        raise ValueError("Categorical feature tensor does not match registered cardinalities.")
    histograms = []
    for field, cardinality in enumerate(cardinalities):
        histogram = torch.bincount(values[:, field], minlength=cardinality).float()
        histograms.append(histogram / histogram.sum().clamp_min(1))
    return torch.cat(histograms)


def _motif_size_bin(size: int) -> int:
    if size <= 4:
        return size - 1
    if size <= 6:
        return 4
    if size <= 10:
        return 5
    if size <= 20:
        return 6
    return 7


def _descriptor_tensor(mol) -> Tensor:
    formal_charge = sum(atom.GetFormalCharge() for atom in mol.GetAtoms())
    values = (
        Descriptors.MolWt(mol),
        rdMolDescriptors.CalcTPSA(mol),
        Crippen.MolLogP(mol),
        float(Lipinski.NumHDonors(mol)),
        float(Lipinski.NumHAcceptors(mol)),
        float(Lipinski.NumRotatableBonds(mol)),
        float(rdMolDescriptors.CalcNumRings(mol)),
        float(rdMolDescriptors.CalcFractionCSP3(mol)),
        float(formal_charge),
        float(mol.GetNumHeavyAtoms()),
    )
    return torch.tensor(values, dtype=torch.float32)


def _morgan_tensor(mol) -> Tensor:
    fingerprint = rdFingerprintGenerator.GetMorganGenerator(
        radius=2, fpSize=MORGAN_BITS
    ).GetFingerprint(mol)
    values = torch.zeros(MORGAN_BITS, dtype=torch.float32)
    on_bits = list(fingerprint.GetOnBits())
    if on_bits:
        values[torch.tensor(on_bits, dtype=torch.long)] = 1.0
    return values


def build_structure_targets(
    graph: MolecularGraph,
    motifs: MotifBuildResult,
) -> StructureTargets:
    if not motifs.ok or motifs.graph is None or motifs.molecule_id != graph.molecule_id:
        raise ValueError("Structure targets require a matching successful motif result.")
    mol = Chem.MolFromSmiles(graph.canonical_smiles)
    if mol is None or mol.GetNumAtoms() != graph.x.shape[0]:
        raise ValueError("Structure target RDKit graph does not match MolecularGraph.")

    atom_histogram = _categorical_histograms(graph.x, ATOM_FEATURE_CARDINALITIES)
    undirected_bonds = graph.edge_attr[::2]
    has_bonds = undirected_bonds.shape[0] > 0
    bond_histogram = (
        _categorical_histograms(undirected_bonds, BOND_FEATURE_CARDINALITIES)
        if has_bonds
        else torch.zeros(sum(BOND_FEATURE_CARDINALITIES), dtype=torch.float32)
    )

    counts = []
    coverages = []
    num_atoms = graph.x.shape[0]
    for source in MOTIF_SOURCE_BITS:
        selected = [motif for motif in motifs.motifs if motif.source_mask & source]
        counts.append(float(len(selected)))
        covered = set(index for motif in selected for index in motif.atom_indices)
        coverages.append(float(len(covered) / num_atoms))
    count_tensor = torch.tensor(counts, dtype=torch.float32)
    size_histogram = torch.zeros(MOTIF_SIZE_BINS, dtype=torch.float32)
    for motif in motifs.motifs:
        size_histogram[_motif_size_bin(len(motif.atom_indices))] += 1
    size_histogram /= size_histogram.sum().clamp_min(1)

    return StructureTargets(
        atom_histogram=atom_histogram,
        atom_count=torch.tensor([float(num_atoms)], dtype=torch.float32),
        bond_histogram=bond_histogram,
        bond_count=torch.tensor([float(undirected_bonds.shape[0])], dtype=torch.float32),
        bond_histogram_mask=torch.tensor([has_bonds], dtype=torch.bool),
        motif_presence=(count_tensor > 0).float(),
        motif_log_counts=torch.log1p(count_tensor),
        motif_coverage=torch.tensor(coverages, dtype=torch.float32),
        motif_size_histogram=size_histogram,
        descriptors=_descriptor_tensor(mol),
        morgan_fingerprint=_morgan_tensor(mol),
    )
