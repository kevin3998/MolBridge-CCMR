from __future__ import annotations

import re
from collections import defaultdict
from typing import Dict, Tuple

import numpy as np

from .data_schema import MoleculeRecord
from .smiles_processor import get_primary_smiles

try:
    from rdkit import Chem
    from rdkit.Chem import Crippen, Descriptors, Lipinski, rdMolDescriptors
except Exception:  # pragma: no cover
    Chem = None
    Crippen = Descriptors = Lipinski = rdMolDescriptors = None


DESCRIPTOR_NAMES = [
    "molecular_weight",
    "TPSA",
    "XLogP",
    "HBD",
    "HBA",
    "rotatable_bonds",
    "ring_count",
    "aromatic_ring_count",
    "heteroatom_count",
    "halogen_count",
    "formal_charge",
    "F_count",
    "O_count",
    "N_count",
    "S_count",
    "P_count",
    "B_count",
    "Si_count",
    "Li_count",
    "C_count",
    "large_carbon_framework_flag",
    "high_fluorine_count_flag",
    "fullerene_like_formula_flag",
]


def parse_formula(formula: str | None) -> Dict[str, int]:
    counts: Dict[str, int] = defaultdict(int)
    if not formula:
        return dict(counts)
    for element, count in re.findall(r"([A-Z][a-z]?)(\d*)", str(formula)):
        counts[element] += int(count) if count else 1
    return dict(counts)


def extract_formula_descriptors(formula: str | None) -> Dict[str, float | bool]:
    counts = parse_formula(formula)
    halogen_count = sum(counts.get(e, 0) for e in ("F", "Cl", "Br", "I"))
    heteroatom_count = sum(v for k, v in counts.items() if k not in {"C", "H"})
    c_count = counts.get("C", 0)
    f_count = counts.get("F", 0)
    return {
        "molecular_weight": 0.0,
        "TPSA": 0.0,
        "XLogP": 0.0,
        "HBD": 0.0,
        "HBA": 0.0,
        "rotatable_bonds": 0.0,
        "ring_count": 0.0,
        "aromatic_ring_count": 0.0,
        "heteroatom_count": float(heteroatom_count),
        "halogen_count": float(halogen_count),
        "formal_charge": 0.0,
        "F_count": f_count,
        "O_count": counts.get("O", 0),
        "N_count": counts.get("N", 0),
        "S_count": counts.get("S", 0),
        "P_count": counts.get("P", 0),
        "B_count": counts.get("B", 0),
        "Si_count": counts.get("Si", 0),
        "Li_count": counts.get("Li", 0),
        "C_count": c_count,
        "large_carbon_framework_flag": c_count >= 20,
        "high_fluorine_count_flag": f_count >= 6,
        "fullerene_like_formula_flag": c_count >= 60 and f_count >= 1,
    }


def extract_rdkit_descriptors(smiles: str | None) -> Dict[str, float]:
    if Chem is None or not smiles:
        return {}
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return {}
    atoms = mol.GetAtoms()
    return {
        "molecular_weight": float(Descriptors.MolWt(mol)),
        "TPSA": float(rdMolDescriptors.CalcTPSA(mol)),
        "XLogP": float(Crippen.MolLogP(mol)),
        "HBD": float(Lipinski.NumHDonors(mol)),
        "HBA": float(Lipinski.NumHAcceptors(mol)),
        "rotatable_bonds": float(Lipinski.NumRotatableBonds(mol)),
        "ring_count": float(rdMolDescriptors.CalcNumRings(mol)),
        "aromatic_ring_count": float(rdMolDescriptors.CalcNumAromaticRings(mol)),
        "heteroatom_count": float(sum(1 for atom in atoms if atom.GetSymbol() not in {"C", "H"})),
        "halogen_count": float(sum(1 for atom in atoms if atom.GetSymbol() in {"F", "Cl", "Br", "I"})),
        "formal_charge": float(sum(atom.GetFormalCharge() for atom in atoms)),
    }


def extract_descriptor_vector(record: MoleculeRecord) -> Tuple[np.ndarray, list, Dict[str, float | bool]]:
    values = extract_formula_descriptors(record.formula)
    smiles, _ = get_primary_smiles(record)
    values.update(extract_rdkit_descriptors(smiles))
    if record.molecular_weight is not None:
        values["molecular_weight"] = float(record.molecular_weight)
    if record.tpsa is not None:
        values["TPSA"] = float(record.tpsa)
    if record.xlogp is not None:
        values["XLogP"] = float(record.xlogp)
    if record.charge is not None:
        values["formal_charge"] = float(record.charge)
    vector = np.array([float(values.get(name, 0.0)) for name in DESCRIPTOR_NAMES], dtype=np.float32)
    return vector, list(DESCRIPTOR_NAMES), values
