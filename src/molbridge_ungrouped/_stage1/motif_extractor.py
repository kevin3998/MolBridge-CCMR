from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

from .data_schema import MoleculeRecord
from .descriptor_extractor import parse_formula

try:
    from rdkit import Chem
except Exception:  # pragma: no cover
    Chem = None


@dataclass
class StructureFacts:
    molecule_id: str
    motifs: List[str] = field(default_factory=list)
    heteroatoms: List[str] = field(default_factory=list)
    formula_flags: List[str] = field(default_factory=list)
    element_counts: Dict[str, int] = field(default_factory=dict)
    descriptor_facts: Dict[str, float | int | bool] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "molecule_id": self.molecule_id,
            "motifs": self.motifs,
            "heteroatoms": self.heteroatoms,
            "formula_flags": self.formula_flags,
            "element_counts": self.element_counts,
            "descriptor_facts": self.descriptor_facts,
        }


SMARTS_PATTERNS = {
    "nitrile": "[C]#N",
    "ether": "[OD2]([#6])[#6]",
    "cyclic ether": "[OD2;r]([#6])[#6]",
    "carbonate": "O=C(O*)O*",
    "ester": "C(=O)O[#6]",
    "phosphate": "P(=O)(O)(O)",
    "sulfone": "S(=O)(=O)",
    "sulfoxide": "S(=O)",
    "boron-containing motif": "[B]",
    "silicon-containing motif": "[Si]",
    "aromatic ring": "a1aaaaa1",
    "fluoroalkyl or aryl fluoride": "[#6]-F",
}


def _unique_sorted(values):
    return sorted(set(v for v in values if v))


def _extract_rdkit_motifs(smiles: str | None) -> tuple[list[str], list[str], dict]:
    if Chem is None or not smiles:
        return [], [], {}
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return [], [], {}
    motifs = []
    for motif, smarts in SMARTS_PATTERNS.items():
        patt = Chem.MolFromSmarts(smarts)
        if patt is not None and mol.HasSubstructMatch(patt):
            motifs.append(motif)
    heteroatoms = _unique_sorted(atom.GetSymbol() for atom in mol.GetAtoms() if atom.GetSymbol() not in {"C", "H"})
    descriptor_facts = {
        "ring_count": int(mol.GetRingInfo().NumRings()),
        "num_atoms": int(mol.GetNumAtoms()),
    }
    return _unique_sorted(motifs), heteroatoms, descriptor_facts


def _fallback_motifs(smiles: str | None) -> list[str]:
    if not smiles:
        return []
    motifs = []
    text = str(smiles)
    if "C#N" in text or "N#C" in text:
        motifs.append("nitrile")
    if "O" in text and "1" in text:
        motifs.append("cyclic ether")
    elif "O" in text:
        motifs.append("ether")
    if "P" in text:
        motifs.append("phosphate")
    if "S(=O)(=O)" in text:
        motifs.append("sulfone")
    if "B" in text:
        motifs.append("boron-containing motif")
    if "Si" in text:
        motifs.append("silicon-containing motif")
    if "F" in text:
        motifs.append("fluoroalkyl or aryl fluoride")
    return _unique_sorted(motifs)


def _formula_flags(counts: Dict[str, int]) -> list[str]:
    flags = []
    if counts.get("C", 0) >= 20:
        flags.append("large carbon framework")
    if counts.get("F", 0) >= 6:
        flags.append("high fluorine atom count")
    if counts.get("C", 0) >= 60 and counts.get("F", 0) >= 1:
        flags.append("fullerene-like carbon cage")
        flags.append("large fluorinated carbon framework")
    if set(counts).issubset({"C", "H"}) and counts.get("C", 0) > 0:
        flags.append("simple hydrocarbon")
    return flags


def extract_structure_facts(record: MoleculeRecord) -> StructureFacts:
    counts = parse_formula(record.formula)
    smiles = record.primary_smiles or record.canonical_smiles or record.isomeric_smiles or record.smiles or record.pubchem_smiles
    motifs, heteroatoms, descriptor_facts = _extract_rdkit_motifs(smiles)
    if not motifs:
        motifs = _fallback_motifs(smiles)
    if not heteroatoms:
        heteroatoms = _unique_sorted(e for e in counts if e not in {"C", "H"})
    if "F" in counts and "fluoroalkyl or aryl fluoride" not in motifs and smiles:
        motifs.append("fluoroalkyl or aryl fluoride")
    return StructureFacts(
        molecule_id=record.molecule_id,
        motifs=_unique_sorted(motifs),
        heteroatoms=heteroatoms,
        formula_flags=_formula_flags(counts),
        element_counts=counts,
        descriptor_facts=descriptor_facts,
    )
