"""RDKit-only structural descriptors; no language-model fallback."""
from __future__ import annotations
import math
from rdkit import Chem
from .facts import build_structure_fact_registry


def compute_descriptors(smiles: str) -> dict[str, float]:
    """Compute registered descriptors with their exact training fact identities.

    Uses the supplied molecular structure, including formal charges and fragments;
    does not silently strip salts, neutralize, or substitute invalid values.
    """
    if not isinstance(smiles, str) or not smiles.strip():
        raise ValueError("SMILES must be a non-empty string")
    mol = Chem.MolFromSmiles(smiles.strip())
    if mol is None or mol.GetNumAtoms() == 0:
        raise ValueError("RDKit could not parse a nonempty molecular structure")
    registry = build_structure_fact_registry()
    result = {fact.fact_id: float(registry.evaluate(fact.fact_id, mol))
              for fact in registry if fact.group == "descriptor_proxy"}
    if not result or not all(math.isfinite(v) for v in result.values()):
        raise ValueError("RDKit returned invalid descriptors")
    return result


def compute_descriptor(smiles: str, fact_id: str) -> float:
    values = compute_descriptors(smiles)
    if fact_id not in values:
        raise ValueError(f"unsupported RDKit Descriptor fact: {fact_id}")
    return values[fact_id]
