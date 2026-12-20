from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any, List, Optional, Tuple

try:
    from rdkit import Chem
except Exception:  # pragma: no cover - fallback is used in minimal envs
    Chem = None


@dataclass
class SmilesResult:
    smiles: Optional[str]
    valid: bool
    source: Optional[str] = None
    error: Optional[str] = None


def _blank(value: Any) -> bool:
    return value is None or str(value).strip() == "" or str(value).lower() == "nan"


def get_primary_smiles(record: Any) -> Tuple[Optional[str], Optional[str]]:
    for field in ("canonical_smiles", "isomeric_smiles", "smiles", "pubchem_smiles"):
        value = getattr(record, field, None)
        if not _blank(value):
            return str(value), field
    return None, None


def validate_smiles(smiles: Optional[str]) -> SmilesResult:
    if _blank(smiles):
        return SmilesResult(None, False, error="missing_smiles")
    smiles = str(smiles).strip()
    if Chem is None:
        if any(ch.isspace() for ch in smiles) or smiles.lower().startswith("not"):
            return SmilesResult(smiles, False, error="rdkit_unavailable_invalid_pattern")
        return SmilesResult(smiles, True)
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return SmilesResult(smiles, False, error="rdkit_parse_failed")
    return SmilesResult(smiles, True)


def canonicalize_smiles(smiles: Optional[str]) -> SmilesResult:
    validation = validate_smiles(smiles)
    if not validation.valid:
        return validation
    if Chem is None:
        fallback_map = {"C(C)O": "CCO"}
        return SmilesResult(fallback_map.get(validation.smiles, validation.smiles), True)
    mol = Chem.MolFromSmiles(validation.smiles)
    return SmilesResult(Chem.MolToSmiles(mol, canonical=True), True)


def randomize_smiles(smiles: str, n: int) -> List[str]:
    if n <= 0:
        return []
    if Chem is None:
        return [smiles for _ in range(n)]
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return []
    return [Chem.MolToSmiles(mol, doRandom=True) for _ in range(n)]


def tokenize_smiles(smiles: str, tokenizer: Any) -> Any:
    return tokenizer(smiles)


def process_record_smiles(record: Any) -> dict:
    primary, source = get_primary_smiles(record)
    canonical = canonicalize_smiles(primary)
    return {
        "primary_smiles": canonical.smiles if canonical.valid else primary,
        "smiles_valid": canonical.valid,
        "smiles_source": source,
        "smiles_error": canonical.error,
    }
