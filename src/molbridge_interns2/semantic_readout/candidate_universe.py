"""Deterministic PubChem candidate-universe preparation for Stage 4."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import re
from typing import Any, Iterable, Iterator, Mapping, Sequence

from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold

from ..artifact_hashing import canonical_json_sha256, is_sha256


SCHEMA_VERSION = 1
EXECUTION_VERSION = "route_b_stage4_organic_candidate_universe"
PREFILTER_ARTIFACT = "stage4_v1_1_pubchem_prefilter"
CANONICAL_ARTIFACT = "stage4_v1_1_canonical_candidate_shards"
UNIVERSE_ARTIFACT = "stage4_v1_1_organic_candidate_universe"
PASS_STATE = "stage4_organic_candidate_universe_pass"

ALLOWED_ELEMENTS = (
    "H", "Li", "B", "C", "N", "O", "F", "Si", "P", "S", "Cl", "Se", "Br", "I"
)
CONFIG = {
    "schema_version": SCHEMA_VERSION,
    "execution_version": EXECUTION_VERSION,
    "source": {
        "snapshot_date": "2026-08-28",
        "files": {
            "cid_mass": {
                "url": "https://ftp.ncbi.nlm.nih.gov/pubchem/Compound/Extras/CID-Mass.gz",
                "md5": "73141cc9706dc37b440dfda830fd378f",
            },
            "cid_smiles": {
                "url": "https://ftp.ncbi.nlm.nih.gov/pubchem/Compound/Extras/CID-SMILES.gz",
                "md5": "7eba7098f1e3aa98058d2fa6f4cad56b",
            },
        },
    },
    "filter": {
        "molecular_weight_min": 40.0,
        "molecular_weight_max": 250.0,
        "prefilter_exact_mass_min": 35.0,
        "prefilter_exact_mass_max": 260.0,
        "heavy_atom_count_min": 2,
        "heavy_atom_count_max": 40,
        "atom_count_max": 256,
        "formal_charge": 0,
        "covalent_unit_count": 1,
        "require_carbon": True,
        "allow_isotopes": False,
        "allow_radicals": False,
        "allowed_elements": list(ALLOWED_ELEMENTS),
    },
    "selection": {
        "target_count": 250_000,
        "scaffold": "murcko_chiral_or_generic_acyclic_topology_v1_1",
        "within_scaffold": "minimum_molecule_sha256",
        "scaffold_order_domain": "route-b-stage4-organic-candidate-universe-v1",
        "final_order": "selection_priority_then_molecule_sha256",
    },
    "isolation": {
        "candidate_library_access_authorized": True,
        "sealed_data_accessed": False,
        "3_cthf_content_accessed": False,
        "graph_use_executed": False,
        "chemdfm_loaded": False,
        "descriptor_consumed": False,
        "trainable_parameters": 0,
        "optimizer": "absent",
        "backward": False,
    },
}
CONFIG_SHA256 = canonical_json_sha256(CONFIG)
_FORMULA_ELEMENT = re.compile(r"([A-Z][a-z]?)")


def validate_config(payload: Mapping[str, Any]) -> dict[str, Any]:
    if dict(payload) != CONFIG:
        raise ValueError("candidate-universe config differs from the frozen V1 contract")
    return dict(payload)


def load_exclusion_hashes(lines: Iterable[str]) -> frozenset[str]:
    values = {line.strip().lower() for line in lines if line.strip()}
    if any(not is_sha256(value) for value in values):
        raise ValueError("candidate exclusion manifest must contain SHA256 values only")
    return frozenset(values)


@dataclass(frozen=True)
class MassRow:
    cid: int
    formula: str
    exact_mass: float


@dataclass(frozen=True)
class SmilesRow:
    cid: int
    smiles: str


def _mass_rows(lines: Iterable[str]) -> Iterator[MassRow]:
    previous = 0
    for line in lines:
        fields = line.rstrip("\n").split("\t")
        if len(fields) != 4:
            raise ValueError("PubChem CID-Mass row is malformed")
        row = MassRow(int(fields[0]), fields[1], float(fields[3]))
        if row.cid <= previous:
            raise ValueError("PubChem CID-Mass rows are not strictly CID-sorted")
        previous = row.cid
        yield row


def _smiles_rows(lines: Iterable[str]) -> Iterator[SmilesRow]:
    previous = 0
    for line in lines:
        cid, separator, smiles = line.rstrip("\n").partition("\t")
        if not separator or not smiles:
            raise ValueError("PubChem CID-SMILES row is malformed")
        row = SmilesRow(int(cid), smiles)
        if row.cid <= previous:
            raise ValueError("PubChem CID-SMILES rows are not strictly CID-sorted")
        previous = row.cid
        yield row


def _mass_prefilter(row: MassRow) -> str:
    filters = CONFIG["filter"]
    if not filters["prefilter_exact_mass_min"] <= row.exact_mass <= filters["prefilter_exact_mass_max"]:
        return "prefilter_mass"
    elements = set(_FORMULA_ELEMENT.findall(row.formula))
    if "C" not in elements:
        return "prefilter_no_carbon"
    if not elements.issubset(ALLOWED_ELEMENTS):
        return "prefilter_elements"
    return ""


def iter_prefiltered(
    mass_lines: Iterable[str],
    smiles_lines: Iterable[str],
    *,
    excluded_cids: frozenset[int] = frozenset({10_219_385}),
    counters: dict[str, int] | None = None,
) -> Iterator[tuple[int, str]]:
    """Merge the official CID-sorted files and apply cheap lossless prefilters."""

    counts = counters if counters is not None else {}
    smiles = iter(_smiles_rows(smiles_lines))
    current = next(smiles, None)
    for mass in _mass_rows(mass_lines):
        counts["mass_rows"] = counts.get("mass_rows", 0) + 1
        while current is not None and current.cid < mass.cid:
            counts["smiles_only_rows"] = counts.get("smiles_only_rows", 0) + 1
            current = next(smiles, None)
        if current is None:
            break
        if current.cid != mass.cid:
            counts["mass_only_rows"] = counts.get("mass_only_rows", 0) + 1
            continue
        counts["matched_rows"] = counts.get("matched_rows", 0) + 1
        reason = _mass_prefilter(mass)
        if mass.cid in excluded_cids:
            reason = "registered_cid_exclusion"
        elif "." in current.smiles:
            reason = "prefilter_multicomponent"
        if reason:
            counts[reason] = counts.get(reason, 0) + 1
        else:
            counts["prefiltered_rows"] = counts.get("prefiltered_rows", 0) + 1
            yield mass.cid, current.smiles
        current = next(smiles, None)


def _generic_topology(molecule: Chem.Mol) -> str:
    generic = Chem.RWMol(molecule)
    for atom in generic.GetAtoms():
        atom.SetAtomicNum(0)
        atom.SetFormalCharge(0)
        atom.SetIsotope(0)
        atom.SetNumExplicitHs(0)
        atom.SetNoImplicit(True)
        atom.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
    for bond in generic.GetBonds():
        bond.SetBondType(Chem.BondType.SINGLE)
        bond.SetIsAromatic(False)
        bond.SetStereo(Chem.BondStereo.STEREONONE)
    value = generic.GetMol()
    return Chem.MolToSmiles(value, canonical=True, isomericSmiles=False)


def scaffold_identity(molecule: Chem.Mol) -> tuple[str, str]:
    scaffold = MurckoScaffold.GetScaffoldForMol(molecule)
    if scaffold.GetNumAtoms():
        value = Chem.MolToSmiles(scaffold, canonical=True, isomericSmiles=True)
        return "murcko", value
    return "acyclic_topology", _generic_topology(molecule)


def canonicalize_candidate(
    cid: int,
    smiles: str,
    *,
    exclusion_hashes: frozenset[str] = frozenset(),
) -> tuple[str, dict[str, Any] | None]:
    """Apply the frozen chemistry filter and return one safe canonical record."""

    RDLogger.DisableLog("rdApp.*")
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        return "rdkit_parse", None
    if len(Chem.GetMolFrags(molecule)) != 1:
        return "covalent_unit_count", None
    atoms = tuple(molecule.GetAtoms())
    filters = CONFIG["filter"]
    symbols = {atom.GetSymbol() for atom in atoms}
    if not symbols.issubset(ALLOWED_ELEMENTS) or "C" not in symbols:
        return "elements", None
    if sum(atom.GetFormalCharge() for atom in atoms) != filters["formal_charge"]:
        return "formal_charge", None
    if not filters["allow_isotopes"] and any(atom.GetIsotope() for atom in atoms):
        return "isotope", None
    if not filters["allow_radicals"] and any(atom.GetNumRadicalElectrons() for atom in atoms):
        return "radical", None
    heavy_atoms = molecule.GetNumHeavyAtoms()
    if not filters["heavy_atom_count_min"] <= heavy_atoms <= filters["heavy_atom_count_max"]:
        return "heavy_atom_count", None
    if molecule.GetNumAtoms() > filters["atom_count_max"]:
        return "atom_count", None
    molecular_weight = float(Descriptors.MolWt(molecule))
    if not filters["molecular_weight_min"] <= molecular_weight <= filters["molecular_weight_max"]:
        return "molecular_weight", None
    canonical = Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=True)
    reparsed = Chem.MolFromSmiles(canonical)
    if reparsed is None:
        return "canonical_reparse", None
    molecule_hash = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    if molecule_hash in exclusion_hashes:
        return "benchmark_exact_exclusion", None
    scaffold_kind, scaffold = scaffold_identity(reparsed)
    scaffold_hash = hashlib.sha256(scaffold.encode("utf-8")).hexdigest()
    domain = CONFIG["selection"]["scaffold_order_domain"]
    selection_priority = hashlib.sha256(
        f"{domain}\0{scaffold_hash}".encode("ascii")
    ).hexdigest()
    return "accepted", {
        "pubchem_cid": cid,
        "canonical_smiles": canonical,
        "molecule_hash": molecule_hash,
        "molecular_formula": rdMolDescriptors.CalcMolFormula(reparsed),
        "molecular_weight": round(molecular_weight, 6),
        "heavy_atom_count": heavy_atoms,
        "atom_count": reparsed.GetNumAtoms(),
        "scaffold_kind": scaffold_kind,
        "scaffold": scaffold,
        "scaffold_hash": scaffold_hash,
        "selection_priority": selection_priority,
        "source": "pubchem_compound_2026-08-28",
    }


def select_scaffold_representatives(
    records: Sequence[Mapping[str, Any]], target_count: int
) -> tuple[dict[str, Any], ...]:
    """Small in-memory reference implementation used by tests and audits."""

    best: dict[str, Mapping[str, Any]] = {}
    seen: set[str] = set()
    for record in records:
        molecule = str(record["molecule_hash"])
        scaffold = str(record["scaffold_hash"])
        if molecule in seen:
            continue
        seen.add(molecule)
        if scaffold not in best or molecule < str(best[scaffold]["molecule_hash"]):
            best[scaffold] = record
    selected = sorted(
        best.values(),
        key=lambda row: (str(row["selection_priority"]), str(row["molecule_hash"])),
    )[:target_count]
    return tuple({**row, "selection_rank": rank} for rank, row in enumerate(selected, 1))


def canonical_line(record: Mapping[str, Any]) -> bytes:
    return json.dumps(
        dict(record), ensure_ascii=False, separators=(",", ":"), sort_keys=True
    ).encode("utf-8") + b"\n"
