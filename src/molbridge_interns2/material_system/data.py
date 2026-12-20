"""Fitting-only audit identities for the deterministic material-system runtime."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from ..artifact_hashing import canonical_json_sha256, is_sha256
from .artifacts import ISOLATION_FIELDS
from .packet import MATERIAL_SYSTEM_EXECUTION_VERSION


AUDIT_SELECTION_DOMAIN = "route-b-stage3-environment-context-audit"


def load_stage3_identity_exclusions(
    manifest_paths: Sequence[str | Path],
) -> tuple[dict[str, str], ...]:
    """Collect molecule/scaffold pairs from historical fitting-only artifacts."""

    found: dict[tuple[str, str], dict[str, str]] = {}

    def visit(value: object) -> None:
        if isinstance(value, Mapping):
            molecule = value.get("molecule_hash")
            scaffold = value.get("scaffold_hash")
            if molecule is not None or scaffold is not None:
                if not is_sha256(molecule) or not is_sha256(scaffold):
                    raise ValueError("historical Stage 3 exclusion identity is invalid")
                source = str(value.get("source", "historical_stage3_fitting"))
                row = {
                    "molecule_hash": str(molecule),
                    "scaffold_hash": str(scaffold),
                    "source": source,
                }
                found[(row["molecule_hash"], row["scaffold_hash"])] = row
            for nested in value.values():
                visit(nested)
        elif isinstance(value, list):
            for nested in value:
                visit(nested)

    for raw in manifest_paths:
        path = Path(raw).expanduser().resolve()
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as error:
            raise ValueError(f"historical Stage 3 exclusion is unreadable: {path}") from error
        visit(payload)
    return tuple(
        found[key] for key in sorted(found)
    )


def _rank(source: str, molecule_hash: str) -> str:
    return hashlib.sha256(
        f"{AUDIT_SELECTION_DOMAIN}\0{source}\0{molecule_hash}".encode("ascii")
    ).hexdigest()


def select_material_interface_audit(
    records: Sequence[Mapping[str, str]],
    *,
    excluded_records: Sequence[Mapping[str, str]],
) -> dict[str, Any]:
    """Select 128 fitting-only unique scaffolds from each approved source."""

    excluded_molecules = {str(row.get("molecule_hash")) for row in excluded_records}
    excluded_scaffolds = {str(row.get("scaffold_hash")) for row in excluded_records}
    if any(not is_sha256(value) for value in excluded_molecules | excluded_scaffolds):
        raise ValueError("material audit exclusions are invalid")
    selected = []
    used_molecules = set(excluded_molecules)
    used_scaffolds = set(excluded_scaffolds)
    for source in ("zinc_fitting", "chembl_fitting"):
        eligible = []
        seen = set()
        for raw in records:
            if raw.get("source") != source:
                continue
            molecule = str(raw.get("molecule_hash"))
            scaffold = str(raw.get("scaffold_hash"))
            if not is_sha256(molecule) or not is_sha256(scaffold) or molecule in seen:
                raise ValueError("material audit fitting identity is invalid")
            seen.add(molecule)
            eligible.append((_rank(source, molecule), molecule, scaffold))
        chosen = []
        for _order, molecule, scaffold in sorted(eligible):
            if molecule in used_molecules or scaffold in used_scaffolds:
                continue
            row = {
                "molecule_hash": molecule,
                "scaffold_hash": scaffold,
                "source": source,
            }
            chosen.append(row)
            used_molecules.add(molecule)
            used_scaffolds.add(scaffold)
            if len(chosen) == 128:
                break
        if len(chosen) != 128:
            raise ValueError(f"insufficient independent {source} scaffolds for material audit")
        selected.extend(chosen)
    selected.sort(key=lambda row: (row["source"], row["molecule_hash"]))
    commitment = canonical_json_sha256(selected)
    isolation = {field: False for field in ISOLATION_FIELDS}
    public = {
        "schema_version": 2,
        "execution_version": MATERIAL_SYSTEM_EXECUTION_VERSION,
        "artifact_type": "stage3_v1_material_interface_audit_commitment",
        "selection_domain": AUDIT_SELECTION_DOMAIN,
        "record_count": 256,
        "source_counts": {"zinc_fitting": 128, "chembl_fitting": 128},
        "excluded_record_count": len(excluded_records),
        "excluded_records_sha256": canonical_json_sha256(list(excluded_records)),
        "identity_commitment_sha256": commitment,
        "identities_blinded_until_probe_pass": True,
        "molecule_overlap_count": 0,
        "scaffold_overlap_count": 0,
        "manual_override": False,
        **isolation,
    }
    private = {
        "schema_version": 2,
        "execution_version": MATERIAL_SYSTEM_EXECUTION_VERSION,
        "artifact_type": "stage3_v1_material_interface_blinded_audit_identities",
        "locked": True,
        "records": selected,
        "records_sha256": commitment,
        "manual_override": False,
        **isolation,
    }
    return {"public_manifest": public, "private_manifest": private}


def unlock_material_interface_audit(
    private_manifest: Mapping[str, Any],
    probe_report: Mapping[str, Any],
    charter: Mapping[str, Any],
) -> tuple[dict[str, str], ...]:
    if (
        private_manifest.get("locked") is not True
        or private_manifest.get("artifact_type")
        != "stage3_v1_material_interface_blinded_audit_identities"
        or probe_report.get("artifact_type") != "stage3_v1_material_interface_probe_report"
        or probe_report.get("state") != "material_system_v1_pass"
        or probe_report.get("all_gates_pass") is not True
        or charter.get("artifact_type") != "stage3_v1_material_system_charter"
        or charter.get("manual_override") is not False
    ):
        raise PermissionError("material interface audit is locked until probe pass")
    records = private_manifest.get("records")
    if (
        not isinstance(records, list)
        or len(records) != 256
        or canonical_json_sha256(records) != private_manifest.get("records_sha256")
    ):
        raise ValueError("material interface audit identity commitment is invalid")
    return tuple(dict(row) for row in records)
