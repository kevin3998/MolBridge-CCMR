"""Hash-bound authorization and eligibility for formal (non-sealed) screening."""
from pathlib import Path
import gzip
import json
from ..artifact_hashing import is_sha256, sha256_file

REQUIRED_SCOPES = {"representation", "adapter", "material_system", "readout", "benchmark"}
IDENTITY_ALGORITHM = "route_b_stage4_organic_candidate_universe"


def _bound_json(root, reference):
    if not isinstance(reference, dict) or not is_sha256(reference.get("sha256")):
        raise ValueError("formal source requires path and SHA256")
    path = (root / reference["path"]).resolve()
    if any("sealed" in part.lower() or "blinded" in part.lower() for part in path.parts):
        raise ValueError("formal access must not read sealed or blinded sources")
    if sha256_file(path) != reference["sha256"]:
        raise ValueError("formal source SHA differs")
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError("formal source must be a JSON object")
    return value


def load_formal_access(path):
    """Validate hash-only exclusions; never open sealed identities or performance labels.

    Coverage assertions must come from an independently prepared inventory of all
    train/calibration/validation/tuning uses, not inferred from the number of rows.
    """
    path = Path(path).resolve()
    manifest = json.loads(path.read_text())
    reference_run = manifest.get("artifact_type") == "molbridge_reference_screening_access_v1"
    if (manifest.get("artifact_type") not in {"molbridge_formal_screening_access_v1", "molbridge_reference_screening_access_v1"}
        or manifest.get("candidate_library_access_authorized") is not True
        or manifest.get("sealed_data_accessed") is not False
        or manifest.get("3_cthf_accessed") is not False
        or manifest.get("literature_39_accessed") is not False
        or manifest.get("identity_algorithm") != IDENTITY_ALGORITHM):
        raise ValueError("formal screening access contract is invalid")
    universe = _bound_json(path.parent, manifest["candidate_universe"])
    graph = _bound_json(path.parent, manifest["graph_use"])
    if (universe.get("status") != "pass"
        or universe.get("registered_3_cthf_excluded") is not True
        or universe.get("sealed_data_accessed") is not False
        or graph.get("candidate_universe_manifest_sha256") != manifest["candidate_universe"]["sha256"]
        or graph.get("candidate_identity_sequence_sha256") != universe.get("candidate_identity_sequence_sha256")
        or graph.get("candidate_file_sha256") != universe.get("candidate_file_sha256")
        or graph.get("sealed_data_accessed") is not False):
        raise ValueError("formal universe and graph-use binding differs")
    if reference_run:
        if manifest.get("independent_validation") is not False:
            raise ValueError("reference screening cannot claim independent validation")
        exclusions = _bound_json(path.parent, manifest["known_exclusions"])
        if (exclusions.get("identity_algorithm") != IDENTITY_ALGORITHM
            or exclusions.get("coverage_complete") is not False):
            raise ValueError("reference screening must disclose partial exclusion coverage")
        sources = [exclusions]
    else:
        exclusions = _bound_json(path.parent, manifest["exclusion_audit"])
        sources = [_bound_json(path.parent, source) for source in exclusions.get("sources", [])]
    if not reference_run and (exclusions.get("artifact_type") != "molbridge_exclusion_audit_v1"
        or exclusions.get("coverage_complete") is not True
        or set(exclusions.get("covered_scopes", [])) != REQUIRED_SCOPES
        or exclusions.get("identity_algorithm") != IDENTITY_ALGORITHM):
        raise ValueError("formal exclusion coverage is incomplete")
    molecules, scaffolds = set(), set()
    scopes = set()
    for payload in sources:
        if not reference_run and (payload.get("identity_algorithm") != IDENTITY_ALGORITHM
            or payload.get("scope") not in REQUIRED_SCOPES
            or payload.get("coverage_complete") is not True):
            raise ValueError("exclusion source identity or coverage differs")
        if not reference_run:
            if payload["scope"] in scopes:
                raise ValueError("duplicate exclusion scope")
            scopes.add(payload["scope"])
        for key, target in [("molecule_hashes", molecules), ("scaffold_hashes", scaffolds)]:
            values = payload.get(key)
            if not isinstance(values, list) or any(not is_sha256(x) for x in values):
                raise ValueError("invalid exclusion hashes")
            target.update(values)
    if not reference_run and scopes != REQUIRED_SCOPES:
        raise ValueError("missing exclusion sources")
    eligible = _bound_json(path.parent, manifest["eligible_candidates"])
    if (eligible.get("candidate_universe_manifest_sha256") != manifest["candidate_universe"]["sha256"]
        or eligible.get("identity_algorithm") != IDENTITY_ALGORITHM):
        raise ValueError("eligible candidate universe differs")
    rows = eligible.get("records", [])
    ids, seen_scaffolds = set(), set()
    for row in rows:
        mol, scaffold = row.get("molecule_hash"), row.get("scaffold_hash")
        if not is_sha256(mol) or not is_sha256(scaffold):
            raise ValueError("invalid eligible identity")
        if mol in molecules or scaffold in scaffolds:
            raise ValueError("eligible candidate overlaps excluded molecule/scaffold")
        if mol in ids or scaffold in seen_scaffolds:
            raise ValueError("duplicate eligible molecule/scaffold")
        ids.add(mol)
        seen_scaffolds.add(scaffold)
    if not ids or eligible.get("record_count") != len(rows):
        raise ValueError("eligible candidate count differs")
    universe_path = (path.parent / manifest["candidate_universe"]["path"]).resolve()
    candidate_path = universe_path.parent / universe["candidate_file"]
    if Path(universe["candidate_file"]).name != universe["candidate_file"] or sha256_file(candidate_path) != universe["candidate_file_sha256"]:
        raise ValueError("candidate universe file SHA differs")
    expected = {row["molecule_hash"]: row["scaffold_hash"] for row in rows}
    found = set()
    count = 0
    with gzip.open(candidate_path, "rt") as handle:
        for line in handle:
            row = json.loads(line)
            count += 1
            mol = row["molecule_hash"]
            if mol in expected:
                if row["scaffold_hash"] != expected[mol] or mol in found:
                    raise ValueError("eligible identity differs from universe")
                found.add(mol)
    if count != universe["candidate_count"] or found != ids:
        raise ValueError("eligible candidate absent from universe")
    return {"manifest_sha256": sha256_file(path), "eligible_ids": frozenset(ids),
            "graph_use_sha256": manifest["graph_use"]["sha256"],
            "manifest": manifest}


def access_fields(access=None):
    fields = {"candidate_library_accessed": access is not None,
              "sealed_data_accessed": False, "3_cthf_accessed": False,
              "literature_39_accessed": False}
    if access is not None:
        fields["formal_access_manifest_sha256"] = access["manifest_sha256"]
        if access["manifest"].get("artifact_type") == "molbridge_reference_screening_access_v1":
            fields.update(screening_mode="reference_recommendation",
                          independent_validation=False, exclusion_coverage_complete=False)
    return fields


def validate_access(payload, access=None):
    if any(type(payload.get(k)) is not type(v) or payload.get(k) != v for k, v in access_fields(access).items()):
        raise ValueError("screening access provenance differs")
    if access is None and "formal_access_manifest_sha256" in payload:
        raise ValueError("formal manifest requires explicit validated access")


def validate_membership(identities, access):
    if not set(identities) <= access["eligible_ids"]:
        raise ValueError("input contains a candidate outside the eligible manifest")
