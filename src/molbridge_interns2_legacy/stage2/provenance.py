"""Fail-closed provenance validation for Stage 2 upstream artifacts."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from .hashing import is_sha256, sha256_file
from .schemas import REGISTERED_TRAINING_SEEDS


SELECTED_CHECKPOINT_BLOCK_REASON = (
    "stage1b_selected_checkpoint_missing_or_invalid"
)

CANDIDATE_ISOLATION_FIELDS = {
    "candidate_library_accessed": False,
    "candidate_derived_artifacts_used": False,
    "candidate_overlap_screened": False,
    "candidate_overlap_claimed_zero": False,
}


def has_candidate_isolation_fields(manifest: Mapping[str, Any]) -> bool:
    return all(
        manifest.get(field) is expected
        for field, expected in CANDIDATE_ISOLATION_FIELDS.items()
    )

_REQUIRED_FIELDS = {
    "schema_version",
    "stage",
    "status",
    "selected_seed",
    "selected_checkpoint_manifest",
    "selected_checkpoint_manifest_sha256",
    "bridge_sha256",
    "heads_sha256",
    "encoder_sha256",
    "architecture_version",
    "execution_version",
    "frozen_gate_artifact_sha256",
    "sealed_report_sha256",
    "sealed_status",
    "seed_checkpoint_manifest_sha256",
    "selection_basis",
}
_SHA_FIELDS = {
    "selected_checkpoint_manifest_sha256",
    "bridge_sha256",
    "heads_sha256",
    "encoder_sha256",
    "frozen_gate_artifact_sha256",
    "sealed_report_sha256",
}


@dataclass(frozen=True)
class SelectedCheckpointValidation:
    status: str
    reason: str | None
    manifest: dict[str, Any] | None
    selected_checkpoint_manifest: Path | None


def _blocked() -> SelectedCheckpointValidation:
    return SelectedCheckpointValidation(
        status="blocked",
        reason=SELECTED_CHECKPOINT_BLOCK_REASON,
        manifest=None,
        selected_checkpoint_manifest=None,
    )


def _valid_seed_hashes(value: object) -> bool:
    if not isinstance(value, Mapping):
        return False
    expected_keys = {str(seed) for seed in REGISTERED_TRAINING_SEEDS}
    return set(value) == expected_keys and all(is_sha256(item) for item in value.values())


def validate_stage1b_selected_manifest(
    manifest_path: str | Path,
    *,
    prospective_output_dir: str | Path | None = None,
) -> SelectedCheckpointValidation:
    """Validate a selected Stage 1B artifact without creating downstream output."""

    del prospective_output_dir
    path = Path(manifest_path).expanduser()
    if not path.is_file():
        return _blocked()
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return _blocked()
    if not isinstance(manifest, dict) or not _REQUIRED_FIELDS.issubset(manifest):
        return _blocked()
    if (
        manifest["schema_version"] != 1
        or manifest["stage"] != "route_b_stage1b_v2"
        or manifest["status"] != "pass"
        or manifest["sealed_status"] != "pass"
        or manifest["selection_basis"] != "validation_composite"
        or manifest["selected_seed"] not in REGISTERED_TRAINING_SEEDS
        or not all(is_sha256(manifest[field]) for field in _SHA_FIELDS)
        or not _valid_seed_hashes(manifest["seed_checkpoint_manifest_sha256"])
        or not isinstance(manifest["architecture_version"], str)
        or not manifest["architecture_version"]
        or not isinstance(manifest["execution_version"], str)
        or not manifest["execution_version"]
    ):
        return _blocked()

    selected_reference = manifest["selected_checkpoint_manifest"]
    if not isinstance(selected_reference, str) or not selected_reference:
        return _blocked()
    reference_path = Path(selected_reference)
    if reference_path.is_absolute():
        return _blocked()
    selected_path = (path.resolve().parent / reference_path).resolve()
    if (
        not selected_path.is_relative_to(path.resolve().parent)
        or not selected_path.is_file()
        or sha256_file(selected_path)
        != manifest["selected_checkpoint_manifest_sha256"].lower()
    ):
        return _blocked()
    seed_hashes = manifest["seed_checkpoint_manifest_sha256"]
    if (
        seed_hashes[str(manifest["selected_seed"])].lower()
        != manifest["selected_checkpoint_manifest_sha256"].lower()
    ):
        return _blocked()

    return SelectedCheckpointValidation(
        status="pass",
        reason=None,
        manifest=dict(manifest),
        selected_checkpoint_manifest=selected_path,
    )
