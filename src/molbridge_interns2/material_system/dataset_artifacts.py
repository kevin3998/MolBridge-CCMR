"""Immutable charter, decision, bundle, and readiness contracts for Stage 3 v1."""

from __future__ import annotations

from typing import Any, Mapping

from ..artifact_hashing import is_sha256
from .artifacts import ISOLATION_FIELDS, PARENT_CHECKPOINT_MANIFEST_SHA256
from .packet import (
    ELECTRODE_REGISTRY_SHA256,
    MATERIAL_CAPABILITY,
    MATERIAL_SYSTEM_EXECUTION_VERSION,
    MATERIAL_SYSTEM_SCHEMA_SHA256,
    MOLECULAR_ROLE_REGISTRY_SHA256,
    NUMERIC_DIAGNOSTIC_SCHEMA_SHA256,
)


def validate_material_system_charter(payload: Mapping[str, Any]) -> dict[str, Any]:
    required_hashes = (
        "config_sha256",
        "code_commit_sha256",
        "parent_checkpoint_manifest_sha256",
        "material_system_schema_sha256",
        "electrode_registry_sha256",
        "numeric_diagnostic_schema_sha256",
        "molecular_role_registry_sha256",
        "context_identity_registry_sha256",
        "probe_manifest_sha256",
        "audit_identity_commitment_sha256",
        "stage1b_cache_set_sha256",
    )
    if (
        payload.get("schema_version") != 2
        or payload.get("execution_version") != MATERIAL_SYSTEM_EXECUTION_VERSION
        or payload.get("artifact_type") != "stage3_v1_material_system_charter"
        or payload.get("parent_checkpoint_manifest_sha256") != PARENT_CHECKPOINT_MANIFEST_SHA256
        or payload.get("material_system_schema_sha256") != MATERIAL_SYSTEM_SCHEMA_SHA256
        or payload.get("electrode_registry_sha256") != ELECTRODE_REGISTRY_SHA256
        or payload.get("numeric_diagnostic_schema_sha256") != NUMERIC_DIAGNOSTIC_SCHEMA_SHA256
        or payload.get("molecular_role_registry_sha256")
        != MOLECULAR_ROLE_REGISTRY_SHA256
        or payload.get("trainable_parameters") != 0
        or payload.get("optimizer") != "absent"
        or payload.get("backward") is not False
        or payload.get("chemdfm_loaded") is not False
        or payload.get("manual_override") is not False
        or any(not is_sha256(payload.get(field)) for field in required_hashes)
        or any(payload.get(field) is not False for field in ISOLATION_FIELDS)
    ):
        raise ValueError("Stage 3 material-system charter is invalid")
    return dict(payload)


def decide_material_system_v1(
    report: Mapping[str, Any],
    *,
    artifact_type: str,
) -> dict[str, Any]:
    allowed = {
        "material_system_v1_pass",
        "material_binding_blocked",
        "electrode_topology_blocked",
        "interface_integrity_blocked",
        "diagnostic_invalid",
    }
    state = report.get("state")
    if state not in allowed or not artifact_type:
        raise ValueError("material-system report terminal state is invalid")
    return {
        "schema_version": 2,
        "execution_version": MATERIAL_SYSTEM_EXECUTION_VERSION,
        "artifact_type": artifact_type,
        "status": "pass" if state == "material_system_v1_pass" else "blocked",
        "state": state,
        "all_gates_pass": report.get("all_gates_pass") is True,
        "manual_override": False,
        **{field: False for field in ISOLATION_FIELDS},
    }


def build_material_system_bundle_and_readiness(
    *,
    charter_sha256: str,
    probe_report_sha256: str,
    audit_report_sha256: str,
    decision_sha256: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    hashes = (charter_sha256, probe_report_sha256, audit_report_sha256, decision_sha256)
    if any(not is_sha256(value) for value in hashes):
        raise ValueError("material-system bundle identity is invalid")
    common = {
        "schema_version": 2,
        "execution_version": MATERIAL_SYSTEM_EXECUTION_VERSION,
        "charter_sha256": charter_sha256,
        "probe_report_sha256": probe_report_sha256,
        "audit_report_sha256": audit_report_sha256,
        "decision_sha256": decision_sha256,
        "parent_checkpoint_manifest_sha256": PARENT_CHECKPOINT_MANIFEST_SHA256,
        "material_system_schema_sha256": MATERIAL_SYSTEM_SCHEMA_SHA256,
        "electrode_registry_sha256": ELECTRODE_REGISTRY_SHA256,
        "numeric_diagnostic_schema_sha256": NUMERIC_DIAGNOSTIC_SCHEMA_SHA256,
        "molecular_role_registry_sha256": MOLECULAR_ROLE_REGISTRY_SHA256,
        "trainable_parameters": 0,
        "weights_present": False,
        "manual_override": False,
        **MATERIAL_CAPABILITY,
        **{field: False for field in ISOLATION_FIELDS},
    }
    bundle = {
        **common,
        "artifact_type": "stage3_v1_material_system_runtime_bundle",
        "status": "complete",
        "state": "material_system_v1_pass",
    }
    readiness = {
        **common,
        "artifact_type": "stage3_v1_material_system_readiness",
        "status": "pass",
        "state": "material_system_v1_pass",
    }
    return bundle, readiness
