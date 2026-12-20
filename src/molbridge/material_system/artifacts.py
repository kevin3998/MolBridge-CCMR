"""Immutable artifact contracts for the Stage 3 v1 diagnostic."""

from __future__ import annotations

from pathlib import Path
import subprocess
from typing import Mapping

from ..language_alignment.backend_activation import publish_json_artifact
from ..artifact_hashing import canonical_json_sha256, is_sha256


PARENT_CHECKPOINT_MANIFEST_SHA256 = (
    "c041f1f7e248bc101f50ab5e4c6b542f5525792ae42d90032352c1cf758dd86b"
)
ISOLATION_FIELDS = (
    "old_formal_development_accessed",
    "sealed_data_accessed",
    "candidate_library_accessed",
    "moses_accessed",
    "graph_use_executed",
    "battery_performance_data_accessed",
)


def validate_charter(payload: Mapping[str, object]) -> dict[str, object]:
    required_hashes = (
        "config_sha256",
        "code_commit_sha256",
        "tokenizer_sha256",
        "identity_registry_sha256",
        "probe_manifest_sha256",
        "probe_packet_manifest_sha256",
        "probe_reindex_manifest_sha256",
        "context_matrix_sha256",
        "compiler_invariance_audit_sha256",
        "context_packet_manifest_sha256",
        "backend_provision_sha256",
        "backend_aggregate_sha256",
        "layout_sha256",
    )
    if (
        payload.get("schema_version") != 1
        or payload.get("execution_version") != "route_b_stage3_chemdfm_native_context_v1"
        or payload.get("artifact_type") != "stage3_v1_experiment_charter"
        or payload.get("parent_checkpoint_manifest_sha256") != PARENT_CHECKPOINT_MANIFEST_SHA256
        or payload.get("trainable_parameters") != 0
        or payload.get("optimizer") != "absent"
        or payload.get("backward") is not False
        or payload.get("manual_override") is not False
        or payload.get("bootstrap_seed") != 20260804
        or payload.get("bootstrap_draws") != 2000
        or payload.get("preparation_packet_encoding")
        != {
            "device": "cpu",
            "num_threads": 1,
            "deterministic_algorithms": True,
            "repeat_byte_exact": True,
        }
        or any(not is_sha256(payload.get(field)) for field in required_hashes)
        or any(payload.get(field) is not False for field in ISOLATION_FIELDS)
    ):
        raise ValueError("Stage 3 v1 experiment charter is invalid")
    return dict(payload)


def publish_immutable_artifact(path: str | Path, payload: Mapping[str, object]) -> str:
    return publish_json_artifact(path, dict(payload))


def assert_clean_code_identity(project_root: str | Path, charter: Mapping[str, object]) -> str:
    root = Path(project_root).expanduser().resolve()
    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=root, text=True
    ).strip()
    dirty = subprocess.check_output(
        ["git", "status", "--porcelain"], cwd=root, text=True
    ).strip()
    if dirty or commit != charter.get("git_commit"):
        raise ValueError("Stage 3 runtime code differs from its immutable charter")
    expected = charter.get("code_commit_sha256")
    if expected != canonical_json_sha256({"git_commit": commit}):
        raise ValueError("Stage 3 charter code identity hash is invalid")
    return commit
