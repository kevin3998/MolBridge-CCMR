"""Immutable Stage 4 V0 query, input-bundle, charter, and ranking artifacts."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Mapping, Sequence

from safetensors.torch import load_file, save_file
import torch

from ..language_alignment.backend_activation import publish_json_artifact
from ..artifact_hashing import canonical_json_bytes, canonical_json_sha256, is_sha256, sha256_file
from ..material_system.artifacts import PARENT_CHECKPOINT_MANIFEST_SHA256
from ..material_system.packet import (
    ELECTRODE_REGISTRY_SHA256,
    FORMAL_MATERIAL_SYSTEM_SCHEMA_SHA256,
    MATERIAL_SYSTEM_SCHEMA_SHA256,
    CompiledMaterialSystem,
    MaterialSystemBatch,
)
from .contextual_counterfactual import (
    CAPABILITY,
    EXECUTION_VERSION,
    LAYOUT,
    LAYOUT_SHA256,
    SCHEMA_VERSION,
    SemanticAssessment,
    SemanticQuery,
    validate_stage4_material_inputs,
)


from .formal_access import access_fields, validate_access, validate_membership

QUERY_REGISTRY_ARTIFACT = "stage4_v0_semantic_query_registry"
INPUT_BUNDLE_ARTIFACT = "stage4_v0_material_input_bundle"
CHARTER_ARTIFACT = "stage4_v0_contextual_counterfactual_charter"
RANKING_ARTIFACT = "stage4_v0_contextual_counterfactual_ranking"
PASS_STATE = "stage4_contextual_counterfactual_runtime_v0_pass"

ISOLATION = {
    "candidate_library_accessed": False,
    "sealed_data_accessed": False,
    "3_cthf_accessed": False,
    "literature_39_accessed": False,
}

CONFIG = {
    "schema_version": SCHEMA_VERSION,
    "execution_version": EXECUTION_VERSION,
    "layout": LAYOUT,
    "scoring": {
        "axis": "unit_positive_minus_negative_last_hidden",
        "counterfactual": "candidate_hidden_minus_absent_zero_dose_baseline",
        "projection": "raw_signed_dot_product_float32",
        "ranking": "descending_projection_then_candidate_sha",
    },
    "runtime": {
        "backend_frozen": True,
        "model_mode": "eval",
        "inference_mode": True,
        "use_cache": False,
        "output_hidden_states": True,
        "candidate_forward_batch_size": 1,
        "optimizer": "absent",
        "backward": False,
        "natural_language_generation": False,
    },
    "scope": {
        "stage3_execution_version": "route_b_stage3_material_system_packet_v1",
        "candidate_role": "candidate_additive",
        "scenario_count_per_run": 1,
        "semantic_query_count_per_run": 1,
    },
}
CONFIG_SHA256 = canonical_json_sha256(CONFIG)


def _json(path: str | Path, *, label: str) -> dict[str, Any]:
    source = Path(path).expanduser().resolve()
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"{label} is unreadable") from error
    if not isinstance(payload, dict):
        raise ValueError(f"{label} must contain one JSON object")
    return payload


@dataclass(frozen=True)
class SemanticQueryRegistry:
    registry_version: str
    queries: tuple[SemanticQuery, ...]
    registry_sha256: str

    def get(self, query_id: str) -> SemanticQuery:
        matches = [query for query in self.queries if query.query_id == query_id]
        if len(matches) != 1:
            raise ValueError("semantic query ID is absent or duplicated")
        return matches[0]


def load_semantic_query_registry(path: str | Path) -> SemanticQueryRegistry:
    payload = _json(path, label="Stage 4 semantic query registry")
    records = payload.get("queries")
    if (
        payload.get("schema_version") != SCHEMA_VERSION
        or payload.get("execution_version") != EXECUTION_VERSION
        or payload.get("artifact_type") != QUERY_REGISTRY_ARTIFACT
        or not isinstance(payload.get("registry_version"), str)
        or not payload["registry_version"].strip()
        or not isinstance(records, list)
        or not records
    ):
        raise ValueError("Stage 4 semantic query registry contract is invalid")
    queries = tuple(SemanticQuery.from_mapping(record) for record in records)
    ids = tuple(query.query_id for query in queries)
    if len(set(ids)) != len(ids):
        raise ValueError("Stage 4 semantic query IDs must be unique")
    return SemanticQueryRegistry(
        registry_version=payload["registry_version"],
        queries=queries,
        registry_sha256=canonical_json_sha256(payload),
    )


def validate_config(payload: Mapping[str, Any]) -> dict[str, Any]:
    if dict(payload) != CONFIG:
        raise ValueError("Stage 4 V0 config differs from the implemented contract")
    return dict(payload)


def _tensor_payload(batch: MaterialSystemBatch) -> dict[str, torch.Tensor]:
    names = (
        "molecular_component_tokens",
        "molecular_component_mask",
        "molecular_role_ids",
        "molecular_identity_domain_ids",
        "candidate_indices",
        "component_amount_values",
        "component_amount_status_ids",
        "component_amount_basis_ids",
        "electrode_material_ids",
        "electrode_role_ids",
        "electrode_mask",
        "cell_type_ids",
        "condition_values",
        "condition_status_ids",
        "condition_kind_ids",
    )
    return {name: getattr(batch, name).detach().cpu().contiguous() for name in names}


def _compiled_record(system: CompiledMaterialSystem) -> dict[str, Any]:
    return {
        "canonical": system.canonical,
        "material_contract_sha256": system.material_contract_sha256,
        "context_sha256": system.context_sha256,
        "candidate_identity": system.candidate_identity,
    }


def publish_stage4_input_bundle(
    output_dir: str | Path,
    compiled_systems: Sequence[CompiledMaterialSystem],
    batch: MaterialSystemBatch,
    *,
    upstream_graph_use_manifest_sha256: str,
    formal_access=None,
) -> tuple[Path, str]:
    """Publish an immutable JSON + safetensors Stage 4 input bundle."""

    if not is_sha256(upstream_graph_use_manifest_sha256):
        raise ValueError("Stage 4 graph-use manifest SHA is invalid")
    validate_stage4_material_inputs(compiled_systems, batch)
    expected_schema = FORMAL_MATERIAL_SYSTEM_SCHEMA_SHA256 if formal_access else MATERIAL_SYSTEM_SCHEMA_SHA256
    if batch.schema_sha256 != expected_schema:
        raise ValueError("material schema and access domain differ")
    if formal_access:
        validate_membership([x.candidate_identity for x in compiled_systems], formal_access)
        if upstream_graph_use_manifest_sha256 != formal_access["graph_use_sha256"]:
            raise ValueError("formal graph-use SHA differs")
    output = Path(output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "input-manifest.json"
    if manifest_path.exists():
        raise FileExistsError("Stage 4 input manifest already exists")
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=output, prefix=".stage4-input-", suffix=".tmp", delete=False
        ) as handle:
            temporary = Path(handle.name)
        save_file(_tensor_payload(batch), str(temporary))
        tensor_sha = sha256_file(temporary)
        tensor_path = output / f"material-batch-sha256-{tensor_sha}.safetensors"
        os.link(temporary, tensor_path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    records = [_compiled_record(system) for system in compiled_systems]
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "execution_version": EXECUTION_VERSION,
        "artifact_type": INPUT_BUNDLE_ARTIFACT,
        "record_count": len(records),
        "records": records,
        "records_sha256": canonical_json_sha256(records),
        "tensor_path": tensor_path.name,
        "tensor_sha256": tensor_sha,
        "component_identities": [list(row) for row in batch.component_identities],
        "component_packet_sha256s": [
            list(row) for row in batch.component_packet_sha256s
        ],
        "canonical_condition_payloads": [
            list(row) for row in batch.canonical_condition_payloads
        ],
        "context_hashes": list(batch.context_hashes),
        "material_system_hashes": list(batch.material_system_hashes),
        "parent_checkpoint_manifest_sha256": batch.parent_checkpoint_manifest_sha256,
        "material_system_schema_sha256": batch.schema_sha256,
        "electrode_registry_sha256": batch.electrode_registry_sha256,
        "stage3_capability": batch.capability,
        "upstream_graph_use_manifest_sha256": upstream_graph_use_manifest_sha256,
        "conditioned_hidden_tokens_present": False,
        **access_fields(formal_access),
    }
    return manifest_path, publish_json_artifact(manifest_path, manifest)


def load_stage4_input_bundle(
    manifest_path: str | Path,
    *,
    device: str | torch.device = "cpu",
    formal_access=None,
) -> tuple[tuple[CompiledMaterialSystem, ...], MaterialSystemBatch, dict[str, Any]]:
    source = Path(manifest_path).expanduser().resolve()
    manifest = _json(source, label="Stage 4 input manifest")
    validate_access(manifest, formal_access)
    records = manifest.get("records")
    tensor_name = manifest.get("tensor_path")
    if (
        manifest.get("schema_version") != SCHEMA_VERSION
        or manifest.get("execution_version") != EXECUTION_VERSION
        or manifest.get("artifact_type") != INPUT_BUNDLE_ARTIFACT
        or not isinstance(records, list)
        or manifest.get("record_count") != len(records)
        or manifest.get("records_sha256") != canonical_json_sha256(records)
        or not isinstance(tensor_name, str)
        or Path(tensor_name).name != tensor_name
        or not is_sha256(manifest.get("tensor_sha256"))
        or not is_sha256(manifest.get("upstream_graph_use_manifest_sha256"))

    ):
        raise ValueError("Stage 4 input manifest contract is invalid")
    tensor_path = source.parent / tensor_name
    if sha256_file(tensor_path) != manifest["tensor_sha256"]:
        raise ValueError("Stage 4 input tensor SHA differs")
    tensors = load_file(str(tensor_path), device=str(device))
    required = {
        "molecular_component_tokens",
        "molecular_component_mask",
        "molecular_role_ids",
        "molecular_identity_domain_ids",
        "candidate_indices",
        "component_amount_values",
        "component_amount_status_ids",
        "component_amount_basis_ids",
        "electrode_material_ids",
        "electrode_role_ids",
        "electrode_mask",
        "cell_type_ids",
        "condition_values",
        "condition_status_ids",
        "condition_kind_ids",
    }
    if set(tensors) != required:
        raise ValueError("Stage 4 input tensor fields differ")
    compiled = tuple(
        CompiledMaterialSystem(
            canonical=record["canonical"],
            canonical_bytes=canonical_json_bytes(record["canonical"]),
            material_contract_sha256=record["material_contract_sha256"],
            context_sha256=record["context_sha256"],
            candidate_identity=record["candidate_identity"],
        )
        for record in records
    )
    batch = MaterialSystemBatch(
        **tensors,
        component_identities=tuple(
            tuple(row) for row in manifest["component_identities"]
        ),
        component_packet_sha256s=tuple(
            tuple(row) for row in manifest["component_packet_sha256s"]
        ),
        canonical_condition_payloads=tuple(
            tuple(dict(item) for item in row)
            for row in manifest["canonical_condition_payloads"]
        ),
        context_hashes=tuple(manifest["context_hashes"]),
        material_system_hashes=tuple(manifest["material_system_hashes"]),
        parent_checkpoint_manifest_sha256=manifest[
            "parent_checkpoint_manifest_sha256"
        ],
        schema_sha256=manifest["material_system_schema_sha256"],
        electrode_registry_sha256=manifest["electrode_registry_sha256"],
        capability=dict(manifest["stage3_capability"]),
    )
    validate_stage4_material_inputs(compiled, batch)
    expected = FORMAL_MATERIAL_SYSTEM_SCHEMA_SHA256 if formal_access else MATERIAL_SYSTEM_SCHEMA_SHA256
    if batch.schema_sha256 != expected:
        raise ValueError("material schema and access domain differ")
    if formal_access:
        validate_membership([x.candidate_identity for x in compiled], formal_access)
        if manifest["upstream_graph_use_manifest_sha256"] != formal_access["graph_use_sha256"]:
            raise ValueError("formal graph-use SHA differs")
    return compiled, batch, manifest


def build_run_charter(
    *,
    input_manifest_sha256: str,
    stage3_readiness_sha256: str,
    backend_provision_sha256: str,
    config_sha256: str,
    query_registry_sha256: str,
    upstream_graph_use_manifest_sha256: str,
    query: SemanticQuery,
    formal_access=None,
) -> dict[str, Any]:
    hashes = (
        input_manifest_sha256,
        stage3_readiness_sha256,
        backend_provision_sha256,
        config_sha256,
        query_registry_sha256,
        upstream_graph_use_manifest_sha256,
    )
    if any(not is_sha256(value) for value in hashes) or config_sha256 != CONFIG_SHA256:
        raise ValueError("Stage 4 charter input identity is invalid")
    if formal_access and upstream_graph_use_manifest_sha256 != formal_access["graph_use_sha256"]:
        raise ValueError("formal graph-use SHA differs")
    return {
        "schema_version": SCHEMA_VERSION,
        "execution_version": EXECUTION_VERSION,
        "artifact_type": CHARTER_ARTIFACT,
        "input_manifest_sha256": input_manifest_sha256,
        "stage3_readiness_sha256": stage3_readiness_sha256,
        "parent_checkpoint_manifest_sha256": PARENT_CHECKPOINT_MANIFEST_SHA256,
        "material_system_schema_sha256": FORMAL_MATERIAL_SYSTEM_SCHEMA_SHA256 if formal_access else MATERIAL_SYSTEM_SCHEMA_SHA256,
        "electrode_registry_sha256": ELECTRODE_REGISTRY_SHA256,
        "backend_provision_sha256": backend_provision_sha256,
        "config_sha256": config_sha256,
        "layout_sha256": LAYOUT_SHA256,
        "query_registry_sha256": query_registry_sha256,
        "semantic_query_sha256": query.query_sha256,
        "query_id": query.query_id,
        "query_version": query.query_version,
        "upstream_graph_use_manifest_sha256": upstream_graph_use_manifest_sha256,
        "trainable_parameters": 0,
        "optimizer": "absent",
        "backward": False,
        "manual_override": False,
        **access_fields(formal_access),
    }


def validate_run_charter(payload: Mapping[str, Any], *, formal_access=None) -> dict[str, Any]:
    validate_access(payload, formal_access)
    if formal_access and payload.get("upstream_graph_use_manifest_sha256") != formal_access["graph_use_sha256"]:
        raise ValueError("formal graph-use SHA differs")
    required_hashes = (
        "input_manifest_sha256",
        "stage3_readiness_sha256",
        "parent_checkpoint_manifest_sha256",
        "material_system_schema_sha256",
        "electrode_registry_sha256",
        "backend_provision_sha256",
        "config_sha256",
        "layout_sha256",
        "query_registry_sha256",
        "semantic_query_sha256",
        "upstream_graph_use_manifest_sha256",
    )
    if (
        payload.get("schema_version") != SCHEMA_VERSION
        or payload.get("execution_version") != EXECUTION_VERSION
        or payload.get("artifact_type") != CHARTER_ARTIFACT
        or payload.get("parent_checkpoint_manifest_sha256")
        != PARENT_CHECKPOINT_MANIFEST_SHA256
        or payload.get("material_system_schema_sha256") != (FORMAL_MATERIAL_SYSTEM_SCHEMA_SHA256 if formal_access else MATERIAL_SYSTEM_SCHEMA_SHA256)
        or payload.get("electrode_registry_sha256") != ELECTRODE_REGISTRY_SHA256
        or payload.get("config_sha256") != CONFIG_SHA256
        or payload.get("layout_sha256") != LAYOUT_SHA256
        or payload.get("trainable_parameters") != 0
        or payload.get("optimizer") != "absent"
        or payload.get("backward") is not False
        or payload.get("manual_override") is not False
        or any(not is_sha256(payload.get(field)) for field in required_hashes)

    ):
        raise ValueError("Stage 4 run charter is invalid")
    return dict(payload)


def build_ranking_artifact(
    assessments: Sequence[SemanticAssessment],
    *,
    charter_sha256: str,
    formal_access=None,
) -> dict[str, Any]:
    if not assessments or not is_sha256(charter_sha256):
        raise ValueError("Stage 4 ranking artifact inputs are invalid")
    if formal_access:
        validate_membership([x.candidate_identity_sha256 for x in assessments], formal_access)
    rows = [assessment.to_dict() for assessment in assessments]
    if [row["rank"] for row in rows] != list(range(1, len(rows) + 1)):
        raise ValueError("Stage 4 assessments are not in rank order")
    common = {
        (row["scenario_sha256"], row["semantic_query_sha256"], row["backend_provision_sha256"])
        for row in rows
    }
    if len(common) != 1:
        raise ValueError("Stage 4 ranking rows mix incomparable runs")
    return {
        "schema_version": SCHEMA_VERSION,
        "execution_version": EXECUTION_VERSION,
        "artifact_type": RANKING_ARTIFACT,
        "status": "pass",
        "state": PASS_STATE,
        "charter_sha256": charter_sha256,
        "candidate_count": len(rows),
        "frozen_forward_count": len(rows) + 3,
        "rows": rows,
        "rows_sha256": canonical_json_sha256(rows),
        "hidden_vectors_persisted": False,
        "trainable_parameters": 0,
        "optimizer": "absent",
        "backward": False,
        "manual_override": False,
        **CAPABILITY,
        **access_fields(formal_access),
        **({"ranking_scope": "complete_eligible_set" if
            {row["candidate_identity_sha256"] for row in rows} == formal_access["eligible_ids"]
            else "partial_eligible_set",
            "eligible_candidate_count": len(formal_access["eligible_ids"])} if formal_access else {}),
    }
