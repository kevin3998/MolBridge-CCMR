"""ChemDFM CPU audit and fail-closed GPU evidence contracts for seed 42."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from transformers import AutoConfig, AutoTokenizer

from .backend import (
    BackendValidationError,
    load_backend_spec,
    validate_backend_provision,
)
from ..artifact_hashing import canonical_json_sha256, is_sha256, sha256_file
from .schemas import EXECUTION_VERSION, STAGE2_SCHEMA_VERSION
from .trainable import FORMAL_ADAPTER_PARAMETER_COUNT


SCHEMA_VERSION = STAGE2_SCHEMA_VERSION


PEAK_MEMORY_LIMIT_BYTES = 44 * 1024**3
FORMAL_MICROBATCHES = (8, 4, 2, 1)
FORMAL_WORLD_SIZE = 4
FORMAL_GLOBAL_BATCH_SIZE = 128
FORMAL_PROBE_PROFILE = "formal_task_plan_full_sequence_envelope_v3"
FORMAL_PROBE_SEQUENCE_LENGTH = 110
CUDA_ALLOCATOR_CONFIG = "expandable_segments:True"


def validate_cuda_allocator_environment(
    environment: Mapping[str, str] | None = None,
) -> str:
    values = os.environ if environment is None else environment
    if values.get("PYTORCH_CUDA_ALLOC_CONF") != CUDA_ALLOCATOR_CONFIG:
        raise ValueError(
            "formal Stage 2 requires PYTORCH_CUDA_ALLOC_CONF="
            "expandable_segments:True"
        )
    return CUDA_ALLOCATOR_CONFIG


def publish_json_artifact(path: str | Path, payload: object) -> str:
    """Atomically publish canonical JSON without replacing an existing artifact."""

    output = Path(path).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=output.parent,
            prefix=f".{output.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary, output)
        return sha256_file(output)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _read_json(path: Path, *, label: str) -> dict:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"{label} is unreadable") from error
    if not isinstance(payload, dict):
        raise ValueError(f"{label} must contain one JSON object")
    return payload


def _normalized_dtype(value: object) -> str:
    return str(value).removeprefix("torch.")


def _validate_weight_index(model_root: Path, index_file: str, shards: Sequence[str]) -> str:
    index_path = model_root / index_file
    payload = _read_json(index_path, label="ChemDFM weight index")
    weight_map = payload.get("weight_map")
    if (
        not isinstance(weight_map, dict)
        or not weight_map
        or not all(
            isinstance(key, str) and key and isinstance(value, str) and value
            for key, value in weight_map.items()
        )
        or set(weight_map.values()) != set(shards)
    ):
        raise BackendValidationError(
            "ChemDFM weight index does not reference exactly the six registered shards"
        )
    return canonical_json_sha256(weight_map)


def build_cpu_backend_audit(
    *,
    model_root: str | Path,
    backend_spec_path: str | Path,
    backend_provision_manifest_path: str | Path,
    runtime_versions: Mapping[str, str],
    tokenizer_loader: Callable[..., Any] = AutoTokenizer.from_pretrained,
    config_loader: Callable[..., Any] = AutoConfig.from_pretrained,
    formal: bool = True,
) -> dict:
    root = Path(model_root).expanduser().resolve()
    spec = load_backend_spec(backend_spec_path)
    provision_path = Path(backend_provision_manifest_path).expanduser().resolve()
    provision = _read_json(provision_path, label="backend provision manifest")
    validate_backend_provision(root, spec, provision)
    weight_map_sha256 = _validate_weight_index(root, spec.index_file, spec.weight_shards)
    load_kwargs = {"local_files_only": True, "trust_remote_code": False}
    config = config_loader(str(root), **load_kwargs)
    expected_architecture = {
        "model_type": spec.model_type,
        "num_hidden_layers": spec.num_hidden_layers,
        "hidden_size": spec.hidden_size,
        "num_attention_heads": spec.num_attention_heads,
        "num_key_value_heads": spec.num_key_value_heads,
        "attention_dropout": spec.attention_dropout,
        "vocab_size": spec.vocab_size,
    }
    if any(getattr(config, field, None) != value for field, value in expected_architecture.items()):
        raise BackendValidationError("CPU-loaded ChemDFM config architecture mismatch")
    if _normalized_dtype(getattr(config, "torch_dtype", None)) != spec.torch_dtype:
        raise BackendValidationError("CPU-loaded ChemDFM config dtype mismatch")
    tokenizer = tokenizer_loader(str(root), **load_kwargs)
    token_ids = {
        "im_start": tokenizer.convert_tokens_to_ids("<|im_start|>"),
        "im_end": tokenizer.convert_tokens_to_ids("<|im_end|>"),
    }
    if (
        len(tokenizer) != spec.tokenizer_length
        or tokenizer.padding_side != "right"
        or token_ids != dict(spec.chatml_token_ids)
        or any(
            not isinstance(value, int)
            or value < 0
            or value >= spec.vocab_size
            or value == tokenizer.unk_token_id
            for value in token_ids.values()
        )
        or token_ids["im_start"] == token_ids["im_end"]
    ):
        raise BackendValidationError("ChemDFM tokenizer ChatML contract mismatch")
    if (
        runtime_versions.get("transformers") != spec.runtime["transformers"]
        or not str(runtime_versions.get("python", "")).startswith("3.10")
    ):
        raise BackendValidationError("CPU backend audit runtime version mismatch")
    return {
        "schema_version": SCHEMA_VERSION,
        "execution_version": EXECUTION_VERSION,
        "artifact_type": "chemdfm_stage2_cpu_audit",
        "status": "pass",
        "formal": formal,
        "source": "chemdfm_read_only" if formal else "synthetic_nonbenchmark",
        "backend_id": spec.backend_id,
        "backend_provision_manifest_sha256": sha256_file(provision_path),
        "backend_aggregate_sha256": provision["aggregate_sha256"],
        "tokenizer_sha256": provision["tokenizer_sha256"],
        "weight_map_sha256": weight_map_sha256,
        "tokenizer_length": len(tokenizer),
        "tokenizer_padding_side": tokenizer.padding_side,
        "chatml_token_ids": token_ids,
        "runtime_versions": {
            key: runtime_versions[key] for key in ("python", "transformers")
        },
        "weights_loaded": False,
        "gpu_accessed": False,
        "candidate_library_accessed": False,
        "sealed_data_accessed": False,
    }


def evaluate_microbatch_matrix(
    results: Sequence[Mapping[str, Any]],
    *,
    world_size: int,
    global_batch_size: int,
) -> dict:
    if world_size != FORMAL_WORLD_SIZE or global_batch_size != FORMAL_GLOBAL_BATCH_SIZE:
        raise ValueError("formal ChemDFM gate requires world size 4 and global batch 128")
    by_size = {record.get("microbatch_size"): dict(record) for record in results}
    if len(by_size) != len(results) or set(by_size) != set(FORMAL_MICROBATCHES):
        raise ValueError("microbatch evidence must contain exactly 8, 4, 2, and 1")
    for size in FORMAL_MICROBATCHES:
        record = by_size[size]
        proof_fields = (
            "adapter_gradients_finite",
            "adapter_updated",
            "chemdfm_gradients_absent",
            "chemdfm_parameters_unchanged",
        )
        if (
            record.get("status") not in {"pass", "oom"}
            or not isinstance(record.get("steps_completed"), int)
            or record["steps_completed"] < 0
            or not isinstance(record.get("peak_memory_bytes"), int)
            or record["peak_memory_bytes"] < 0
            or not isinstance(record.get("all_losses_finite"), bool)
            or any(not isinstance(record.get(field), bool) for field in proof_fields)
            or record.get("probe_profile") != FORMAL_PROBE_PROFILE
            or record.get("sequence_length") != FORMAL_PROBE_SEQUENCE_LENGTH
            or record.get("combined_batch_size") != 2 * size
            or record.get("activation_token_count")
            != 2 * size * FORMAL_PROBE_SEQUENCE_LENGTH
            or record.get("cuda_allocator_config") != CUDA_ALLOCATOR_CONFIG
            or (
                record.get("status") == "pass"
                and any(record[field] is not True for field in proof_fields)
            )
        ):
            raise ValueError(
                "microbatch evidence record is invalid or lacks the formal sequence envelope"
            )
    one = by_size[1]
    reason = None
    if one["status"] != "pass":
        reason = "microbatch_1_failed"
    elif one["all_losses_finite"] is not True:
        reason = "microbatch_1_nonfinite"
    elif one["peak_memory_bytes"] >= PEAK_MEMORY_LIMIT_BYTES:
        reason = "microbatch_1_peak_memory"
    if reason is not None:
        return {
            "schema_version": SCHEMA_VERSION,
            "execution_version": EXECUTION_VERSION,
            "artifact_type": "chemdfm_microbatch_matrix",
            "status": "blocked",
            "reason": reason,
            "world_size": world_size,
            "global_batch_size": global_batch_size,
            "peak_limit_bytes": PEAK_MEMORY_LIMIT_BYTES,
            "selected_microbatch_size": None,
            "gradient_accumulation_steps": None,
            "results": [by_size[size] for size in FORMAL_MICROBATCHES],
        }
    passing = [
        size
        for size in FORMAL_MICROBATCHES
        if by_size[size]["status"] == "pass"
        and by_size[size]["steps_completed"] == 50
        and by_size[size]["all_losses_finite"] is True
        and by_size[size]["adapter_gradients_finite"] is True
        and by_size[size]["adapter_updated"] is True
        and by_size[size]["chemdfm_gradients_absent"] is True
        and by_size[size]["chemdfm_parameters_unchanged"] is True
        and by_size[size]["peak_memory_bytes"] < PEAK_MEMORY_LIMIT_BYTES
        and global_batch_size % (world_size * size) == 0
    ]
    if not passing:
        raise ValueError("microbatch evidence has no valid 50-step configuration")
    selected = max(passing)
    return {
        "schema_version": SCHEMA_VERSION,
        "execution_version": EXECUTION_VERSION,
        "artifact_type": "chemdfm_microbatch_matrix",
        "status": "pass",
        "reason": None,
        "world_size": world_size,
        "global_batch_size": global_batch_size,
        "peak_limit_bytes": PEAK_MEMORY_LIMIT_BYTES,
        "selected_microbatch_size": selected,
        "gradient_accumulation_steps": global_batch_size // (world_size * selected),
        "results": [by_size[size] for size in FORMAL_MICROBATCHES],
    }


def build_gpu_validation_manifest(
    *,
    backend_manifest_sha256: str,
    cpu_audit_manifest_sha256: str,
    microbatch_artifact_sha256: str,
    microbatch_artifact: Mapping[str, Any],
    trainable_audit: Mapping[str, Any],
    gpu_inventory_sha256: str,
) -> dict:
    hashes = (
        backend_manifest_sha256,
        cpu_audit_manifest_sha256,
        microbatch_artifact_sha256,
        gpu_inventory_sha256,
    )
    if any(not is_sha256(value) for value in hashes):
        raise ValueError("GPU validation provenance must contain SHA256 values")
    if (
        microbatch_artifact.get("schema_version") != SCHEMA_VERSION
        or microbatch_artifact.get("execution_version") != EXECUTION_VERSION
        or microbatch_artifact.get("artifact_type") != "chemdfm_microbatch_matrix"
        or microbatch_artifact.get("status") != "pass"
        or microbatch_artifact.get("world_size") != 4
        or microbatch_artifact.get("global_batch_size") != 128
    ):
        raise ValueError("GPU validation requires a passing formal microbatch artifact")
    if (
        trainable_audit.get("update_policy_mode") != "molecular_adapter_only"
        or trainable_audit.get("adapter_parameter_count") != 12_079_872
        or trainable_audit.get("chemdfm_trainable_parameter_count") != 0
        or trainable_audit.get("total_trainable_parameter_count") != 12_079_872
        or trainable_audit.get("base_model_frozen") is not True
        or trainable_audit.get("attention_frozen") is not True
        or trainable_audit.get("mlp_frozen") is not True
        or trainable_audit.get("lm_head_frozen") is not True
        or trainable_audit.get("unexpected_trainable_parameters") != []
    ):
        raise ValueError("GPU trainable/freeze audit is invalid")
    selected = next(
        (
            record
            for record in microbatch_artifact.get("results", ())
            if record.get("microbatch_size")
            == microbatch_artifact["selected_microbatch_size"]
        ),
        None,
    )
    if (
        not isinstance(selected, Mapping)
        or selected.get("backend_provision_sha256") != backend_manifest_sha256
        or selected.get("trainable_audit_sha256")
        != canonical_json_sha256(trainable_audit)
        or selected.get("gpu_inventory_sha256") != gpu_inventory_sha256
        or selected.get("adapter_gradients_finite") is not True
        or selected.get("adapter_updated") is not True
        or selected.get("chemdfm_gradients_absent") is not True
        or selected.get("chemdfm_parameters_unchanged") is not True
        or selected.get("cuda_allocator_config") != CUDA_ALLOCATOR_CONFIG
    ):
        raise ValueError("GPU validation selected probe provenance is inconsistent")
    return {
        "schema_version": SCHEMA_VERSION,
        "execution_version": EXECUTION_VERSION,
        "artifact_type": "chemdfm_stage2_gpu_validation",
        "status": "pass",
        "backend_id": "chemdfm_v2_14b",
        "backend_manifest_sha256": backend_manifest_sha256,
        "cpu_audit_manifest_sha256": cpu_audit_manifest_sha256,
        "microbatch_artifact_sha256": microbatch_artifact_sha256,
        "gpu_inventory_sha256": gpu_inventory_sha256,
        "trainable_audit_sha256": canonical_json_sha256(trainable_audit),
        "update_policy_mode": "molecular_adapter_only",
        "adapter_parameter_count": FORMAL_ADAPTER_PARAMETER_COUNT,
        "chemdfm_trainable_parameter_count": 0,
        "total_trainable_parameter_count": FORMAL_ADAPTER_PARAMETER_COUNT,
        "base_model_frozen": True,
        "attention_frozen": True,
        "mlp_frozen": True,
        "lm_head_frozen": True,
        "adapter_gradients_finite": True,
        "adapter_updated": True,
        "chemdfm_gradients_absent": True,
        "chemdfm_parameters_unchanged": True,
        "cuda_allocator_config": CUDA_ALLOCATOR_CONFIG,
        "selected_microbatch_size": microbatch_artifact[
            "selected_microbatch_size"
        ],
        "gradient_accumulation_steps": microbatch_artifact[
            "gradient_accumulation_steps"
        ],
        "global_batch_size": 128,
        "world_size": 4,
        "gpu_accessed": True,
        "candidate_library_accessed": False,
        "sealed_data_accessed": False,
    }
