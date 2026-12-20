"""Strict, backend-isolated model registry and provision validation."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import yaml

from ..artifact_hashing import canonical_json_sha256, is_sha256, sha256_file
from .schemas import BACKEND_ID, EXECUTION_VERSION, STAGE2_SCHEMA_VERSION


class BackendValidationError(ValueError):
    """A backend artifact does not match its registered contract."""


@dataclass(frozen=True)
class BackendSpec:
    backend_id: str
    model_type: str
    num_hidden_layers: int
    hidden_size: int
    num_attention_heads: int
    num_key_value_heads: int
    attention_dropout: float
    torch_dtype: str
    vocab_size: int
    tokenizer_length: int
    chatml_token_ids: Mapping[str, int]
    config_file: str
    tokenizer_files: tuple[str, ...]
    index_file: str
    weight_shards: tuple[str, ...]
    runtime: Mapping[str, str]

    @property
    def required_files(self) -> tuple[str, ...]:
        return (
            self.config_file,
            *self.tokenizer_files,
            self.index_file,
            *self.weight_shards,
        )


_FORMAL_ARCHITECTURE = {
    "backend_id": BACKEND_ID,
    "model_type": "qwen2",
    "num_hidden_layers": 48,
    "hidden_size": 5120,
    "num_attention_heads": 40,
    "num_key_value_heads": 8,
    "attention_dropout": 0.0,
    "torch_dtype": "bfloat16",
    "vocab_size": 152064,
    "tokenizer_length": 151665,
    "chatml_token_ids": {
        "im_start": 151644,
        "im_end": 151645,
    },
}


def _read_mapping(path: Path) -> dict[str, Any]:
    try:
        value = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as error:
        raise BackendValidationError(f"cannot read backend registry: {error}") from error
    if not isinstance(value, dict):
        raise BackendValidationError("backend registry must be a mapping")
    return value


def load_backend_spec(path: str | Path) -> BackendSpec:
    payload = _read_mapping(Path(path))
    if payload.get("schema_version") != STAGE2_SCHEMA_VERSION:
        raise BackendValidationError("backend schema_version mismatch")
    for field, expected in _FORMAL_ARCHITECTURE.items():
        if payload.get(field) != expected:
            raise BackendValidationError(
                f"backend {field} mismatch: expected {expected!r}, "
                f"got {payload.get(field)!r}"
            )
    tokenizer_files = payload.get("tokenizer_files")
    weight_shards = payload.get("weight_shards")
    runtime = payload.get("runtime")
    if (
        not isinstance(tokenizer_files, list)
        or not tokenizer_files
        or not all(isinstance(item, str) and item for item in tokenizer_files)
        or not isinstance(weight_shards, list)
        or len(weight_shards) != 6
        or not all(isinstance(item, str) and item for item in weight_shards)
        or len(set(tokenizer_files + weight_shards)) != len(tokenizer_files + weight_shards)
        or not isinstance(runtime, dict)
        or runtime != {"transformers": "4.40.2"}
    ):
        raise BackendValidationError("backend file or runtime registry is invalid")
    return BackendSpec(
        backend_id=payload["backend_id"],
        model_type=payload["model_type"],
        num_hidden_layers=payload["num_hidden_layers"],
        hidden_size=payload["hidden_size"],
        num_attention_heads=payload["num_attention_heads"],
        num_key_value_heads=payload["num_key_value_heads"],
        attention_dropout=payload["attention_dropout"],
        torch_dtype=payload["torch_dtype"],
        vocab_size=payload["vocab_size"],
        tokenizer_length=payload["tokenizer_length"],
        chatml_token_ids=dict(payload["chatml_token_ids"]),
        config_file=str(payload["config_file"]),
        tokenizer_files=tuple(tokenizer_files),
        index_file=str(payload["index_file"]),
        weight_shards=tuple(weight_shards),
        runtime=dict(runtime),
    )


def _validate_model_config(root: Path, spec: BackendSpec) -> None:
    try:
        payload = json.loads((root / spec.config_file).read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise BackendValidationError(f"invalid backend config.json: {error}") from error
    for field in (
        "model_type",
        "num_hidden_layers",
        "hidden_size",
        "num_attention_heads",
        "num_key_value_heads",
        "attention_dropout",
        "torch_dtype",
        "vocab_size",
    ):
        if payload.get(field) != getattr(spec, field):
            raise BackendValidationError(f"backend config {field} mismatch")


def _file_records(root: Path, names: tuple[str, ...]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for name in sorted(names):
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts:
            raise BackendValidationError("backend registry contains an unsafe path")
        path = root / relative
        if not path.is_file():
            raise BackendValidationError(f"backend required file is missing: {name}")
        records.append(
            {
                "path": name,
                "size_bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    return records


def build_backend_provision_manifest(
    model_root: str | Path,
    spec: BackendSpec,
    *,
    provisioned_at: str,
    runtime_versions: Mapping[str, str],
) -> dict[str, Any]:
    root = Path(model_root).expanduser().resolve()
    _validate_model_config(root, spec)
    files = _file_records(root, spec.required_files)
    by_name = {record["path"]: record for record in files}
    tokenizer_records = [by_name[name] for name in sorted(spec.tokenizer_files)]
    normalized_runtime_versions = {
        key: runtime_versions[key] for key in ("python", "transformers")
    }
    return {
        "schema_version": STAGE2_SCHEMA_VERSION,
        "execution_version": EXECUTION_VERSION,
        "backend_id": spec.backend_id,
        "model_type": spec.model_type,
        "num_hidden_layers": spec.num_hidden_layers,
        "hidden_size": spec.hidden_size,
        "num_attention_heads": spec.num_attention_heads,
        "num_key_value_heads": spec.num_key_value_heads,
        "attention_dropout": spec.attention_dropout,
        "torch_dtype": spec.torch_dtype,
        "vocab_size": spec.vocab_size,
        "tokenizer_length": spec.tokenizer_length,
        "chatml_token_ids": dict(spec.chatml_token_ids),
        "provisioned_at": provisioned_at,
        "runtime_versions": normalized_runtime_versions,
        "files": files,
        "aggregate_sha256": canonical_json_sha256(files),
        "tokenizer_sha256": canonical_json_sha256(tokenizer_records),
        "candidate_library_accessed": False,
        "sealed_data_accessed": False,
    }


def validate_backend_provision(
    model_root: str | Path,
    spec: BackendSpec,
    manifest: Mapping[str, Any],
    *,
    expected_tokenizer_sha256: str | None = None,
) -> Mapping[str, Any]:
    root = Path(model_root).expanduser().resolve()
    architecture_fields = (
        "backend_id",
        "model_type",
        "num_hidden_layers",
        "hidden_size",
        "num_attention_heads",
        "num_key_value_heads",
        "attention_dropout",
        "torch_dtype",
        "vocab_size",
        "tokenizer_length",
        "chatml_token_ids",
    )
    if (
        manifest.get("schema_version") != STAGE2_SCHEMA_VERSION
        or manifest.get("execution_version") != EXECUTION_VERSION
        or any(
            manifest.get(field) != getattr(spec, field)
            for field in architecture_fields
        )
        or manifest.get("candidate_library_accessed") is not False
        or manifest.get("sealed_data_accessed") is not False
    ):
        raise BackendValidationError("backend manifest identity mismatch")
    runtime_versions = manifest.get("runtime_versions")
    if (
        not isinstance(runtime_versions, Mapping)
        or not isinstance(runtime_versions.get("python"), str)
        or not (
            runtime_versions["python"] == "3.10"
            or runtime_versions["python"].startswith("3.10.")
        )
        or runtime_versions.get("transformers") != spec.runtime["transformers"]
    ):
        raise BackendValidationError("backend runtime version mismatch")
    _validate_model_config(root, spec)
    actual_files = _file_records(root, spec.required_files)
    if manifest.get("files") != actual_files:
        raise BackendValidationError("backend file size or hash mismatch")
    aggregate = canonical_json_sha256(actual_files)
    if not is_sha256(manifest.get("aggregate_sha256")) or manifest["aggregate_sha256"] != aggregate:
        raise BackendValidationError("backend aggregate hash mismatch")
    by_name = {record["path"]: record for record in actual_files}
    tokenizer_hash = canonical_json_sha256(
        [by_name[name] for name in sorted(spec.tokenizer_files)]
    )
    if manifest.get("tokenizer_sha256") != tokenizer_hash:
        raise BackendValidationError("backend tokenizer hash mismatch")
    if expected_tokenizer_sha256 is not None and tokenizer_hash != expected_tokenizer_sha256:
        raise BackendValidationError("backend tokenizer hash does not match run")
    return manifest
