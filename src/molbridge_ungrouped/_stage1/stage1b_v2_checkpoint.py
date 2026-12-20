from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from safetensors.torch import load_file, save_file
from torch import nn

from .graph_encoder import sha256_file


ARCHITECTURE_VERSION = "stage1b_v2_explicit_motif_slots"
EXECUTION_VERSION = "stage1b_v2_static_batched_v1"
REQUIRED_PROVENANCE = {
    "encoder_sha256",
    "dataset_sha256",
    "dataset_manifest_sha256",
    "canonical_dataset_hash",
    "split_hash",
    "config_hash",
    "git_commit",
    "seed",
    "validation_composite",
    "execution_version",
    "parent_dataset_manifest_sha256",
    "static_field_registry_hash",
    "performance_validation_artifact_sha256",
}


@dataclass(frozen=True)
class Stage1BV2CheckpointResult:
    bridge_path: Path
    heads_path: Path
    manifest_path: Path
    manifest: dict


def _state(prefix: str, module: nn.Module) -> dict:
    return {
        f"{prefix}.{key}": value.detach().cpu()
        for key, value in module.state_dict().items()
    }


def save_stage1b_v2_checkpoint(
    output_dir: str | Path,
    *,
    fusion: nn.Module,
    bridge: nn.Module,
    heads: nn.Module,
    provenance: Mapping[str, Any],
) -> Stage1BV2CheckpointResult:
    missing = REQUIRED_PROVENANCE - set(provenance)
    if missing:
        raise ValueError(f"Stage 1B-v2 checkpoint provenance is missing: {sorted(missing)}")
    output = Path(output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    bridge_path = output / "bridge.safetensors"
    heads_path = output / "auxiliary_heads.safetensors"
    bridge_state = {
        **_state("fusion", fusion),
        **_state("bridge", bridge),
    }
    heads_state = _state("heads", heads)
    temporary_bridge = output / ".bridge.safetensors.tmp"
    temporary_heads = output / ".auxiliary_heads.safetensors.tmp"
    save_file(bridge_state, str(temporary_bridge))
    save_file(heads_state, str(temporary_heads))
    temporary_bridge.replace(bridge_path)
    temporary_heads.replace(heads_path)
    manifest = {
        "schema_version": 3,
        "architecture_version": ARCHITECTURE_VERSION,
        "bridge_trained": True,
        **dict(provenance),
        "bridge_path": str(bridge_path),
        "heads_path": str(heads_path),
        "bridge_sha256": sha256_file(bridge_path),
        "heads_sha256": sha256_file(heads_path),
        "bridge_state_keys": sorted(bridge_state),
        "heads_state_keys": sorted(heads_state),
        "strict_load": {"missing_keys": [], "unexpected_keys": []},
    }
    manifest_path = output / "manifest.json"
    temporary_manifest = output / ".manifest.json.tmp"
    temporary_manifest.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    temporary_manifest.replace(manifest_path)
    return Stage1BV2CheckpointResult(
        bridge_path, heads_path, manifest_path, manifest
    )


def load_stage1b_v2_checkpoint(
    manifest_path: str | Path,
    *,
    fusion: nn.Module,
    bridge: nn.Module,
    heads: nn.Module,
    expected_encoder_sha256: str,
) -> dict:
    path = Path(manifest_path).expanduser().resolve()
    manifest = json.loads(path.read_text(encoding="utf-8"))
    missing = REQUIRED_PROVENANCE - manifest.keys()
    if missing:
        raise ValueError(
            f"Stage 1B-v2 checkpoint provenance is missing: {sorted(missing)}"
        )
    if manifest.get("execution_version") != EXECUTION_VERSION:
        raise ValueError("checkpoint is not from optimized Stage 1B-v2 execution")
    if manifest.get("architecture_version") != ARCHITECTURE_VERSION:
        raise ValueError("checkpoint is not the formal Stage 1B-v2 architecture")
    if not manifest.get("bridge_trained"):
        raise ValueError("Stage 1B-v2 checkpoint is not marked trained")
    if manifest.get("encoder_sha256") != expected_encoder_sha256:
        raise ValueError("Stage 1B-v2 encoder provenance mismatch")
    bridge_path = Path(manifest["bridge_path"])
    heads_path = Path(manifest["heads_path"])
    if sha256_file(bridge_path) != manifest.get("bridge_sha256"):
        raise ValueError("Stage 1B-v2 bridge SHA256 mismatch")
    if sha256_file(heads_path) != manifest.get("heads_sha256"):
        raise ValueError("Stage 1B-v2 head SHA256 mismatch")
    bridge_state = load_file(str(bridge_path), device="cpu")
    heads_state = load_file(str(heads_path), device="cpu")
    expected_bridge = {
        **_state("fusion", fusion),
        **_state("bridge", bridge),
    }
    expected_heads = _state("heads", heads)
    if sorted(bridge_state) != manifest.get("bridge_state_keys"):
        raise ValueError("Stage 1B-v2 bridge state key manifest mismatch")
    if sorted(heads_state) != manifest.get("heads_state_keys"):
        raise ValueError("Stage 1B-v2 head state key manifest mismatch")
    if set(bridge_state) != set(expected_bridge) or set(heads_state) != set(
        expected_heads
    ):
        raise ValueError("Stage 1B-v2 checkpoint state keys do not strictly match")
    fusion.load_state_dict(
        {
            key.removeprefix("fusion."): value
            for key, value in bridge_state.items()
            if key.startswith("fusion.")
        },
        strict=True,
    )
    bridge.load_state_dict(
        {
            key.removeprefix("bridge."): value
            for key, value in bridge_state.items()
            if key.startswith("bridge.")
        },
        strict=True,
    )
    heads.load_state_dict(
        {key.removeprefix("heads."): value for key, value in heads_state.items()},
        strict=True,
    )
    if hasattr(bridge, "bridge_trained"):
        bridge.bridge_trained = True
    if hasattr(bridge, "bridge_checkpoint_provenance"):
        bridge.bridge_checkpoint_provenance = dict(manifest)
    return manifest
