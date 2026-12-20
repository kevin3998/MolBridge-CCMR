from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from safetensors.torch import load_file, save_file
from torch import nn

from .graph_encoder import sha256_file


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
}


@dataclass(frozen=True)
class Stage1BCheckpointResult:
    bridge_path: Path
    heads_path: Path
    manifest_path: Path
    manifest: dict


def _prefixed_state(prefix: str, module: nn.Module) -> dict:
    return {f"{prefix}.{key}": value.detach().cpu() for key, value in module.state_dict().items()}


def save_stage1b_checkpoint(
    output_dir: str | Path,
    *,
    fusion: nn.Module,
    qformer: nn.Module,
    heads: nn.Module,
    provenance: Mapping[str, Any],
) -> Stage1BCheckpointResult:
    missing = REQUIRED_PROVENANCE - set(provenance)
    if missing:
        raise ValueError(f"Stage 1B checkpoint provenance is missing: {sorted(missing)}")
    output = Path(output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    bridge_path = output / "bridge.safetensors"
    heads_path = output / "auxiliary_heads.safetensors"
    bridge_state = {
        **_prefixed_state("fusion", fusion),
        **_prefixed_state("qformer", qformer),
    }
    heads_state = _prefixed_state("heads", heads)
    temporary_bridge = output / ".bridge.safetensors.tmp"
    temporary_heads = output / ".auxiliary_heads.safetensors.tmp"
    save_file(bridge_state, str(temporary_bridge))
    save_file(heads_state, str(temporary_heads))
    temporary_bridge.replace(bridge_path)
    temporary_heads.replace(heads_path)
    manifest = {
        "schema_version": 1,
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
    return Stage1BCheckpointResult(
        bridge_path=bridge_path,
        heads_path=heads_path,
        manifest_path=manifest_path,
        manifest=manifest,
    )


def _expected_state(fusion: nn.Module, qformer: nn.Module, heads: nn.Module) -> tuple[dict, dict]:
    bridge = {
        **{f"fusion.{key}": value for key, value in fusion.state_dict().items()},
        **{f"qformer.{key}": value for key, value in qformer.state_dict().items()},
    }
    head_state = {f"heads.{key}": value for key, value in heads.state_dict().items()}
    return bridge, head_state


def load_stage1b_checkpoint(
    manifest_path: str | Path,
    *,
    fusion: nn.Module,
    qformer: nn.Module,
    heads: nn.Module,
    expected_encoder_sha256: str,
) -> dict:
    path = Path(manifest_path).expanduser().resolve()
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if not manifest.get("bridge_trained"):
        raise ValueError("Stage 1B checkpoint is not marked as trained.")
    if manifest.get("encoder_sha256") != expected_encoder_sha256:
        raise ValueError("Stage 1B checkpoint encoder SHA256 provenance mismatch.")
    bridge_path = Path(manifest["bridge_path"])
    heads_path = Path(manifest["heads_path"])
    if sha256_file(bridge_path) != manifest["bridge_sha256"]:
        raise ValueError("Stage 1B bridge checkpoint SHA256 mismatch.")
    if sha256_file(heads_path) != manifest["heads_sha256"]:
        raise ValueError("Stage 1B auxiliary heads SHA256 mismatch.")
    bridge_state = load_file(str(bridge_path), device="cpu")
    heads_state = load_file(str(heads_path), device="cpu")
    expected_bridge, expected_heads = _expected_state(fusion, qformer, heads)
    if sorted(bridge_state) != manifest.get("bridge_state_keys"):
        raise ValueError("Stage 1B bridge state key manifest mismatch.")
    if sorted(heads_state) != manifest.get("heads_state_keys"):
        raise ValueError("Stage 1B heads state key manifest mismatch.")
    if set(bridge_state) != set(expected_bridge) or set(heads_state) != set(expected_heads):
        raise ValueError("Stage 1B checkpoint parameters do not strictly match the model.")
    fusion.load_state_dict(
        {key.removeprefix("fusion."): value for key, value in bridge_state.items() if key.startswith("fusion.")},
        strict=True,
    )
    qformer.load_state_dict(
        {key.removeprefix("qformer."): value for key, value in bridge_state.items() if key.startswith("qformer.")},
        strict=True,
    )
    heads.load_state_dict(
        {key.removeprefix("heads."): value for key, value in heads_state.items()},
        strict=True,
    )
    if hasattr(qformer, "bridge_trained"):
        qformer.bridge_trained = True
    if hasattr(qformer, "bridge_checkpoint_provenance"):
        qformer.bridge_checkpoint_provenance = dict(manifest)
    return manifest
