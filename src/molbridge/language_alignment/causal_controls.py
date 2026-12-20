"""Pre-registered packet interventions for the Stage 2 SI controls."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import yaml
from torch import Tensor, nn

from ..artifact_hashing import canonical_json_sha256, is_sha256, sha256_file
from .adapter import build_structured_molecular_adapter


SCHEMA_VERSION = 1
EXECUTION_VERSION = "stage2_alignment_causal_controls"
CONTROL_IDS = (
    "full_bridge",
    "fixed_null",
    "cross_molecule_shuffle",
    "untrained_adapter",
    "bond_corruption",
)
PRIMARY_METRICS = (
    "binary_balanced_accuracy",
    "local_macro_f1",
    "preference_accuracy",
    "preference_auroc",
)
SECONDARY_METRICS = (
    "caption_fact_precision",
    "caption_fact_recall",
    "caption_false_fact_rate",
    "count_exact_accuracy",
    "global_unparseable",
)


def _validate_packets(tokens: Tensor, *, label: str) -> None:
    if tokens.ndim != 3 or tokens.shape[1:] != (16, 768):
        raise ValueError(f"{label} must have shape [N,16,768]")
    if tokens.shape[0] == 0 or not torch.isfinite(tokens).all():
        raise ValueError(f"{label} must be non-empty and finite")


def cross_molecule_source_indices(
    molecule_hashes: Sequence[str], *, seed: int
) -> Tensor:
    """Build one deterministic whole-dataset derangement."""

    if isinstance(seed, bool) or seed < 0 or len(molecule_hashes) < 2:
        raise ValueError("shuffle requires a nonnegative seed and at least two molecules")
    if len(set(molecule_hashes)) != len(molecule_hashes):
        raise ValueError("shuffle requires unique molecule hashes")
    if any(not is_sha256(value) for value in molecule_hashes):
        raise ValueError("shuffle molecule identities must be SHA256 values")

    order = sorted(
        range(len(molecule_hashes)),
        key=lambda index: hashlib.sha256(
            f"{EXECUTION_VERSION}\0{seed}\0{molecule_hashes[index]}".encode()
        ).digest(),
    )
    sources = [0] * len(order)
    for position, target in enumerate(order):
        sources[target] = order[(position + 1) % len(order)]
    if any(target == source for target, source in enumerate(sources)):
        raise RuntimeError("shuffle construction produced a fixed point")
    return torch.tensor(sources, dtype=torch.long)


def apply_packet_control(
    tokens: Tensor,
    control_id: str,
    *,
    source_indices: Tensor | None = None,
    corrupted_tokens: Tensor | None = None,
) -> Tensor:
    """Apply a shape-preserving molecular-packet intervention."""

    _validate_packets(tokens, label="molecular packets")
    if control_id == "full_bridge":
        return tokens.clone()
    if control_id == "fixed_null":
        return torch.zeros_like(tokens)
    if control_id == "cross_molecule_shuffle":
        if (
            source_indices is None
            or source_indices.dtype != torch.long
            or source_indices.shape != (tokens.shape[0],)
            or source_indices.device.type != "cpu"
            or sorted(source_indices.tolist()) != list(range(tokens.shape[0]))
            or torch.any(source_indices == torch.arange(tokens.shape[0])).item()
        ):
            raise ValueError("shuffle requires a CPU long derangement permutation")
        return tokens.index_select(0, source_indices.to(tokens.device))
    if control_id == "bond_corruption":
        if corrupted_tokens is None:
            raise ValueError("bond corruption requires paired corrupted packets")
        _validate_packets(corrupted_tokens, label="corrupted packets")
        if corrupted_tokens.shape != tokens.shape or corrupted_tokens.dtype != tokens.dtype:
            raise ValueError("corrupted packets must match the correct packet tensor")
        return corrupted_tokens.clone()
    if control_id == "untrained_adapter":
        raise ValueError("untrained_adapter is an adapter control, not a packet transform")
    raise ValueError(f"unknown Stage 2 causal control: {control_id}")


def build_frozen_untrained_adapter(
    *, output_dim: int = 5120, seed: int
) -> nn.Module:
    """Construct the registered adapter architecture without loading learned weights."""

    adapter = build_structured_molecular_adapter(
        output_dim=output_dim,
        mixer_depth=0,
        seed=seed,
    )
    adapter.eval()
    for parameter in adapter.parameters():
        parameter.requires_grad_(False)
    return adapter


def load_causal_control_config(path: str | Path) -> dict[str, Any]:
    source = Path(path).expanduser().resolve()
    try:
        payload = yaml.safe_load(source.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as error:
        raise ValueError(f"cannot read causal-control config: {error}") from error
    expected = {
        "schema_version",
        "execution_version",
        "experiment_id",
        "output_root",
        "source",
        "evaluation",
        "controls",
        "statistics",
        "isolation",
    }
    if not isinstance(payload, dict) or set(payload) != expected:
        raise ValueError("causal-control config fields are invalid")
    source_contract = payload.get("source")
    evaluation = payload.get("evaluation")
    statistics = payload.get("statistics")
    isolation = payload.get("isolation")
    if (
        payload.get("schema_version") != SCHEMA_VERSION
        or payload.get("execution_version") != EXECUTION_VERSION
        or payload.get("controls") != list(CONTROL_IDS)
        or not isinstance(source_contract, Mapping)
        or not all(
            is_sha256(source_contract.get(field))
            for field in (
                "main_checkpoint_manifest_sha256",
                "release_manifest_sha256",
                "campaign_manifest_sha256",
                "development_task_plan_sha256",
                "development_cache_sha256",
            )
        )
        or not isinstance(evaluation, Mapping)
        or evaluation.get("dataset_role") != "post_selection_si_diagnostic"
        or evaluation.get("record_count") != 20_000
        or evaluation.get("primary_metrics") != list(PRIMARY_METRICS)
        or evaluation.get("secondary_metrics") != list(SECONDARY_METRICS)
        or not isinstance(statistics, Mapping)
        or statistics.get("bootstrap_unit") != "complete_scaffold"
        or statistics.get("draws") != 10_000
        or statistics.get("paired_full_minus_control") is not True
        or not isinstance(isolation, Mapping)
        or isolation
        != {
            "candidate_library_accessed": False,
            "sealed_data_accessed": False,
            "graph_use_executed": False,
            "model_forward_executed": False,
            "training_performed": False,
            "threshold_changes_allowed": False,
            "prompt_changes_allowed": False,
            "parser_changes_allowed": False,
        }
    ):
        raise ValueError("causal-control config contract mismatch")
    return payload


def build_prepared_charter(config_path: str | Path) -> dict[str, Any]:
    """Build a no-data-access charter; this never loads a model or task record."""

    source = Path(config_path).expanduser().resolve()
    config = load_causal_control_config(source)
    charter = {
        **config,
        "artifact_type": "stage2_alignment_causal_controls_charter",
        "status": "prepared_not_run",
        "config_sha256": sha256_file(source),
    }
    charter["charter_sha256"] = canonical_json_sha256(charter)
    return charter


def write_prepared_charter(
    config_path: str | Path, output_dir: str | Path
) -> Path:
    charter = build_prepared_charter(config_path)
    output = Path(output_dir).expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"causal-control output already exists: {output}")
    output.mkdir(parents=True)
    path = output / "experiment-charter.json"
    path.write_text(json.dumps(charter, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path
