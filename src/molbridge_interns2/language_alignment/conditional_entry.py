"""Auditable conditional entry from Stage 1B into the seed-42 Stage 2 run."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping

import torch
import torch.nn.functional as F
from torch import Tensor
import yaml

from .bootstrap import scaffold_block_bootstrap
from .facts import build_structure_fact_registry
from .hashing import is_sha256, sha256_file
from .schemas import BOOTSTRAP_SEED


SCHEMA_VERSION = 3
EXECUTION_VERSION = "route_b_stage2_seed42_adapter_only_v1"
STAGE1B_EVIDENCE_SCHEMA_VERSION = 2
ENTRY_STAGE = "route_b_stage1b_to_stage2"
EVIDENCE_STAGE = "route_b_stage1b_stage2_entry_evidence"
REGISTERED_SEEDS = (17, 23, 42)

_COMMON_PROVENANCE_FIELDS = (
    "encoder_sha256",
    "architecture_version",
    "execution_version",
    "config_hash",
    "dataset_manifest_sha256",
    "dataset_sha256",
    "canonical_dataset_hash",
    "split_hash",
    "parent_dataset_manifest_sha256",
)
_HASH_PROVENANCE_FIELDS = {
    "encoder_sha256",
    "config_hash",
    "dataset_manifest_sha256",
    "dataset_sha256",
    "canonical_dataset_hash",
    "split_hash",
    "parent_dataset_manifest_sha256",
}
_MINIMUM_METRICS = {
    "shuffle_atom_loss_ratio": (1.10, ">="),
    "shuffle_motif_loss_ratio": (1.10, ">="),
    "shuffle_global_loss_ratio": (1.10, ">="),
    "shuffle_all_auxiliary_loss_ratio": (1.20, ">="),
    "preference_accuracy": (0.75, ">="),
    "preference_auroc": (0.80, ">="),
    "atom_cross_molecule_std": (1.0e-3, ">"),
    "motif_cross_molecule_std": (1.0e-3, ">"),
    "global_cross_molecule_std": (1.0e-3, ">"),
    "normalized_composite_gain": (0.15, ">="),
    "set_level_motif_deletion_vs_sham_lower_95": (0.0, ">"),
}
_BOOLEAN_METRICS = (
    "all_tasks_beat_baseline",
    "numerical_equivalence_pass",
    "same_process_bitwise_pass",
    "cold_start_bitwise_pass",
)


def permutation_invariant_motif_set_distance(
    baseline_tokens: Tensor,
    variant_tokens: Tensor,
) -> Tensor:
    """Return a symmetric cosine Chamfer distance over all six motif tokens."""

    if (
        baseline_tokens.ndim != 3
        or baseline_tokens.shape[1] != 16
        or tuple(variant_tokens.shape) != tuple(baseline_tokens.shape)
        or not bool(torch.isfinite(baseline_tokens).all())
        or not bool(torch.isfinite(variant_tokens).all())
    ):
        raise ValueError("motif-set distance requires paired finite [B,16,D] tensors")
    baseline = F.normalize(baseline_tokens[:, 8:14].float(), dim=-1)
    variant = F.normalize(variant_tokens[:, 8:14].float(), dim=-1)
    costs = (1.0 - torch.matmul(baseline, variant.transpose(1, 2))).clamp_min(0.0)
    return 0.5 * (costs.min(dim=2).values.mean(dim=1) + costs.min(dim=1).values.mean(dim=1))


def summarize_assignment_independent_motif_set_effect(
    baseline_tokens: Tensor,
    real_deletion_tokens: Tensor,
    sham_tokens: Tensor,
    *,
    scaffold_hashes: list[str] | tuple[str, ...],
    draws: int = 10_000,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    real = permutation_invariant_motif_set_distance(
        baseline_tokens, real_deletion_tokens
    )
    sham = permutation_invariant_motif_set_distance(baseline_tokens, sham_tokens)
    if len(scaffold_hashes) != real.shape[0]:
        raise ValueError("motif-set effects must align with scaffold identities")
    effects = (real - sham).detach().cpu().double().tolist()
    bootstrap = scaffold_block_bootstrap(
        effects,
        scaffold_hashes,
        draws=draws,
        seed=seed,
    )
    return {
        "comparison_unit": "complete_six_motif_token_set",
        "metric": "symmetric_chamfer_cosine_real_minus_sham",
        "fixed_slot_interpretability_claimed": False,
        "record_count": len(effects),
        "real_distance_mean": float(real.double().mean().item()),
        "sham_distance_mean": float(sham.double().mean().item()),
        "bootstrap": {
            "point_estimate": bootstrap.point_estimate,
            "one_sided_lower_95": bootstrap.one_sided_lower_95,
            "one_sided_upper_95": bootstrap.one_sided_upper_95,
            "draws": bootstrap.draws,
            "seed": bootstrap.seed,
            "unit_count": bootstrap.unit_count,
            "quantile_interpolation": bootstrap.quantile_interpolation,
        },
    }


def _read_json(path: Path, *, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"{label} is unreadable: {error}") from error
    if not isinstance(value, dict):
        raise ValueError(f"{label} must contain one JSON object")
    return value


def _read_yaml(path: Path, *, label: str) -> dict[str, Any]:
    try:
        value = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as error:
        raise ValueError(f"{label} is unreadable: {error}") from error
    if not isinstance(value, dict):
        raise ValueError(f"{label} must contain one mapping")
    return value


def _load_motif_set_evidence_tensor(
    path: Path,
    manifest: Mapping[str, Any],
) -> dict[str, Tensor]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    expected_keys = {
        "molecule_hash",
        "scaffold_hash",
        "real_distance",
        "sham_distance",
        "paired_effect",
    }
    if (
        not isinstance(payload, dict)
        or set(payload) != expected_keys
        or manifest.get("tensor_keys") != sorted(expected_keys)
        or any(not isinstance(value, Tensor) for value in payload.values())
    ):
        raise ValueError("motif-set evidence tensor registry is invalid")
    count = manifest.get("record_count")
    if (
        not isinstance(count, int)
        or count <= 0
        or payload["molecule_hash"].dtype != torch.uint8
        or payload["molecule_hash"].shape != (count, 32)
        or payload["scaffold_hash"].dtype != torch.uint8
        or payload["scaffold_hash"].shape != (count, 32)
        or any(
            payload[key].dtype != torch.float32
            or payload[key].shape != (count,)
            or not bool(torch.isfinite(payload[key]).all())
            for key in ("real_distance", "sham_distance", "paired_effect")
        )
    ):
        raise ValueError("motif-set evidence tensor shapes or dtypes are invalid")
    expected_effect = payload["real_distance"] - payload["sham_distance"]
    if not torch.equal(payload["paired_effect"], expected_effect):
        raise ValueError("motif-set evidence paired effect is inconsistent")
    return payload


def _relative_file(path: Path, root: Path, *, label: str) -> str:
    resolved = path.expanduser().resolve()
    try:
        relative = resolved.relative_to(root)
    except ValueError as error:
        raise ValueError(f"{label} must be inside checkpoint root") from error
    if not resolved.is_file():
        raise ValueError(f"{label} does not exist")
    return relative.as_posix()


def _load_candidates(
    checkpoint_root: Path,
    checkpoint_manifests: Mapping[int, str | Path],
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    if set(checkpoint_manifests) != set(REGISTERED_SEEDS):
        raise ValueError("checkpoint candidates must contain seeds 17, 23, and 42")
    candidates: dict[str, dict[str, Any]] = {}
    common: dict[str, Any] | None = None
    for seed in REGISTERED_SEEDS:
        path = Path(checkpoint_manifests[seed])
        relative = _relative_file(path, checkpoint_root, label=f"seed {seed} manifest")
        manifest = _read_json(path, label=f"seed {seed} checkpoint manifest")
        if manifest.get("schema_version") != 3 or manifest.get("seed") != seed:
            raise ValueError(f"seed {seed} checkpoint manifest identity is invalid")
        composite = manifest.get("validation_composite")
        if not isinstance(composite, (int, float)) or not math.isfinite(composite):
            raise ValueError(f"seed {seed} validation composite is invalid")
        provenance = {field: manifest.get(field) for field in _COMMON_PROVENANCE_FIELDS}
        if any(value in {None, ""} for value in provenance.values()) or any(
            not is_sha256(provenance[field]) for field in _HASH_PROVENANCE_FIELDS
        ):
            raise ValueError(f"seed {seed} checkpoint provenance is incomplete")
        if common is None:
            common = provenance
        elif provenance != common:
            raise ValueError("Stage 1B checkpoint provenance differs across seeds")
        for field in ("bridge_sha256", "heads_sha256"):
            if not is_sha256(manifest.get(field)):
                raise ValueError(f"seed {seed} checkpoint {field} is invalid")
        candidates[str(seed)] = {
            "checkpoint_manifest": relative,
            "checkpoint_manifest_sha256": sha256_file(path),
            "validation_composite": float(composite),
            "bridge_sha256": manifest["bridge_sha256"].lower(),
            "heads_sha256": manifest["heads_sha256"].lower(),
        }
    assert common is not None
    return candidates, common


def _validate_evidence(evidence: Mapping[str, Any], checkpoint_sha256: str) -> dict:
    if (
        evidence.get("schema_version") != STAGE1B_EVIDENCE_SCHEMA_VERSION
        or evidence.get("stage") != EVIDENCE_STAGE
        or evidence.get("status") != "conditional_evidence_pass"
        or evidence.get("seed") != 42
        or evidence.get("dataset_role") != "development_calibration_only"
        or evidence.get("checkpoint_manifest_sha256") != checkpoint_sha256
        or evidence.get("candidate_library_accessed") is not False
        or evidence.get("sealed_data_accessed") is not False
    ):
        raise ValueError("seed 42 conditional evidence provenance is invalid")
    assignment = evidence.get("assignment_gate")
    if not isinstance(assignment, Mapping):
        raise ValueError("assignment gate diagnostic is missing")
    coverage = assignment.get("coverage")
    threshold = assignment.get("threshold")
    if (
        assignment.get("status") != "fail"
        or not isinstance(coverage, (int, float))
        or not isinstance(threshold, (int, float))
        or not math.isfinite(coverage)
        or not math.isfinite(threshold)
        or float(coverage) >= float(threshold)
    ):
        raise ValueError("assignment gate must preserve the original failure")
    metrics = evidence.get("metrics")
    if not isinstance(metrics, Mapping):
        raise ValueError("seed 42 conditional evidence metrics are missing")
    for name, (threshold_value, comparison) in _MINIMUM_METRICS.items():
        value = metrics.get(name)
        if not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"{name} evidence is invalid")
        passed = value >= threshold_value if comparison == ">=" else value > threshold_value
        if not passed:
            raise ValueError(f"{name} evidence did not pass")
    for name in _BOOLEAN_METRICS:
        if metrics.get(name) is not True:
            raise ValueError(f"{name} evidence did not pass")
    return {
        "status": "fail",
        "coverage": float(coverage),
        "threshold": float(threshold),
        "blocking": False,
    }


def _write_immutable_json(path: Path, payload: Mapping[str, Any]) -> None:
    destination = path.expanduser()
    if destination.exists():
        raise FileExistsError(f"immutable conditional entry already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(destination)


def build_stage1b_conditional_evidence(
    *,
    raw_evidence_manifest_path: str | Path,
    raw_evidence_tensor_path: str | Path,
    motif_set_evidence_path: str | Path,
    checkpoint_manifest_path: str | Path,
    gate_config_path: str | Path,
    stage1b_data_manifest_path: str | Path,
    output_path: str | Path,
) -> dict[str, Any]:
    """Derive schema-2 entry evidence from immutable Stage 1B artifacts."""

    checkpoint_path = Path(checkpoint_manifest_path).expanduser().resolve()
    checkpoint = _read_json(checkpoint_path, label="seed 42 checkpoint manifest")
    checkpoint_sha256 = sha256_file(checkpoint_path)
    if checkpoint.get("schema_version") != 3 or checkpoint.get("seed") != 42:
        raise ValueError("seed 42 checkpoint identity is invalid")

    data_path = Path(stage1b_data_manifest_path).expanduser().resolve()
    data_manifest = _read_json(data_path, label="Stage 1B data manifest")
    data_sha256 = sha256_file(data_path)
    if (
        data_manifest.get("schema_version") != 3
        or data_manifest.get("status") != "pass"
        or data_manifest.get("candidate_library_accessed") is not False
        or data_manifest.get("sealed_data_accessed") is not False
    ):
        raise ValueError("Stage 1B data isolation provenance is invalid")

    raw_path = Path(raw_evidence_manifest_path).expanduser().resolve()
    raw = _read_json(raw_path, label="raw Stage 1B evidence manifest")
    raw_sha256 = sha256_file(raw_path)
    provenance = raw.get("provenance")
    if (
        raw.get("schema_version") != 1
        or raw.get("stage") != "route_b_stage1b_v2_seed_gate_evidence"
        or raw.get("seed") != 42
        or raw.get("dataset_role") != "development_calibration_only"
        or not isinstance(provenance, Mapping)
        or provenance.get("checkpoint_manifest_sha256") != checkpoint_sha256
        or provenance.get("data_manifest_sha256") != data_sha256
    ):
        raise ValueError("raw Stage 1B evidence provenance is invalid")

    tensor_path = Path(raw_evidence_tensor_path).expanduser().resolve()
    expected_tensor_path = (raw_path.parent / str(raw.get("tensor_filename", ""))).resolve()
    if (
        tensor_path != expected_tensor_path
        or not tensor_path.is_file()
        or sha256_file(tensor_path) != raw.get("tensor_sha256")
    ):
        raise ValueError("raw Stage 1B evidence tensor hash is invalid")
    tensors = torch.load(tensor_path, map_location="cpu", weights_only=True)
    tensor_keys = raw.get("tensor_keys")
    if (
        not isinstance(tensors, dict)
        or not isinstance(tensor_keys, list)
        or set(tensors) != set(tensor_keys)
        or any(not isinstance(value, Tensor) for value in tensors.values())
    ):
        raise ValueError("raw Stage 1B evidence tensor registry is invalid")
    required_comparisons = {"equivalence.cpu_cuda", "equivalence.batch_single"}
    if not required_comparisons.issubset(tensors):
        raise ValueError("raw Stage 1B equivalence tensors are incomplete")

    gates_path = Path(gate_config_path).expanduser().resolve()
    gates = _read_yaml(gates_path, label="Stage 1B gate config")
    equivalence = gates.get("equivalence")
    counterfactuals = gates.get("counterfactuals")
    if not isinstance(equivalence, Mapping) or not isinstance(
        counterfactuals, Mapping
    ):
        raise ValueError("Stage 1B gate config is incomplete")
    ceiling = equivalence.get("max_relative_frobenius_ceiling")
    if not isinstance(ceiling, (int, float)) or not math.isfinite(ceiling):
        raise ValueError("Stage 1B equivalence ceiling is invalid")
    numerical_equivalence_pass = all(
        value.ndim == 1
        and value.numel() > 0
        and bool(torch.isfinite(value).all())
        and float(value.max().item()) <= float(ceiling)
        for key, value in tensors.items()
        if key in required_comparisons
    )
    if not numerical_equivalence_pass:
        raise ValueError("Stage 1B numerical equivalence did not pass")

    raw_metrics = raw.get("structural_metrics")
    if not isinstance(raw_metrics, Mapping):
        raise ValueError("raw Stage 1B structural metrics are missing")
    threshold_registry = {
        "shuffle_atom_loss_ratio": ("shuffle_level_loss_ratio", ">="),
        "shuffle_motif_loss_ratio": ("shuffle_level_loss_ratio", ">="),
        "shuffle_global_loss_ratio": ("shuffle_level_loss_ratio", ">="),
        "shuffle_all_auxiliary_loss_ratio": ("shuffle_all_loss_ratio", ">="),
        "preference_accuracy": ("preference_accuracy", ">="),
        "preference_auroc": ("preference_auroc", ">="),
        "atom_cross_molecule_std": ("cross_molecule_std", ">"),
        "motif_cross_molecule_std": ("cross_molecule_std", ">"),
        "global_cross_molecule_std": ("cross_molecule_std", ">"),
        "normalized_composite_gain": ("normalized_composite_gain", ">="),
    }
    metrics: dict[str, Any] = {}
    for name, (threshold_name, comparison) in threshold_registry.items():
        value = raw_metrics.get(name)
        threshold = counterfactuals.get(threshold_name)
        if (
            not isinstance(value, (int, float))
            or not math.isfinite(value)
            or not isinstance(threshold, (int, float))
            or not math.isfinite(threshold)
        ):
            raise ValueError(f"{name} evidence is invalid")
        passed = value >= threshold if comparison == ">=" else value > threshold
        if not passed:
            raise ValueError(f"{name} evidence did not pass")
        metrics[name] = float(value)
    if raw_metrics.get("all_tasks_beat_baseline") is not True:
        raise ValueError("all_tasks_beat_baseline evidence did not pass")
    metrics["all_tasks_beat_baseline"] = True

    hashes = raw.get("cold_start_hashes")
    cold_start_pass = (
        isinstance(hashes, list)
        and len(hashes) == 2
        and all(is_sha256(value) for value in hashes)
        and hashes[0] == hashes[1]
    )
    same_process_pass = raw.get("same_process_bitwise_equal") is True
    if not cold_start_pass or not same_process_pass:
        raise ValueError("Stage 1B determinism evidence did not pass")

    assignment = raw.get("assignment_summary")
    if not isinstance(assignment, Mapping):
        raise ValueError("Stage 1B assignment diagnostic is missing")
    coverage = assignment.get("coverage")
    assignment_threshold = assignment.get("minimum_coverage")
    if (
        assignment.get("status") != "fail"
        or not isinstance(coverage, (int, float))
        or not math.isfinite(coverage)
        or not isinstance(assignment_threshold, (int, float))
        or not math.isfinite(assignment_threshold)
        or coverage >= assignment_threshold
    ):
        raise ValueError("Stage 1B assignment failure was not preserved")

    motif_path = Path(motif_set_evidence_path).expanduser().resolve()
    motif = _read_json(motif_path, label="motif-set evidence")
    motif_tensor_name = motif.get("tensor_filename")
    motif_tensor_path = (motif_path.parent / str(motif_tensor_name or "")).resolve()
    if (
        not isinstance(motif_tensor_name, str)
        or Path(motif_tensor_name).is_absolute()
        or not motif_tensor_path.is_relative_to(motif_path.parent)
        or not motif_tensor_path.is_file()
        or sha256_file(motif_tensor_path) != motif.get("tensor_sha256")
    ):
        raise ValueError("motif-set evidence tensor hash is invalid")
    motif_tensors = _load_motif_set_evidence_tensor(motif_tensor_path, motif)
    if (
        motif.get("fact_registry_sha256")
        != build_structure_fact_registry().registry_sha256
    ):
        raise ValueError("motif-set evidence fact registry is invalid")
    bootstrap = motif.get("bootstrap")
    lower = bootstrap.get("one_sided_lower_95") if isinstance(bootstrap, Mapping) else None
    if (
        motif.get("schema_version") != STAGE1B_EVIDENCE_SCHEMA_VERSION
        or motif.get("artifact_type")
        != "stage1b_assignment_independent_motif_set_evidence"
        or motif.get("status") != "pass"
        or motif.get("seed") != 42
        or motif.get("dataset_role") != "development_calibration_only"
        or motif.get("checkpoint_manifest_sha256") != checkpoint_sha256
        or motif.get("raw_evidence_manifest_sha256") != raw_sha256
        or motif.get("stage1b_data_manifest_sha256") != data_sha256
        or motif.get("comparison_unit") != "complete_six_motif_token_set"
        or motif.get("metric")
        != "symmetric_chamfer_cosine_real_minus_sham"
        or motif.get("fixed_slot_interpretability_claimed") is not False
        or motif.get("candidate_library_accessed") is not False
        or motif.get("sealed_data_accessed") is not False
        or not isinstance(lower, (int, float))
        or not math.isfinite(lower)
        or lower <= 0.0
        or bootstrap.get("draws") != 10_000
        or bootstrap.get("seed") != BOOTSTRAP_SEED
        or bootstrap.get("quantile_interpolation") != "linear"
    ):
        raise ValueError("assignment-independent motif-set evidence is invalid")
    scaffold_hashes = [
        bytes(row).hex() for row in motif_tensors["scaffold_hash"].tolist()
    ]
    recomputed_bootstrap = scaffold_block_bootstrap(
        motif_tensors["paired_effect"].double().tolist(),
        scaffold_hashes,
        draws=10_000,
        seed=BOOTSTRAP_SEED,
    )
    expected_statistics = {
        "point_estimate": recomputed_bootstrap.point_estimate,
        "one_sided_lower_95": recomputed_bootstrap.one_sided_lower_95,
        "one_sided_upper_95": recomputed_bootstrap.one_sided_upper_95,
    }
    if (
        not math.isclose(
            float(motif.get("real_distance_mean", math.nan)),
            float(motif_tensors["real_distance"].double().mean().item()),
            rel_tol=0.0,
            abs_tol=1.0e-12,
        )
        or not math.isclose(
            float(motif.get("sham_distance_mean", math.nan)),
            float(motif_tensors["sham_distance"].double().mean().item()),
            rel_tol=0.0,
            abs_tol=1.0e-12,
        )
        or bootstrap.get("unit_count") != recomputed_bootstrap.unit_count
        or any(
            not math.isclose(
                float(bootstrap.get(name, math.nan)),
                value,
                rel_tol=0.0,
                abs_tol=1.0e-12,
            )
            for name, value in expected_statistics.items()
        )
    ):
        raise ValueError("motif-set evidence bootstrap statistics are invalid")

    metrics.update(
        {
            "set_level_motif_deletion_vs_sham_lower_95": (
                recomputed_bootstrap.one_sided_lower_95
            ),
            "numerical_equivalence_pass": True,
            "same_process_bitwise_pass": True,
            "cold_start_bitwise_pass": True,
        }
    )
    evidence = {
        "schema_version": STAGE1B_EVIDENCE_SCHEMA_VERSION,
        "stage": EVIDENCE_STAGE,
        "status": "conditional_evidence_pass",
        "seed": 42,
        "dataset_role": "development_calibration_only",
        "checkpoint_manifest_sha256": checkpoint_sha256,
        "assignment_gate": {
            "status": "fail",
            "coverage": float(coverage),
            "threshold": float(assignment_threshold),
        },
        "metrics": metrics,
        "raw_evidence_manifest_sha256": raw_sha256,
        "raw_evidence_tensor_sha256": sha256_file(tensor_path),
        "motif_set_evidence_sha256": sha256_file(motif_path),
        "gate_config_sha256": sha256_file(gates_path),
        "stage1b_data_manifest_sha256": data_sha256,
        "candidate_library_accessed": False,
        "sealed_data_accessed": False,
    }
    _write_immutable_json(Path(output_path), evidence)
    return evidence


def build_stage1b_stage2_entry(
    *,
    checkpoint_root: str | Path,
    checkpoint_manifests: Mapping[int, str | Path],
    seed42_evidence_path: str | Path,
    waiver_decision_path: str | Path,
    output_path: str | Path,
) -> dict[str, Any]:
    root = Path(checkpoint_root).expanduser().resolve()
    if not root.is_dir():
        raise ValueError("Stage 1B checkpoint root does not exist")
    candidates, common = _load_candidates(root, checkpoint_manifests)
    selected_seed = min(
        REGISTERED_SEEDS,
        key=lambda seed: (-candidates[str(seed)]["validation_composite"], seed),
    )
    if selected_seed != 42:
        raise ValueError("frozen validation-composite selection did not choose seed 42")
    evidence_path = Path(seed42_evidence_path).expanduser().resolve()
    evidence = _read_json(evidence_path, label="seed 42 conditional evidence")
    assignment = _validate_evidence(
        evidence, candidates["42"]["checkpoint_manifest_sha256"]
    )
    decision_path = Path(waiver_decision_path).expanduser().resolve()
    if not decision_path.is_file() or not decision_path.read_text(encoding="utf-8").strip():
        raise ValueError("waiver decision document is missing or empty")
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "execution_version": EXECUTION_VERSION,
        "stage": ENTRY_STAGE,
        "entry_status": "conditional_entry_approved",
        "entry_mode": "assignment_gate_waiver",
        "selection_basis": "validation_composite_argmax",
        "selection_tie_break": "smaller_seed",
        "selected_seed": selected_seed,
        "checkpoint_candidates": candidates,
        "selected_checkpoint_manifest": candidates["42"]["checkpoint_manifest"],
        "selected_checkpoint_manifest_sha256": candidates["42"][
            "checkpoint_manifest_sha256"
        ],
        "common_checkpoint_provenance": common,
        "seed42_evidence_sha256": sha256_file(evidence_path),
        "waiver_decision_sha256": sha256_file(decision_path),
        "assignment_gate": assignment,
        "motif_token_claim": "set_level_representation_only",
        "fixed_slot_interpretability_claimed": False,
        "stage2_graph_use_gates_required": True,
        "full_stage1b_pass_claimed": False,
        "sealed_pass_claimed": False,
        "candidate_library_accessed": False,
        "sealed_data_accessed": False,
    }
    _write_immutable_json(Path(output_path), manifest)
    return manifest


def validate_stage1b_stage2_entry(
    manifest_path: str | Path,
    *,
    checkpoint_root: str | Path,
) -> dict[str, Any]:
    path = Path(manifest_path).expanduser().resolve()
    manifest = _read_json(path, label="Stage 1B to Stage 2 entry manifest")
    if (
        manifest.get("schema_version") != SCHEMA_VERSION
        or manifest.get("execution_version") != EXECUTION_VERSION
        or manifest.get("stage") != ENTRY_STAGE
        or manifest.get("entry_status") != "conditional_entry_approved"
        or manifest.get("entry_mode") != "assignment_gate_waiver"
        or manifest.get("selected_seed") != 42
        or manifest.get("selection_basis") != "validation_composite_argmax"
        or manifest.get("full_stage1b_pass_claimed") is not False
        or manifest.get("sealed_pass_claimed") is not False
        or manifest.get("fixed_slot_interpretability_claimed") is not False
        or manifest.get("stage2_graph_use_gates_required") is not True
        or manifest.get("candidate_library_accessed") is not False
        or manifest.get("sealed_data_accessed") is not False
    ):
        raise ValueError("conditional entry manifest contract is invalid")
    candidates = manifest.get("checkpoint_candidates")
    if not isinstance(candidates, Mapping) or set(candidates) != {"17", "23", "42"}:
        raise ValueError("conditional entry checkpoint candidates are invalid")
    selected = min(
        REGISTERED_SEEDS,
        key=lambda seed: (-float(candidates[str(seed)]["validation_composite"]), seed),
    )
    if selected != 42:
        raise ValueError("conditional entry checkpoint selection is invalid")
    root = Path(checkpoint_root).expanduser().resolve()
    for seed in REGISTERED_SEEDS:
        record = candidates[str(seed)]
        relative = record.get("checkpoint_manifest")
        if not isinstance(relative, str) or Path(relative).is_absolute():
            raise ValueError("conditional entry checkpoint reference is invalid")
        candidate_path = (root / relative).resolve()
        if not candidate_path.is_relative_to(root) or not candidate_path.is_file():
            raise ValueError("conditional entry checkpoint reference escaped its root")
        if sha256_file(candidate_path) != record.get("checkpoint_manifest_sha256"):
            raise ValueError(f"seed {seed} checkpoint hash mismatch")
    if (
        manifest.get("selected_checkpoint_manifest")
        != candidates["42"]["checkpoint_manifest"]
        or manifest.get("selected_checkpoint_manifest_sha256")
        != candidates["42"]["checkpoint_manifest_sha256"]
    ):
        raise ValueError("conditional entry selected checkpoint is inconsistent")
    return manifest
