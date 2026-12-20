from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from statistics import NormalDist
from typing import Any, Mapping, Sequence

import torch
from torch import Tensor

from .stage1b_v2_counterfactuals import AssignedSlotEffects
from .stage1b_v2_supervision import PackedSlotAssignment


@dataclass(frozen=True)
class MoleculeEquivalenceMetrics:
    relative_frobenius: Tensor
    absolute_frobenius: Tensor
    absolute_max: Tensor
    whole_tensor_cosine_distance: Tensor
    slot_cosine_distance: Tensor
    global_absolute_max: float


def _cosine_distance(left: Tensor, right: Tensor, dim: int) -> Tensor:
    left_norm = torch.linalg.vector_norm(left, dim=dim)
    right_norm = torch.linalg.vector_norm(right, dim=dim)
    denominator = left_norm * right_norm
    dot = (left * right).sum(dim=dim)
    cosine = dot / denominator.clamp_min(torch.finfo(left.dtype).tiny)
    both_zero = (left_norm == 0) & (right_norm == 0)
    exactly_one_zero = (left_norm == 0) ^ (right_norm == 0)
    cosine = torch.where(both_zero, torch.ones_like(cosine), cosine)
    cosine = torch.where(exactly_one_zero, torch.zeros_like(cosine), cosine)
    return (1.0 - cosine.clamp(-1.0, 1.0)).clamp_min(0.0)


def molecule_equivalence_metrics(
    reference: Tensor,
    candidate: Tensor,
    *,
    epsilon: float = 1e-12,
) -> MoleculeEquivalenceMetrics:
    """Measure equivalence per molecule over the full token tensor.

    The relative error denominator is always the first (reference) tensor.
    The global elementwise maximum is returned for diagnosis but is not a
    pass/fail statistic.
    """

    if reference.shape != candidate.shape or reference.ndim != 3:
        raise ValueError("equivalence tensors must share shape [B,T,H]")
    if epsilon <= 0:
        raise ValueError("relative error epsilon must be positive")
    if not (reference.is_floating_point() and candidate.is_floating_point()):
        raise ValueError("equivalence tensors must be floating point")
    difference = candidate - reference
    flat_difference = difference.flatten(start_dim=1)
    flat_reference = reference.flatten(start_dim=1)
    flat_candidate = candidate.flatten(start_dim=1)
    absolute_frobenius = torch.linalg.vector_norm(flat_difference, dim=1)
    reference_frobenius = torch.linalg.vector_norm(flat_reference, dim=1)
    relative_frobenius = absolute_frobenius / reference_frobenius.clamp_min(epsilon)
    absolute_max = flat_difference.abs().max(dim=1).values
    whole_cosine = _cosine_distance(flat_reference, flat_candidate, dim=1)
    slot_cosine = _cosine_distance(reference, candidate, dim=2)
    return MoleculeEquivalenceMetrics(
        relative_frobenius=relative_frobenius,
        absolute_frobenius=absolute_frobenius,
        absolute_max=absolute_max,
        whole_tensor_cosine_distance=whole_cosine,
        slot_cosine_distance=slot_cosine,
        global_absolute_max=float(difference.abs().max().item()),
    )


def wilson_one_sided_upper(
    successes: int,
    trials: int,
    *,
    confidence_level: float = 0.95,
) -> float:
    if trials <= 0 or not 0 <= successes <= trials:
        raise ValueError("Wilson interval requires 0 <= successes <= trials")
    if not 0.5 < confidence_level < 1.0:
        raise ValueError("confidence level must lie between 0.5 and 1")
    proportion = successes / trials
    z = NormalDist().inv_cdf(confidence_level)
    z_squared = z * z
    denominator = 1.0 + z_squared / trials
    center = proportion + z_squared / (2.0 * trials)
    radius = z * math.sqrt(
        proportion * (1.0 - proportion) / trials
        + z_squared / (4.0 * trials * trials)
    )
    return min(1.0, (center + radius) / denominator)


def summarize_equivalence_metrics(
    values: Tensor,
    *,
    threshold: float,
    confidence_level: float = 0.95,
) -> dict[str, Any]:
    if values.ndim != 1 or values.numel() == 0:
        raise ValueError("equivalence summary requires a nonempty vector")
    cpu_values = values.detach().cpu().double()
    finite_mask = torch.isfinite(cpu_values)
    finite = cpu_values[finite_mask]
    if finite.numel() == 0:
        raise ValueError("equivalence summary has no finite values")
    exceedance = (~finite_mask) | (cpu_values > threshold)

    def quantile(probability: float) -> float:
        return float(torch.quantile(finite, probability, interpolation="linear").item())

    exceedance_count = int(exceedance.sum().item())
    sample_count = int(cpu_values.numel())
    return {
        "sample_count": sample_count,
        "finite_count": int(finite_mask.sum().item()),
        "nan_count": int(torch.isnan(cpu_values).sum().item()),
        "inf_count": int(torch.isinf(cpu_values).sum().item()),
        "quantile_interpolation": "linear",
        "median": quantile(0.5),
        "p95": quantile(0.95),
        "p99": quantile(0.99),
        "p99_9": quantile(0.999),
        "maximum": float(finite.max().item()),
        "threshold": float(threshold),
        "exceedance_count": exceedance_count,
        "exceedance_fraction": exceedance_count / sample_count,
        "wilson_exceedance_upper_95": wilson_one_sided_upper(
            exceedance_count,
            sample_count,
            confidence_level=confidence_level,
        ),
    }


def _statistic(values: Tensor, name: str, quantile: float | None) -> float:
    if name == "mean":
        return float(values.mean().item())
    if name == "median":
        return float(torch.quantile(values, 0.5, interpolation="linear").item())
    if name == "quantile":
        if quantile is None or not 0.0 <= quantile <= 1.0:
            raise ValueError("quantile statistic requires a probability")
        return float(torch.quantile(values, quantile, interpolation="linear").item())
    raise ValueError(f"unsupported bootstrap statistic: {name!r}")


def bootstrap_scaffold_statistic_reference(
    values: Tensor,
    scaffold_ids: Sequence[str],
    *,
    statistic: str,
    draws: int,
    seed: int,
    confidence_level: float,
    quantile: float | None = None,
) -> dict[str, Any]:
    """Resample whole scaffold blocks, retaining every molecule in each block."""

    if values.ndim != 1 or values.numel() != len(scaffold_ids):
        raise ValueError("bootstrap values and scaffold ids must align")
    if draws <= 0:
        raise ValueError("bootstrap draws must be positive")
    if not torch.isfinite(values).all():
        raise ValueError("bootstrap input must be finite")
    cpu_values = values.detach().cpu().double()
    ordered_scaffolds = list(dict.fromkeys(str(value) for value in scaffold_ids))
    block_indices = [
        torch.tensor(
            [index for index, scaffold in enumerate(scaffold_ids) if str(scaffold) == key],
            dtype=torch.long,
        )
        for key in ordered_scaffolds
    ]
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    sampled_statistics = torch.empty(draws, dtype=torch.float64)
    block_count = len(block_indices)
    for draw in range(draws):
        sampled_blocks = torch.randint(
            block_count, (block_count,), generator=generator
        ).tolist()
        sampled_indices = torch.cat([block_indices[index] for index in sampled_blocks])
        sampled_statistics[draw] = _statistic(
            cpu_values[sampled_indices], statistic, quantile
        )
    estimate = _statistic(cpu_values, statistic, quantile)
    return {
        "bootstrap_unit": "scaffold",
        "scaffold_count": block_count,
        "draws": draws,
        "seed": seed,
        "confidence_level": confidence_level,
        "statistic": statistic,
        "quantile": quantile,
        "quantile_interpolation": "linear",
        "estimate": estimate,
        "lower_one_sided": float(
            torch.quantile(
                sampled_statistics, 1.0 - confidence_level, interpolation="linear"
            ).item()
        ),
        "upper_one_sided": float(
            torch.quantile(
                sampled_statistics, confidence_level, interpolation="linear"
            ).item()
        ),
    }


def _scaffold_block_index(scaffold_ids: Sequence[str]) -> tuple[Tensor, int]:
    scaffold_to_index: dict[str, int] = {}
    block_index = torch.empty(len(scaffold_ids), dtype=torch.long)
    for molecule_index, scaffold in enumerate(scaffold_ids):
        key = str(scaffold)
        block = scaffold_to_index.get(key)
        if block is None:
            block = len(scaffold_to_index)
            scaffold_to_index[key] = block
        block_index[molecule_index] = block
    return block_index, len(scaffold_to_index)


def _sample_scaffold_count_chunks(
    *,
    block_count: int,
    draws: int,
    seed: int,
    chunk_size: int = 64,
):
    """Yield scaffold multiplicities while preserving reference RNG calls."""

    if block_count <= 0 or draws <= 0 or chunk_size <= 0:
        raise ValueError("bootstrap sampling dimensions must be positive")
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    remaining = draws
    while remaining:
        current_size = min(chunk_size, remaining)
        sampled_blocks = torch.empty(
            (current_size, block_count), dtype=torch.long
        )
        for draw in range(current_size):
            sampled_blocks[draw] = torch.randint(
                block_count,
                (block_count,),
                generator=generator,
            )
        counts = torch.zeros_like(sampled_blocks)
        counts.scatter_add_(
            1,
            sampled_blocks,
            torch.ones_like(sampled_blocks),
        )
        yield counts
        remaining -= current_size


def _weighted_quantile_from_counts(
    sorted_values: Tensor,
    sorted_block_index: Tensor,
    block_counts: Tensor,
    probability: float,
) -> Tensor:
    observation_counts = block_counts[:, sorted_block_index]
    cumulative_counts = observation_counts.cumsum(dim=1)
    sample_sizes = cumulative_counts[:, -1]
    positions = (sample_sizes - 1).to(torch.float64) * probability
    lower_positions = positions.floor().to(torch.long)
    upper_positions = positions.ceil().to(torch.long)
    lower_indices = torch.searchsorted(
        cumulative_counts,
        lower_positions.unsqueeze(1),
        right=True,
    ).squeeze(1)
    upper_indices = torch.searchsorted(
        cumulative_counts,
        upper_positions.unsqueeze(1),
        right=True,
    ).squeeze(1)
    lower_values = sorted_values[lower_indices]
    upper_values = sorted_values[upper_indices]
    interpolation = positions - lower_positions.to(torch.float64)
    return lower_values + (upper_values - lower_values) * interpolation


def bootstrap_scaffold_statistic(
    values: Tensor,
    scaffold_ids: Sequence[str],
    *,
    statistic: str,
    draws: int,
    seed: int,
    confidence_level: float,
    quantile: float | None = None,
) -> dict[str, Any]:
    """Resample scaffold blocks without expanding molecule indices per draw."""

    if values.ndim != 1 or values.numel() != len(scaffold_ids):
        raise ValueError("bootstrap values and scaffold ids must align")
    if values.numel() == 0:
        raise ValueError("bootstrap input must be nonempty")
    if draws <= 0:
        raise ValueError("bootstrap draws must be positive")
    if not torch.isfinite(values).all():
        raise ValueError("bootstrap input must be finite")

    cpu_values = values.detach().cpu().double()
    block_index, block_count = _scaffold_block_index(scaffold_ids)
    block_sizes = torch.bincount(block_index, minlength=block_count)
    sampled_statistics = torch.empty(draws, dtype=torch.float64)
    estimate = _statistic(cpu_values, statistic, quantile)

    block_sums = None
    sorted_values = None
    sorted_block_index = None
    probability = None
    if statistic == "mean":
        block_sums = torch.zeros(block_count, dtype=torch.float64)
        block_sums.scatter_add_(0, block_index, cpu_values)
    elif statistic in {"median", "quantile"}:
        probability = 0.5 if statistic == "median" else quantile
        if probability is None or not 0.0 <= probability <= 1.0:
            raise ValueError("quantile statistic requires a probability")
        sorted_values, order = torch.sort(cpu_values)
        sorted_block_index = block_index[order]

    offset = 0
    for counts in _sample_scaffold_count_chunks(
        block_count=block_count,
        draws=draws,
        seed=seed,
    ):
        chunk_size = counts.shape[0]
        if statistic == "mean":
            weights = counts.to(torch.float64)
            sampled_statistics[offset : offset + chunk_size] = (
                weights @ block_sums
            ) / (weights @ block_sizes.to(torch.float64))
        else:
            sampled_statistics[offset : offset + chunk_size] = (
                _weighted_quantile_from_counts(
                    sorted_values,
                    sorted_block_index,
                    counts,
                    probability,
                )
            )
        offset += chunk_size

    return {
        "bootstrap_unit": "scaffold",
        "scaffold_count": block_count,
        "draws": draws,
        "seed": seed,
        "confidence_level": confidence_level,
        "statistic": statistic,
        "quantile": quantile,
        "quantile_interpolation": "linear",
        "estimate": estimate,
        "lower_one_sided": float(
            torch.quantile(
                sampled_statistics, 1.0 - confidence_level, interpolation="linear"
            ).item()
        ),
        "upper_one_sided": float(
            torch.quantile(
                sampled_statistics, confidence_level, interpolation="linear"
            ).item()
        ),
    }


def calibrate_equivalence_threshold(
    values: Tensor,
    scaffold_ids: Sequence[str],
    *,
    quantile: float,
    safety_factor: float,
    ceiling: float,
    draws: int,
    seed: int,
    confidence_level: float,
) -> dict[str, Any]:
    if safety_factor < 1.0 or ceiling <= 0:
        raise ValueError("invalid equivalence safety factor or ceiling")
    bootstrap = bootstrap_scaffold_statistic(
        values,
        scaffold_ids,
        statistic="quantile",
        quantile=quantile,
        draws=draws,
        seed=seed,
        confidence_level=confidence_level,
    )
    upper = bootstrap["upper_one_sided"]
    return {
        "dataset_role": "development_calibration_only",
        "quantile": quantile,
        "quantile_estimate": bootstrap["estimate"],
        "quantile_upper_one_sided": upper,
        "safety_factor": safety_factor,
        "ceiling": ceiling,
        "threshold": min(ceiling, safety_factor * upper),
        "bootstrap": bootstrap,
    }


def tensor_content_sha256(tensor: Tensor) -> str:
    contiguous = tensor.detach().cpu().contiguous()
    metadata = json.dumps(
        {"dtype": str(contiguous.dtype), "shape": list(contiguous.shape)},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    raw = contiguous.view(torch.uint8).numpy().tobytes()
    digest = hashlib.sha256()
    digest.update(metadata)
    digest.update(b"\0")
    digest.update(raw)
    return digest.hexdigest()


def _canonical_json(payload: dict[str, Any]) -> bytes:
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def write_frozen_gate_artifact(path: str | Path, payload: dict[str, Any]) -> str:
    """Write a content-addressed calibration artifact once; never overwrite it."""

    if payload.get("dataset_role") != "development_calibration_only":
        raise ValueError("gate thresholds must come from development calibration data")
    if payload.get("sealed_data_opened") is not False:
        raise ValueError("sealed data must remain unopened during gate calibration")
    base_payload = dict(payload)
    base_payload.pop("artifact_sha256", None)
    digest = hashlib.sha256(_canonical_json(base_payload)).hexdigest()
    artifact = dict(base_payload)
    artifact["artifact_sha256"] = digest
    destination = Path(path)
    if destination.exists():
        existing = json.loads(destination.read_text(encoding="utf-8"))
        existing_digest = existing.pop("artifact_sha256", None)
        if existing == base_payload and existing_digest == digest:
            return digest
        raise FileExistsError(f"frozen gate artifact already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(
        json.dumps(artifact, sort_keys=True, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, destination)
    return digest


def configure_formal_determinism() -> dict[str, Any]:
    """Lock the full deterministic inference environment before formal gates."""

    required_workspace = ":4096:8"
    current_workspace = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    if torch.cuda.is_initialized() and current_workspace != required_workspace:
        raise RuntimeError(
            "CUBLAS_WORKSPACE_CONFIG must be set before CUDA initialization"
        )
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = required_workspace
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.set_float32_matmul_precision("highest")
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    if hasattr(torch.backends.cuda, "enable_flash_sdp"):
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
        if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
            torch.backends.cuda.enable_cudnn_sdp(False)
    return {
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
        "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "evaluation_precision": "float32",
        "tf32_matmul_allowed": bool(torch.backends.cuda.matmul.allow_tf32),
        "tf32_cudnn_allowed": bool(torch.backends.cudnn.allow_tf32),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "sdpa_backend": "math",
    }


def _motif_size_stratum(size: int) -> str:
    if size <= 2:
        return "size_1_2"
    if size <= 4:
        return "size_3_4"
    if size <= 8:
        return "size_5_8"
    return "size_9_plus"


def summarize_assignment_validity(
    slot_objectness_logits: Tensor,
    assignment: PackedSlotAssignment,
    *,
    motif_source_mask: Tensor,
    motif_sizes: Tensor,
    objectness_threshold: float,
    margin_threshold: float,
    minimum_coverage: float,
    minimum_stratum_coverage: float,
    minimum_stratum_samples: int,
) -> dict[str, Any]:
    """Validate correct-graph assignment before any deletion output is examined."""

    batch_size, slot_count = slot_objectness_logits.shape
    if assignment.target_ptr.shape[0] != batch_size + 1:
        raise ValueError("assignment batch does not match objectness predictions")
    if motif_source_mask.shape != motif_sizes.shape:
        raise ValueError("motif source and size diagnostics must align")
    molecule_index = torch.repeat_interleave(
        torch.arange(batch_size, device=assignment.target_ptr.device),
        assignment.target_ptr[1:] - assignment.target_ptr[:-1],
    )
    if torch.any(assignment.target_to_slot >= slot_count):
        raise ValueError("assignment references unavailable slots")
    assigned_probability = torch.sigmoid(
        slot_objectness_logits[
            molecule_index.to(slot_objectness_logits.device),
            assignment.target_to_slot.to(slot_objectness_logits.device),
        ]
    ).detach().cpu()
    margin_valid = assignment.normalized_margin.detach().cpu() >= margin_threshold
    object_valid = assigned_probability >= objectness_threshold
    molecule_valid = margin_valid.clone()
    target_ptr = assignment.target_ptr.detach().cpu().tolist()
    for index in range(batch_size):
        start, stop = target_ptr[index : index + 2]
        molecule_valid[index] &= bool(object_valid[start:stop].all())
    coverage = float(molecule_valid.float().mean().item())

    target_indices = assignment.target_motif_index.detach().cpu()
    sources = motif_source_mask.detach().cpu()[target_indices]
    sizes = motif_sizes.detach().cpu()[target_indices]
    target_molecules = molecule_index.detach().cpu()
    stratum_members: dict[str, set[int]] = {}
    for target_position in range(int(target_indices.shape[0])):
        molecule = int(target_molecules[target_position].item())
        source_value = int(sources[target_position].item())
        for source_bit in (1, 2, 4):
            if source_value & source_bit:
                stratum_members.setdefault(f"source_{source_bit}", set()).add(molecule)
        size_name = _motif_size_stratum(int(sizes[target_position].item()))
        stratum_members.setdefault(size_name, set()).add(molecule)
    strata = {}
    gated_strata_pass = True
    for name in sorted(stratum_members):
        members = sorted(stratum_members[name])
        valid_count = int(molecule_valid[members].sum().item())
        stratum_coverage = valid_count / len(members)
        gated = len(members) >= minimum_stratum_samples
        passed = stratum_coverage >= minimum_stratum_coverage if gated else None
        if gated and not passed:
            gated_strata_pass = False
        strata[name] = {
            "molecule_count": len(members),
            "valid_molecules": valid_count,
            "coverage": stratum_coverage,
            "gated": gated,
            "status": "pass" if passed else "fail" if passed is False else "reported_only",
        }
    passed = coverage >= minimum_coverage and gated_strata_pass
    return {
        "status": "pass" if passed else "fail",
        "total_molecules": batch_size,
        "valid_molecules": int(molecule_valid.sum().item()),
        "coverage": coverage,
        "minimum_coverage": minimum_coverage,
        "objectness_threshold": objectness_threshold,
        "margin_threshold": margin_threshold,
        "assigned_objectness_median": float(assigned_probability.median().item()),
        "normalized_margin_median": float(
            assignment.normalized_margin.detach().cpu().median().item()
        ),
        "strata": strata,
        "rule_source_used_for_matching": False,
    }


def calibrate_slot_deletion_threshold(
    effects: AssignedSlotEffects,
    scaffold_ids: Sequence[str],
    *,
    control_effect_fraction: float,
    draws: int,
    seed: int,
    confidence_level: float,
) -> dict[str, Any]:
    if not 0.0 < control_effect_fraction < 1.0:
        raise ValueError("control effect fraction must lie between zero and one")
    positive = bootstrap_scaffold_statistic(
        effects.paired_positive_locality,
        scaffold_ids,
        statistic="median",
        draws=draws,
        seed=seed,
        confidence_level=confidence_level,
    )
    positive_lower = positive["lower_one_sided"]
    if positive_lower <= 0:
        raise ValueError("positive control is not separated from paired sham")
    return {
        "dataset_role": "development_calibration_only",
        "threshold_source": "paired_positive_control_lcb",
        "control_effect_fraction": control_effect_fraction,
        "positive_control_lower_one_sided": positive_lower,
        "threshold": control_effect_fraction * positive_lower,
        "legacy_v1_threshold_reused": False,
        "positive_control_bootstrap": positive,
    }


def evaluate_slot_deletion_gate(
    effects: AssignedSlotEffects,
    scaffold_ids: Sequence[str],
    *,
    threshold: float,
    draws: int,
    seed: int,
    confidence_level: float,
) -> dict[str, Any]:
    real = bootstrap_scaffold_statistic(
        effects.paired_real_locality,
        scaffold_ids,
        statistic="median",
        draws=draws,
        seed=seed,
        confidence_level=confidence_level,
    )
    lower = real["lower_one_sided"]
    return {
        "status": "pass" if lower > threshold else "fail",
        "threshold": threshold,
        "paired_real_locality_estimate": real["estimate"],
        "paired_real_locality_lower_one_sided": lower,
        "real_target_distance_median": float(
            effects.real_target_distance.detach().cpu().median().item()
        ),
        "real_non_target_distance_median": float(
            effects.real_non_target_median.detach().cpu().median().item()
        ),
        "bootstrap": real,
        "assignment_reused_without_rematching": True,
    }


def all_registered_seeds_pass(seed_status: Mapping[int, str]) -> bool:
    registered = {17, 23, 42}
    if set(seed_status) != registered:
        raise ValueError("seed gate status must contain exactly seeds 17, 23, and 42")
    return all(seed_status[seed] == "pass" for seed in sorted(registered))
