from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import torch
from torch import Tensor

from .stage1b_v2_counterfactuals import AssignedSlotEffects
from .stage1b_v2_gates import (
    all_registered_seeds_pass,
    calibrate_equivalence_threshold,
    calibrate_slot_deletion_threshold,
    evaluate_slot_deletion_gate,
    summarize_equivalence_metrics,
    write_frozen_gate_artifact,
)


REGISTERED_SEEDS = (17, 23, 42)


@dataclass
class SeedGateEvidence:
    """In-memory evidence for one seed and exactly one dataset role.

    The two scaffold vectors deliberately have different units.  Equivalence
    has one value per molecule.  Motif deletion may have several values per
    molecule, but every value retains its molecule's scaffold so bootstrap
    draws keep all observations from a scaffold together.
    """

    seed: int
    dataset_role: str
    molecule_scaffold_ids: tuple[str, ...]
    equivalence_relative_frobenius: Tensor | Mapping[str, Tensor]
    deletion_effects: AssignedSlotEffects
    deletion_scaffold_ids: tuple[str, ...]
    assignment_summary: dict[str, Any]
    structural_metrics: dict[str, Any]
    same_process_bitwise_equal: bool
    cold_start_hashes: tuple[str, str]
    molecule_diagnostics: tuple[Mapping[str, Any], ...] = ()


def _canonical_json(payload: Mapping[str, Any]) -> bytes:
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _equivalence_comparisons(evidence: SeedGateEvidence) -> dict[str, Tensor]:
    values = evidence.equivalence_relative_frobenius
    if isinstance(values, Tensor):
        return {"primary": values}
    comparisons = {str(name): tensor for name, tensor in values.items()}
    if not comparisons or any(not name for name in comparisons):
        raise ValueError("equivalence evidence requires named comparisons")
    if any(not isinstance(tensor, Tensor) for tensor in comparisons.values()):
        raise TypeError("equivalence comparison values must be tensors")
    return comparisons


def _validate_registered_evidence(
    evidence_by_seed: Mapping[int, SeedGateEvidence],
    *,
    expected_role: str,
) -> None:
    if set(evidence_by_seed) != set(REGISTERED_SEEDS):
        raise ValueError("gate evidence must contain exactly seeds 17, 23, and 42")
    for seed in REGISTERED_SEEDS:
        evidence = evidence_by_seed[seed]
        if evidence.seed != seed:
            raise ValueError("seed evidence key and payload disagree")
        if evidence.dataset_role != expected_role:
            role_name = expected_role.replace("_", " ")
            raise ValueError(f"gate evidence must use {role_name} data")
        for comparison, values in _equivalence_comparisons(evidence).items():
            if values.ndim != 1 or values.numel() != len(
                evidence.molecule_scaffold_ids
            ):
                raise ValueError(
                    f"equivalence comparison {comparison!r} must contain one value "
                    "per molecule"
                )
        if evidence.molecule_diagnostics and len(evidence.molecule_diagnostics) != len(
            evidence.molecule_scaffold_ids
        ):
            raise ValueError("molecule diagnostics do not align with equivalence evidence")
        deletion_count = int(evidence.deletion_effects.paired_real_locality.numel())
        if deletion_count != len(evidence.deletion_scaffold_ids):
            raise ValueError("deletion effects and scaffold blocks do not align")


def _bitwise_gates(evidence: SeedGateEvidence) -> dict[str, dict[str, Any]]:
    hashes = evidence.cold_start_hashes
    hashes_valid = (
        len(hashes) == 2
        and all(
            len(value) == 64
            and all(character in "0123456789abcdef" for character in value)
            for value in hashes
        )
    )
    cold_equal = hashes_valid and hashes[0] == hashes[1]
    return {
        "same_process_bitwise": {
            "pass": bool(evidence.same_process_bitwise_equal),
            "required": True,
        },
        "cold_start_bitwise": {
            "pass": cold_equal,
            "required": True,
            "hashes": list(hashes),
        },
    }


def _exceedance_diagnostics(
    values: Tensor,
    *,
    threshold: float,
    diagnostics: tuple[Mapping[str, Any], ...],
) -> dict[str, Any]:
    if not diagnostics:
        return {"available": False}
    cpu = values.detach().cpu().double()
    exceed = (~cpu.isfinite()) | (cpu > threshold)
    indices = torch.where(exceed)[0].tolist()
    selected = [diagnostics[index] for index in indices]
    category_counts: dict[str, int] = {}
    for item in selected:
        for category in item.get("structure_categories", []):
            category_counts[str(category)] = category_counts.get(str(category), 0) + 1
    atom_counts = [int(item["atom_count"]) for item in selected]
    motif_counts = [int(item["motif_count"]) for item in selected]
    worst = sorted(indices, key=lambda index: (-float(cpu[index].item()), index))[:25]
    return {
        "available": True,
        "exceedance_count": len(indices),
        "atom_count_min": min(atom_counts) if atom_counts else None,
        "atom_count_median": (
            float(torch.tensor(atom_counts).float().median().item())
            if atom_counts
            else None
        ),
        "atom_count_max": max(atom_counts) if atom_counts else None,
        "motif_count_min": min(motif_counts) if motif_counts else None,
        "motif_count_median": (
            float(torch.tensor(motif_counts).float().median().item())
            if motif_counts
            else None
        ),
        "motif_count_max": max(motif_counts) if motif_counts else None,
        "structure_category_counts": dict(sorted(category_counts.items())),
        "worst_25": [
            {
                "molecule_id": diagnostics[index].get("molecule_id"),
                "relative_frobenius": float(cpu[index].item()),
                "atom_count": int(diagnostics[index]["atom_count"]),
                "motif_count": int(diagnostics[index]["motif_count"]),
                "structure_categories": list(
                    diagnostics[index].get("structure_categories", [])
                ),
            }
            for index in worst
        ],
    }


def _comparison_gate(
    value: float | bool,
    threshold: float | bool,
    *,
    comparison: str,
) -> dict[str, Any]:
    if comparison == ">=":
        passed = float(value) >= float(threshold)
    elif comparison == ">":
        passed = float(value) > float(threshold)
    elif comparison == "<=":
        passed = float(value) <= float(threshold)
    elif comparison == "is":
        passed = bool(value) is bool(threshold)
    else:  # pragma: no cover - internal programming guard
        raise ValueError(f"unsupported gate comparison: {comparison}")
    return {
        "pass": passed,
        "value": value,
        "threshold": threshold,
        "comparison": comparison,
    }


def _structural_gates(
    metrics: Mapping[str, Any],
    counterfactual_config: Mapping[str, Any],
) -> dict[str, dict[str, Any]]:
    required = {
        "shuffle_atom_loss_ratio",
        "shuffle_motif_loss_ratio",
        "shuffle_global_loss_ratio",
        "shuffle_all_auxiliary_loss_ratio",
        "preference_accuracy",
        "preference_auroc",
        "atom_cross_molecule_std",
        "motif_cross_molecule_std",
        "global_cross_molecule_std",
        "normalized_composite_gain",
        "all_tasks_beat_baseline",
    }
    missing = required - set(metrics)
    if missing:
        raise ValueError(f"structural gate evidence is missing: {sorted(missing)}")
    level_ratio = float(counterfactual_config["shuffle_level_loss_ratio"])
    cross_std = float(counterfactual_config["cross_molecule_std"])
    gates = {
        "shuffle_atom": _comparison_gate(
            float(metrics["shuffle_atom_loss_ratio"]), level_ratio, comparison=">="
        ),
        "shuffle_motif": _comparison_gate(
            float(metrics["shuffle_motif_loss_ratio"]), level_ratio, comparison=">="
        ),
        "shuffle_global": _comparison_gate(
            float(metrics["shuffle_global_loss_ratio"]), level_ratio, comparison=">="
        ),
        "shuffle_all": _comparison_gate(
            float(metrics["shuffle_all_auxiliary_loss_ratio"]),
            float(counterfactual_config["shuffle_all_loss_ratio"]),
            comparison=">=",
        ),
        "preference_accuracy": _comparison_gate(
            float(metrics["preference_accuracy"]),
            float(counterfactual_config["preference_accuracy"]),
            comparison=">=",
        ),
        "preference_auroc": _comparison_gate(
            float(metrics["preference_auroc"]),
            float(counterfactual_config["preference_auroc"]),
            comparison=">=",
        ),
        "atom_no_collapse": _comparison_gate(
            float(metrics["atom_cross_molecule_std"]), cross_std, comparison=">"
        ),
        "motif_no_collapse": _comparison_gate(
            float(metrics["motif_cross_molecule_std"]), cross_std, comparison=">"
        ),
        "global_no_collapse": _comparison_gate(
            float(metrics["global_cross_molecule_std"]), cross_std, comparison=">"
        ),
        "all_tasks_beat_baseline": _comparison_gate(
            bool(metrics["all_tasks_beat_baseline"]), True, comparison="is"
        ),
        "normalized_composite_gain": _comparison_gate(
            float(metrics["normalized_composite_gain"]),
            float(counterfactual_config["normalized_composite_gain"]),
            comparison=">=",
        ),
    }
    for name, gate in gates.items():
        value = gate["value"]
        if isinstance(value, float) and not math.isfinite(value):
            gates[name]["pass"] = False
    return gates


def _read_frozen_artifact(
    path: str | Path,
    *,
    expected_sha256: str,
) -> dict[str, Any]:
    artifact = json.loads(Path(path).expanduser().resolve().read_text(encoding="utf-8"))
    recorded = artifact.pop("artifact_sha256", None)
    actual = hashlib.sha256(_canonical_json(artifact)).hexdigest()
    if recorded != actual or actual != expected_sha256:
        raise ValueError("frozen gate artifact hash mismatch")
    artifact["artifact_sha256"] = actual
    if artifact.get("status") != "pass":
        raise ValueError("frozen gate calibration did not pass")
    return artifact


def calibrate_and_freeze_stage1b_v2_gates(
    evidence_by_seed: Mapping[int, SeedGateEvidence],
    *,
    gate_config: Mapping[str, Any],
    output_path: str | Path,
    provenance: Mapping[str, Any],
) -> dict[str, Any]:
    """Calibrate thresholds on development data and immutably freeze them."""

    _validate_registered_evidence(
        evidence_by_seed, expected_role="development_calibration_only"
    )
    statistics = gate_config["statistics"]
    equivalence_config = gate_config["equivalence"]
    counterfactual_config = gate_config["counterfactuals"]
    required_comparisons = set(equivalence_config["required_comparisons"])
    seed_thresholds: dict[str, Any] = {}
    calibration_assessment: dict[str, Any] = {}
    for seed in REGISTERED_SEEDS:
        evidence = evidence_by_seed[seed]
        if set(_equivalence_comparisons(evidence)) != required_comparisons:
            raise ValueError(
                f"seed {seed} equivalence comparisons do not match preregistration"
            )
        if evidence.assignment_summary.get("status") != "pass":
            raise RuntimeError(f"seed {seed} assignment validity did not pass")
        deterministic = _bitwise_gates(evidence)
        if not all(gate["pass"] for gate in deterministic.values()):
            raise RuntimeError(f"seed {seed} deterministic inference did not pass")
        structural = _structural_gates(evidence.structural_metrics, counterfactual_config)
        if not all(gate["pass"] for gate in structural.values()):
            raise RuntimeError(f"seed {seed} structural development gates did not pass")
        equivalence = {
            comparison: calibrate_equivalence_threshold(
                values,
                evidence.molecule_scaffold_ids,
                quantile=float(equivalence_config["calibration_quantile"]),
                safety_factor=float(equivalence_config["calibration_safety_factor"]),
                ceiling=float(equivalence_config["max_relative_frobenius_ceiling"]),
                draws=int(statistics["bootstrap_draws"]),
                seed=int(statistics["bootstrap_seed"]),
                confidence_level=float(statistics["confidence_level"]),
            )
            for comparison, values in _equivalence_comparisons(evidence).items()
        }
        deletion = calibrate_slot_deletion_threshold(
            evidence.deletion_effects,
            evidence.deletion_scaffold_ids,
            control_effect_fraction=float(
                counterfactual_config["control_effect_fraction"]
            ),
            draws=int(statistics["bootstrap_draws"]),
            seed=int(statistics["bootstrap_seed"]),
            confidence_level=float(statistics["confidence_level"]),
        )
        calibration_equivalence = {
            comparison: summarize_equivalence_metrics(
                values,
                threshold=float(equivalence[comparison]["threshold"]),
                confidence_level=float(statistics["confidence_level"]),
            )
            for comparison, values in _equivalence_comparisons(evidence).items()
        }
        for comparison, summary in calibration_equivalence.items():
            summary["exceedance_diagnostics"] = _exceedance_diagnostics(
                _equivalence_comparisons(evidence)[comparison],
                threshold=float(equivalence[comparison]["threshold"]),
                diagnostics=evidence.molecule_diagnostics,
            )
            summary["absolute_diagnostics"] = evidence.structural_metrics.get(
                "equivalence_diagnostics", {}
            ).get(comparison, {"available": False})
        deletion_gate = evaluate_slot_deletion_gate(
            evidence.deletion_effects,
            evidence.deletion_scaffold_ids,
            threshold=float(deletion["threshold"]),
            draws=int(statistics["bootstrap_draws"]),
            seed=int(statistics["bootstrap_seed"]),
            confidence_level=float(statistics["confidence_level"]),
        )
        equivalence_pass = all(
            summary["nan_count"] == 0
            and summary["inf_count"] == 0
            and summary["wilson_exceedance_upper_95"]
            <= float(equivalence_config["exceedance_upper_bound"])
            for summary in calibration_equivalence.values()
        )
        if not equivalence_pass or deletion_gate["status"] != "pass":
            raise RuntimeError(f"seed {seed} calibrated development gates did not pass")
        seed_thresholds[str(seed)] = {
            "equivalence_relative_frobenius": equivalence,
            "slot_deletion_locality": deletion,
        }
        calibration_assessment[str(seed)] = {
            "assignment": evidence.assignment_summary,
            "determinism": deterministic,
            "structural": structural,
            "equivalence": calibration_equivalence,
            "slot_deletion": deletion_gate,
        }
    payload = {
        "schema_version": 2,
        "stage": "route_b_stage1b_v2_gate_calibration",
        "status": "pass",
        "dataset_role": "development_calibration_only",
        "sealed_data_opened": False,
        "registered_seeds": list(REGISTERED_SEEDS),
        "gate_config": dict(gate_config),
        "seed_thresholds": seed_thresholds,
        "calibration_assessment": calibration_assessment,
        "provenance": dict(provenance),
    }
    digest = write_frozen_gate_artifact(output_path, payload)
    artifact = dict(payload)
    artifact["artifact_sha256"] = digest
    return artifact


def evaluate_stage1b_v2_confirmatory_gates(
    evidence_by_seed: Mapping[int, SeedGateEvidence],
    *,
    frozen_gate_artifact: str | Path,
    expected_artifact_sha256: str,
    gate_config: Mapping[str, Any],
) -> dict[str, Any]:
    """Apply frozen thresholds once; no statistic in this function is fitted."""

    _validate_registered_evidence(
        evidence_by_seed, expected_role="sealed_confirmatory_only"
    )
    artifact = _read_frozen_artifact(
        frozen_gate_artifact, expected_sha256=expected_artifact_sha256
    )
    if artifact.get("gate_config") != dict(gate_config):
        raise ValueError("confirmatory gate configuration differs from frozen artifact")
    statistics = artifact["gate_config"]["statistics"]
    equivalence_config = artifact["gate_config"]["equivalence"]
    counterfactual_config = artifact["gate_config"]["counterfactuals"]
    required_comparisons = set(equivalence_config["required_comparisons"])
    runs: dict[str, Any] = {}
    seed_status: dict[int, str] = {}
    for seed in REGISTERED_SEEDS:
        evidence = evidence_by_seed[seed]
        if set(_equivalence_comparisons(evidence)) != required_comparisons:
            raise ValueError(
                f"seed {seed} confirmatory equivalence comparisons differ from "
                "preregistration"
            )
        thresholds = artifact["seed_thresholds"][str(seed)]
        frozen_equivalence = thresholds["equivalence_relative_frobenius"]
        comparisons = _equivalence_comparisons(evidence)
        if set(comparisons) != set(frozen_equivalence):
            raise ValueError("confirmatory equivalence comparisons differ from calibration")
        equivalence = {
            comparison: summarize_equivalence_metrics(
                values,
                threshold=float(frozen_equivalence[comparison]["threshold"]),
                confidence_level=float(statistics["confidence_level"]),
            )
            for comparison, values in comparisons.items()
        }
        for comparison, summary in equivalence.items():
            summary["exceedance_diagnostics"] = _exceedance_diagnostics(
                comparisons[comparison],
                threshold=float(frozen_equivalence[comparison]["threshold"]),
                diagnostics=evidence.molecule_diagnostics,
            )
            summary["absolute_diagnostics"] = evidence.structural_metrics.get(
                "equivalence_diagnostics", {}
            ).get(comparison, {"available": False})
        equivalence_pass = all(
            summary["nan_count"] == 0
            and summary["inf_count"] == 0
            and summary["wilson_exceedance_upper_95"]
            <= float(equivalence_config["exceedance_upper_bound"])
            for summary in equivalence.values()
        )
        deletion = evaluate_slot_deletion_gate(
            evidence.deletion_effects,
            evidence.deletion_scaffold_ids,
            threshold=float(thresholds["slot_deletion_locality"]["threshold"]),
            draws=int(statistics["bootstrap_draws"]),
            seed=int(statistics["bootstrap_seed"]),
            confidence_level=float(statistics["confidence_level"]),
        )
        gates = {
            **_bitwise_gates(evidence),
            **_structural_gates(evidence.structural_metrics, counterfactual_config),
            "assignment_validity": {
                "pass": evidence.assignment_summary.get("status") == "pass",
                "summary": evidence.assignment_summary,
            },
            "equivalence_exceedance": {
                "pass": equivalence_pass,
                "maximum_allowed_fraction_upper_bound": float(
                    equivalence_config["exceedance_upper_bound"]
                ),
                "comparisons": equivalence,
            },
            "slot_deletion": {
                "pass": deletion["status"] == "pass",
                "summary": deletion,
            },
        }
        passed = all(gate["pass"] for gate in gates.values())
        status = "pass" if passed else "fail"
        seed_status[seed] = status
        runs[str(seed)] = {
            "status": status,
            "gates": gates,
            "frozen_thresholds": thresholds,
        }
    all_pass = all_registered_seeds_pass(seed_status)
    return {
        "schema_version": 2,
        "stage": "route_b_stage1b_v2_sealed_confirmatory",
        "status": "pass" if all_pass else "fail",
        "dataset_role": "sealed_confirmatory_only",
        "gate_artifact_sha256": artifact["artifact_sha256"],
        "thresholds_fitted_on_sealed_data": False,
        "all_registered_seeds_pass": all_pass,
        "seeds": runs,
    }
