"""Mechanical proxy selection and immutable experiment charter for Stage 2 v7."""

from __future__ import annotations

import json
import math
import os
import tempfile
from pathlib import Path
from typing import Mapping, Sequence

from .hashing import canonical_json_sha256, is_sha256, sha256_file
from .inputs import STRUCTURED_FACTS_SYSTEM_TEXT
from .provenance import CANDIDATE_ISOLATION_FIELDS
from .schemas import (
    STRUCTURED_FACTS_EXECUTION_VERSION,
    STRUCTURED_FACTS_SCHEMA_VERSION,
)
from .structured_facts import (
    CONTRACT_CANDIDATES,
    structured_contract_candidate,
    validate_structured_facts_config,
)
from .templates import (
    load_structured_facts_evaluation_templates,
    load_structured_facts_train_templates,
)


BASELINE_CANDIDATE = "compact_lambda1_legacy"
LAMBDA_CANDIDATE = "compact_lambda05_legacy"
BALANCED_CANDIDATE = "compact_lambda05_balanced"
CONTRACT_CANDIDATE_ORDER = (
    BASELINE_CANDIDATE,
    LAMBDA_CANDIDATE,
    BALANCED_CANDIDATE,
)
COMPARISON_METRICS = (
    "numeric_score",
    "count_exact_accuracy",
    "descriptor_macro_nmae",
    "binary_balanced_accuracy",
    "local_macro_f1",
    "caption_fact_precision",
    "caption_fact_recall",
    "caption_false_fact_rate",
    "preference_accuracy",
    "preference_auroc",
)
LOWER_NON_DEGRADATION = {
    "count_exact_accuracy": -0.01,
    "binary_balanced_accuracy": -0.01,
    "local_macro_f1": -0.01,
    "caption_fact_precision": -0.01,
    "caption_fact_recall": -0.01,
    "preference_accuracy": -0.02,
    "preference_auroc": -0.01,
}
UPPER_NON_DEGRADATION = {
    "descriptor_macro_nmae": 0.02,
    "caption_false_fact_rate": 0.01,
}
ZERO_INTEGRITY_FIELDS = (
    "benchmark_overlap_count",
    "prompt_identifier_count",
    "forbidden_metadata_count",
    "battery_claim_count",
    "nonfinite_output_count",
    "empty_output_count",
    "caption_nonbinary_fact_count",
    "caption_polarity_pattern_violation_count",
    "preference_answer_type_parser_mismatch_count",
)


def _interval_valid(interval: Mapping) -> bool:
    return bool(
        isinstance(interval, Mapping)
        and interval.get("draws") == 2_000
        and interval.get("seed") == 20_260_716
        and isinstance(interval.get("unit_count"), int)
        and interval["unit_count"] > 0
        and interval.get("quantile_interpolation") == "linear"
        and all(
            isinstance(interval.get(field), (int, float))
            and math.isfinite(float(interval[field]))
            for field in ("point", "lower_95", "upper_95")
        )
    )


def _hard_eligible(candidate: Mapping) -> bool:
    integrity = candidate.get("integrity")
    metrics = candidate.get("metrics")
    template_rates = (
        integrity.get("caption_template_parse_failure_rates")
        if isinstance(integrity, Mapping)
        else None
    )
    return bool(
        candidate.get("status") == "pass"
        and isinstance(integrity, Mapping)
        and isinstance(metrics, Mapping)
        and integrity.get("sample_coverage") == 1.0
        and integrity.get("deterministic_generation") is True
        and integrity.get("deterministic_parser") is True
        and integrity.get("candidate_library_accessed") is False
        and integrity.get("sealed_data_accessed") is False
        and all(integrity.get(field) == 0 for field in ZERO_INTEGRITY_FIELDS)
        and isinstance(metrics.get("unparseable_upper_95"), (int, float))
        and float(metrics["unparseable_upper_95"]) <= 0.01
        and isinstance(template_rates, Mapping)
        and len(template_rates) == 4
        and all(
            isinstance(rate, (int, float))
            and math.isfinite(float(rate))
            and float(rate) <= 0.01
            for rate in template_rates.values()
        )
    )


def _validate_candidate(candidate: Mapping, candidate_id: str) -> dict:
    normalized = dict(candidate)
    expected = structured_contract_candidate(candidate_id)
    metrics = normalized.get("metrics")
    if (
        normalized.get("schema_version") != STRUCTURED_FACTS_SCHEMA_VERSION
        or normalized.get("execution_version") != STRUCTURED_FACTS_EXECUTION_VERSION
        or normalized.get("artifact_type")
        != "stage2_structured_contract_proxy_result"
        or normalized.get("contract_candidate_id") != candidate_id
        or any(normalized.get(field) != value for field, value in expected.items())
        or not is_sha256(normalized.get("checkpoint_manifest_sha256"))
        or any(
            not is_sha256(normalized.get(field))
            for field in (
                "internal_split_manifest_sha256",
                "task_multiset_sha256",
                "evaluation_task_plan_sha256",
                "cache_manifest_sha256",
            )
        )
        or not isinstance(normalized.get("validation_language_loss"), (int, float))
        or not math.isfinite(float(normalized["validation_language_loss"]))
        or not isinstance(metrics, Mapping)
        or not isinstance(normalized.get("numeric_score"), (int, float))
        or not math.isfinite(float(normalized["numeric_score"]))
    ):
        raise ValueError("v7 contract proxy candidate identity is invalid")
    comparison = normalized.get("comparison_to_baseline")
    if candidate_id == BASELINE_CANDIDATE:
        if comparison is not None:
            raise ValueError("v7 baseline candidate cannot compare against itself")
    elif (
        not isinstance(comparison, Mapping)
        or set(comparison) != set(COMPARISON_METRICS)
        or any(not _interval_valid(comparison[name]) for name in COMPARISON_METRICS)
    ):
        raise ValueError("v7 contract proxy comparison is incomplete")
    return normalized


def _qualified(candidate: Mapping, baseline_numeric: float) -> bool:
    if not _hard_eligible(candidate):
        return False
    comparison = candidate.get("comparison_to_baseline")
    if not isinstance(comparison, Mapping):
        return False
    if (
        float(candidate["numeric_score"]) - baseline_numeric < 0.01 - 1e-12
        or float(comparison["numeric_score"]["lower_95"]) <= 0.0
    ):
        return False
    if any(
        float(comparison[name]["lower_95"]) < threshold
        for name, threshold in LOWER_NON_DEGRADATION.items()
    ):
        return False
    return not any(
        float(comparison[name]["upper_95"]) > threshold
        for name, threshold in UPPER_NON_DEGRADATION.items()
    )


def build_contract_candidate_selection(candidates: Sequence[Mapping]) -> dict:
    """Select one of the three pre-registered v7 candidates without override."""

    if len(candidates) != 3:
        raise ValueError("v7 contract selection requires exactly three candidates")
    by_id = {candidate.get("contract_candidate_id"): candidate for candidate in candidates}
    if set(by_id) != set(CONTRACT_CANDIDATE_ORDER):
        raise ValueError("v7 contract selection candidate set is incomplete")
    normalized = {
        candidate_id: _validate_candidate(by_id[candidate_id], candidate_id)
        for candidate_id in CONTRACT_CANDIDATE_ORDER
    }
    common_fields = (
        "internal_split_manifest_sha256",
        "task_multiset_sha256",
        "evaluation_task_plan_sha256",
        "cache_manifest_sha256",
    )
    if any(
        normalized[candidate_id][field] != normalized[BASELINE_CANDIDATE][field]
        for candidate_id in CONTRACT_CANDIDATE_ORDER[1:]
        for field in common_fields
    ):
        raise ValueError("v7 contract candidates do not share common proxy inputs")
    baseline = normalized[BASELINE_CANDIDATE]
    baseline_numeric = float(baseline["numeric_score"])
    qualified = [
        candidate_id
        for candidate_id in CONTRACT_CANDIDATE_ORDER[1:]
        if _qualified(normalized[candidate_id], baseline_numeric)
    ]
    if qualified:
        qualified.sort(
            key=lambda candidate_id: float(normalized[candidate_id]["numeric_score"]),
            reverse=True,
        )
        selected_id = qualified[0]
        if (
            len(qualified) == 2
            and abs(
                float(normalized[qualified[0]]["numeric_score"])
                - float(normalized[qualified[1]]["numeric_score"])
            )
            < 0.005
        ):
            selected_id = LAMBDA_CANDIDATE
            reason = "qualified_numeric_tie_prefers_simpler_lambda_candidate"
        else:
            reason = "highest_qualified_numeric_score"
    elif _hard_eligible(baseline):
        selected_id = BASELINE_CANDIDATE
        reason = "no_alternative_qualified"
    else:
        raise ValueError("v7 baseline is ineligible and no alternative qualified")
    selected = normalized[selected_id]
    return {
        "schema_version": STRUCTURED_FACTS_SCHEMA_VERSION,
        "execution_version": STRUCTURED_FACTS_EXECUTION_VERSION,
        "artifact_type": "stage2_structured_contract_candidate_selection",
        "status": "selected",
        "selected_contract_candidate_id": selected_id,
        "selected_checkpoint_manifest_sha256": selected[
            "checkpoint_manifest_sha256"
        ],
        "selected_preference_loss_coefficient": selected[
            "preference_loss_coefficient"
        ],
        "selected_batch_order_strategy": selected["batch_order_strategy"],
        "selection_reason": reason,
        "manual_override_allowed": False,
        "formal_training_authorized": False,
        "common_proxy_inputs": {
            field: baseline[field] for field in common_fields
        },
        "candidates": [
            normalized[candidate_id] for candidate_id in CONTRACT_CANDIDATE_ORDER
        ],
        **CANDIDATE_ISOLATION_FIELDS,
        "sealed_data_accessed": False,
    }


def _publish_json(path: Path, payload: Mapping) -> dict:
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", dir=path.parent
    )
    temporary_path = Path(temporary)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(dict(payload), handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        temporary_path.replace(path)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise
    return dict(payload)


def publish_contract_candidate_selection(
    output_path: str | os.PathLike[str], candidates: Sequence[Mapping]
) -> dict:
    return _publish_json(
        Path(output_path).expanduser().resolve(),
        build_contract_candidate_selection(candidates),
    )


def build_v7_experiment_charter(
    *,
    config_path: str | os.PathLike[str],
    task_multiset_sha256: str,
    internal_split_manifest_sha256: str,
    cache_manifest_sha256: str,
    batch_order_algorithm_sha256: str,
) -> dict:
    config = validate_structured_facts_config(config_path)
    hashes = (
        task_multiset_sha256,
        internal_split_manifest_sha256,
        cache_manifest_sha256,
        batch_order_algorithm_sha256,
    )
    if any(not is_sha256(value) for value in hashes):
        raise ValueError("v7 experiment charter input hash is invalid")
    train = load_structured_facts_train_templates()
    evaluation = load_structured_facts_evaluation_templates()
    return {
        "schema_version": STRUCTURED_FACTS_SCHEMA_VERSION,
        "execution_version": STRUCTURED_FACTS_EXECUTION_VERSION,
        "artifact_type": "stage2_structured_v7_experiment_charter",
        "status": "frozen_before_gpu",
        "config_sha256": sha256_file(config_path),
        "system_prompt_sha256": canonical_json_sha256(
            STRUCTURED_FACTS_SYSTEM_TEXT
        ),
        "train_template_registry_sha256": train.registry_sha256,
        "evaluation_template_registry_sha256": evaluation.registry_sha256,
        "task_multiset_sha256": task_multiset_sha256,
        "internal_split_manifest_sha256": internal_split_manifest_sha256,
        "cache_manifest_sha256": cache_manifest_sha256,
        "batch_order_algorithm_sha256": batch_order_algorithm_sha256,
        "contract_candidates": CONTRACT_CANDIDATES,
        "selection_policy": config["model_selection"],
        "mixer_depth": 0,
        "adapter_parameter_count": 12_079_872,
        "development_access_authorized": False,
        "formal_training_authorized": False,
        "graph_use_authorized": False,
        **CANDIDATE_ISOLATION_FIELDS,
        "sealed_data_accessed": False,
    }


def publish_v7_experiment_charter(
    output_path: str | os.PathLike[str], **kwargs
) -> dict:
    return _publish_json(
        Path(output_path).expanduser().resolve(),
        build_v7_experiment_charter(**kwargs),
    )


def build_v7_winner_trend_assessment(
    *,
    selection_manifest_path: str | os.PathLike[str],
    epoch1_diagnostic_path: str | os.PathLike[str],
    epoch2_diagnostic_path: str | os.PathLike[str],
) -> dict:
    """Check winner training trend without changing the selected candidate."""

    paths = {
        "selection": Path(selection_manifest_path).expanduser().resolve(),
        "epoch1": Path(epoch1_diagnostic_path).expanduser().resolve(),
        "epoch2": Path(epoch2_diagnostic_path).expanduser().resolve(),
    }
    try:
        payloads = {
            name: json.loads(path.read_text(encoding="utf-8"))
            for name, path in paths.items()
        }
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError("v7 winner trend input is unreadable") from error
    selection = payloads["selection"]
    epoch1 = payloads["epoch1"]
    epoch2 = payloads["epoch2"]
    selected_id = selection.get("selected_contract_candidate_id")
    candidate = structured_contract_candidate(selected_id)
    common_fields = (
        "internal_split_manifest_sha256",
        "task_multiset_sha256",
        "evaluation_task_plan_sha256",
        "cache_manifest_sha256",
    )
    if (
        selection.get("artifact_type")
        != "stage2_structured_contract_candidate_selection"
        or selection.get("status") != "selected"
        or any(
            diagnostic.get("schema_version")
            != STRUCTURED_FACTS_SCHEMA_VERSION
            or diagnostic.get("execution_version")
            != STRUCTURED_FACTS_EXECUTION_VERSION
            or diagnostic.get("artifact_type")
            != "stage2_structured_contract_epoch_diagnostic"
            or diagnostic.get("status") != "pass"
            or any(
                diagnostic.get(field) != value
                for field, value in candidate.items()
            )
            for diagnostic in (epoch1, epoch2)
        )
        or epoch1.get("checkpoint_global_step") != 938
        or epoch2.get("checkpoint_global_step") != 1_876
        or any(epoch1.get(field) != epoch2.get(field) for field in common_fields)
        or not _hard_eligible(epoch1)
        or not _hard_eligible(epoch2)
    ):
        raise ValueError("v7 winner trend identity or integrity is invalid")
    first = epoch1["metrics"]
    second = epoch2["metrics"]
    trend_metrics = (
        "count_exact_accuracy",
        "descriptor_macro_nmae",
        "caption_false_fact_rate",
    )
    if any(
        not isinstance(metrics.get(name), (int, float))
        or isinstance(metrics.get(name), bool)
        or not math.isfinite(float(metrics[name]))
        for metrics in (first, second)
        for name in trend_metrics
    ):
        raise ValueError("v7 winner trend metrics must be finite point values")
    deltas = {
        "count_exact_accuracy": (
            float(second["count_exact_accuracy"])
            - float(first["count_exact_accuracy"])
        ),
        "descriptor_macro_nmae": (
            float(second["descriptor_macro_nmae"])
            - float(first["descriptor_macro_nmae"])
        ),
        "caption_false_fact_rate": (
            float(second["caption_false_fact_rate"])
            - float(first["caption_false_fact_rate"])
        ),
    }
    violations = {
        "count_exact_decline": deltas["count_exact_accuracy"] < -0.01,
        "descriptor_nmae_increase": deltas["descriptor_macro_nmae"] > 0.02,
        "caption_false_fact_increase": (
            deltas["caption_false_fact_rate"] > 0.01
        ),
    }
    allowed = not any(violations.values())
    return {
        "schema_version": STRUCTURED_FACTS_SCHEMA_VERSION,
        "execution_version": STRUCTURED_FACTS_EXECUTION_VERSION,
        "artifact_type": "stage2_structured_v7_winner_trend_assessment",
        "status": "pass" if allowed else "stop",
        **candidate,
        "selection_manifest_sha256": sha256_file(paths["selection"]),
        "epoch1_diagnostic_sha256": sha256_file(paths["epoch1"]),
        "epoch2_diagnostic_sha256": sha256_file(paths["epoch2"]),
        "metric_deltas_epoch2_minus_epoch1": deltas,
        "trend_violation_flags": violations,
        "formal_progression_allowed": allowed,
        "candidate_reselection_performed": False,
        "development_accessed": False,
        **CANDIDATE_ISOLATION_FIELDS,
        "sealed_data_accessed": False,
    }


def publish_v7_winner_trend_assessment(
    output_path: str | os.PathLike[str], **kwargs
) -> dict:
    return _publish_json(
        Path(output_path).expanduser().resolve(),
        build_v7_winner_trend_assessment(**kwargs),
    )


def build_v7_formal_activation(
    *,
    selection_manifest_path: str | os.PathLike[str],
    winner_trend_manifest_path: str | os.PathLike[str],
    explicit_user_authorization: bool,
) -> dict:
    selection_path = Path(selection_manifest_path).expanduser().resolve()
    try:
        selection = json.loads(selection_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError("v7 contract selection manifest is unreadable") from error
    trend_path = Path(winner_trend_manifest_path).expanduser().resolve()
    try:
        trend = json.loads(trend_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError("v7 winner trend manifest is unreadable") from error
    candidate_id = selection.get("selected_contract_candidate_id")
    candidate = structured_contract_candidate(candidate_id)
    if (
        explicit_user_authorization is not True
        or selection.get("schema_version") != STRUCTURED_FACTS_SCHEMA_VERSION
        or selection.get("execution_version") != STRUCTURED_FACTS_EXECUTION_VERSION
        or selection.get("artifact_type")
        != "stage2_structured_contract_candidate_selection"
        or selection.get("status") != "selected"
        or selection.get("manual_override_allowed") is not False
        or selection.get("formal_training_authorized") is not False
        or selection.get("selected_preference_loss_coefficient")
        != candidate["preference_loss_coefficient"]
        or selection.get("selected_batch_order_strategy")
        != candidate["batch_order_strategy"]
        or selection.get("candidate_library_accessed") is not False
        or selection.get("sealed_data_accessed") is not False
        or trend.get("artifact_type")
        != "stage2_structured_v7_winner_trend_assessment"
        or trend.get("schema_version") != STRUCTURED_FACTS_SCHEMA_VERSION
        or trend.get("execution_version")
        != STRUCTURED_FACTS_EXECUTION_VERSION
        or trend.get("status") != "pass"
        or trend.get("contract_candidate_id") != candidate_id
        or trend.get("selection_manifest_sha256")
        != sha256_file(selection_path)
        or trend.get("formal_progression_allowed") is not True
        or trend.get("candidate_reselection_performed") is not False
        or trend.get("development_accessed") is not False
        or trend.get("candidate_library_accessed") is not False
        or trend.get("sealed_data_accessed") is not False
    ):
        raise ValueError("v7 formal activation lacks explicit valid authorization")
    return {
        "schema_version": STRUCTURED_FACTS_SCHEMA_VERSION,
        "execution_version": STRUCTURED_FACTS_EXECUTION_VERSION,
        "artifact_type": "stage2_structured_v7_formal_activation",
        "status": "authorized",
        "selection_manifest_sha256": sha256_file(selection_path),
        "winner_trend_manifest_sha256": sha256_file(trend_path),
        **candidate,
        "formal_training_authorized": True,
        "development_access_authorized": False,
        "graph_use_authorized": False,
        "manual_override_allowed": False,
        **CANDIDATE_ISOLATION_FIELDS,
        "sealed_data_accessed": False,
    }


def publish_v7_formal_activation(
    output_path: str | os.PathLike[str], **kwargs
) -> dict:
    return _publish_json(
        Path(output_path).expanduser().resolve(),
        build_v7_formal_activation(**kwargs),
    )
