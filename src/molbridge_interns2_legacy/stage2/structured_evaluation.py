"""Schema-6 metrics and frozen development gates for structured facts."""

from __future__ import annotations

import json
import math
import os
import tempfile
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from .bootstrap import scaffold_block_bootstrap
from .caption_parser import ControlledCaptionParser
from .facts import build_structure_fact_registry
from .hashing import is_sha256, sha256_file
from .metrics import (
    binary_balanced_accuracy,
    caption_fact_metrics,
    count_exact_accuracy,
    descriptor_macro_nmae,
    local_macro_f1,
    preference_metrics,
)
from .parsing import DeterministicParser
from .provenance import CANDIDATE_ISOLATION_FIELDS, has_candidate_isolation_fields
from .schemas import STRUCTURED_FACTS_EXECUTION_VERSION, STRUCTURED_FACTS_SCHEMA_VERSION
from .seed42_evaluation import (
    evaluate_development_gate,
    evaluate_graph_use_gate,
    validation_composite_from_metrics,
)
from .structured_facts import MIXER_PARAMETER_COUNTS


STRUCTURED_DEVELOPMENT_ARTIFACT = "stage2_structured_facts_development_gate_report"
STRUCTURED_GRAPH_USE_ARTIFACT = "stage2_structured_facts_graph_use_report"
STRUCTURED_TASK_INTEGRITY_FIELDS = (
    "caption_nonbinary_fact_count",
    "caption_polarity_pattern_violation_count",
    "preference_answer_type_parser_mismatch_count",
)
DESCRIPTOR_FACTS = frozenset(
    {
        "molecular_weight",
        "tpsa",
        "mol_log_p",
        "h_bond_donor_count",
        "h_bond_acceptor_count",
        "fraction_csp3",
    }
)
_LOWER_CAPABILITY = (
    "binary_balanced_accuracy",
    "count_exact_accuracy",
    "local_macro_f1",
    "caption_fact_precision",
    "caption_fact_recall",
    "preference_accuracy",
    "preference_auroc",
)
_UPPER_CAPABILITY = ("descriptor_macro_nmae", "caption_false_fact_rate")


def compute_structured_generation_metrics(
    records: Sequence[Mapping],
    *,
    descriptor_training_standard_deviations: Mapping[str, float],
    _allow_resampled_duplicates: bool = False,
) -> dict[str, float | int]:
    if not records:
        raise ValueError("structured generation metrics require non-empty records")
    parser = DeterministicParser()
    caption_parser = ControlledCaptionParser()
    binary_truth, binary_predicted = [], []
    count_truth, count_predicted = [], []
    local_truth, local_predicted = [], []
    caption_truth, caption_predicted = [], []
    descriptor_truth: dict[str, list[float]] = {}
    descriptor_predicted: dict[str, list[float | None]] = {}
    preference_labels, preference_margins = [], []
    preference_assigned = 0
    corruption_available = 0
    parse_failures = 0
    parsed_outputs = 0
    identities = []
    for raw in records:
        record = dict(raw)
        identity = record.get("molecule_hash")
        scaffold = record.get("scaffold_hash")
        fact_ids = record.get("fact_ids")
        if (
            not is_sha256(identity)
            or not is_sha256(scaffold)
            or not isinstance(fact_ids, list)
            or not fact_ids
            or not isinstance(record.get("target"), str)
            or not isinstance(record.get("raw_output"), str)
        ):
            raise ValueError("structured generation record identity or text is invalid")
        identities.append(identity)
        task = record.get("assigned_task_type")
        answer_type = str(record.get("answer_type"))
        if task == "caption":
            truth_parse = caption_parser.parse(record["target"])
            output_parse = caption_parser.parse(record["raw_output"])
            if not truth_parse.ok:
                raise ValueError("structured caption target is not controlled")
            truth_value = truth_parse.facts
            predicted_value = output_parse.facts if output_parse.ok else None
        else:
            truth_parse = parser.parse(record["target"], answer_type)
            output_parse = parser.parse(record["raw_output"], answer_type)
            if not truth_parse.ok:
                raise ValueError("structured native target is not parser-valid")
            truth_value = truth_parse.value
            predicted_value = output_parse.value if output_parse.ok else None
        parsed_outputs += 1
        if not output_parse.ok:
            parse_failures += 1

        if task == "binary":
            binary_truth.append(bool(truth_value))
            binary_predicted.append(predicted_value)
        elif task == "count":
            count_truth.append(int(truth_value))
            count_predicted.append(predicted_value)
        elif task == "local":
            local_truth.append(bool(truth_value))
            local_predicted.append(predicted_value)
        elif task == "descriptor":
            fact_id = fact_ids[0]
            descriptor_truth.setdefault(fact_id, []).append(float(truth_value))
            descriptor_predicted.setdefault(fact_id, []).append(
                None if predicted_value is None else float(predicted_value)
            )
        elif task == "caption":
            caption_truth.append(set(truth_value))
            caption_predicted.append(
                None if predicted_value is None else set(predicted_value)
            )
        if task == "preference":
            preference_assigned += 1
            if record.get("corruption_available") is True:
                corruption_available += 1
            if record.get("preference_mask") is True:
                label = record.get("correct_is_first")
                margin = record.get("paired_margin")
                if not isinstance(label, bool) or not isinstance(margin, (int, float)):
                    raise ValueError("structured preference metric record is incomplete")
                preference_labels.append(label)
                preference_margins.append(float(margin))
    if not _allow_resampled_duplicates and len(set(identities)) != len(identities):
        raise ValueError("structured generation records contain duplicate molecules")
    metrics: dict[str, float | int] = {
        "binary_balanced_accuracy": binary_balanced_accuracy(binary_truth, binary_predicted),
        "count_exact_accuracy": count_exact_accuracy(count_truth, count_predicted),
        "local_macro_f1": local_macro_f1(local_truth, local_predicted),
        "descriptor_macro_nmae": descriptor_macro_nmae(
            descriptor_truth,
            descriptor_predicted,
            descriptor_training_standard_deviations,
        ),
    }
    caption = caption_fact_metrics(caption_truth, caption_predicted)
    preference = preference_metrics(
        correct_is_first=preference_labels,
        paired_margins=preference_margins,
    )
    metrics.update(
        {
            "caption_fact_precision": caption["fact_precision"],
            "caption_fact_recall": caption["fact_recall"],
            "caption_false_fact_rate": caption["false_fact_rate"],
            "preference_accuracy": preference["accuracy"],
            "preference_auroc": preference["auroc"],
            "preference_mean_margin": preference["mean_paired_margin"],
            "corruption_coverage": (
                corruption_available / preference_assigned
                if preference_assigned
                else 0.0
            ),
            "parse_failure_count": parse_failures,
            "parse_failure_rate": parse_failures / parsed_outputs,
        }
    )
    metrics["validation_composite"] = validation_composite_from_metrics(metrics)
    return metrics


def structured_task_contract_counts(records: Sequence[Mapping]) -> dict[str, int]:
    registry = build_structure_fact_registry()
    parser = DeterministicParser()
    caption_parser = ControlledCaptionParser()
    nonbinary = 0
    pattern_violations = 0
    preference_mismatches = 0
    for record in records:
        task = record.get("assigned_task_type")
        fact_ids = record.get("fact_ids")
        if not isinstance(fact_ids, list) or not fact_ids:
            raise ValueError("structured task contract requires fact identities")
        if task == "caption":
            nonbinary += sum(
                registry.get(fact_id).answer_type != "binary" for fact_id in fact_ids
            )
            parsed = caption_parser.parse(str(record.get("target", "")))
            if not parsed.ok:
                pattern_violations += 1
            else:
                values = [fact.rsplit("=", 1)[1] for fact in parsed.facts]
                if (
                    len(fact_ids) != 3
                    or len(parsed.facts) != 3
                    or values.count("present") not in {1, 2}
                    or values.count("absent") not in {1, 2}
                ):
                    pattern_violations += 1
        elif task == "preference" and record.get("preference_mask") is True:
            if not parser.parse(
                str(record.get("target", "")), str(record.get("answer_type", ""))
            ).ok:
                preference_mismatches += 1
    return {
        "caption_nonbinary_fact_count": nonbinary,
        "caption_polarity_pattern_violation_count": pattern_violations,
        "preference_answer_type_parser_mismatch_count": preference_mismatches,
    }


def build_structured_development_gate_report(
    records: Sequence[Mapping],
    *,
    checkpoint_manifest_sha256: str,
    frozen_zinc_training_standard_deviations: Mapping[str, float],
    integrity: Mapping,
    draws: int = 10_000,
    seed: int = 20_260_716,
) -> dict:
    if (
        not is_sha256(checkpoint_manifest_sha256)
        or draws <= 0
        or set(frozen_zinc_training_standard_deviations) != DESCRIPTOR_FACTS
        or any(
            not isinstance(value, (int, float))
            or not math.isfinite(float(value))
            or float(value) <= 0
            for value in frozen_zinc_training_standard_deviations.values()
        )
    ):
        raise ValueError("structured development inputs or frozen ZINC stds are invalid")
    point = compute_structured_generation_metrics(
        records,
        descriptor_training_standard_deviations=(
            frozen_zinc_training_standard_deviations
        ),
    )
    scaffold_blocks: dict[str, list[int]] = {}
    for index, record in enumerate(records):
        scaffold = record.get("scaffold_hash")
        if not is_sha256(scaffold):
            raise ValueError("structured bootstrap scaffold identity is invalid")
        scaffold_blocks.setdefault(scaffold, []).append(index)
    ordered_blocks = [scaffold_blocks[key] for key in sorted(scaffold_blocks)]
    interval_metrics = (
        _LOWER_CAPABILITY
        + _UPPER_CAPABILITY
        + ("preference_mean_margin", "parse_failure_rate")
    )
    distributions = {name: [] for name in interval_metrics}
    rng = np.random.default_rng(seed)
    attempts = 0
    maximum_attempts = max(1_000, draws * 1_000)
    while len(distributions[interval_metrics[0]]) < draws and attempts < maximum_attempts:
        attempts += 1
        selected = rng.integers(0, len(ordered_blocks), size=len(ordered_blocks))
        indices = [
            record_index
            for block_index in selected
            for record_index in ordered_blocks[int(block_index)]
        ]
        sampled = [records[index] for index in indices]
        try:
            metrics = compute_structured_generation_metrics(
                sampled,
                descriptor_training_standard_deviations=(
                    frozen_zinc_training_standard_deviations
                ),
                _allow_resampled_duplicates=True,
            )
        except ValueError:
            continue
        if any(not math.isfinite(float(metrics[name])) for name in interval_metrics):
            continue
        for name in interval_metrics:
            distributions[name].append(float(metrics[name]))
    if len(distributions[interval_metrics[0]]) != draws:
        raise ValueError("structured scaffold bootstrap did not produce enough draws")
    capability = {
        name: {
            "point": point[name],
            "lower_95": float(np.quantile(distributions[name], 0.05, method="linear")),
        }
        for name in _LOWER_CAPABILITY
    }
    capability.update(
        {
            name: {
                "point": point[name],
                "upper_95": float(
                    np.quantile(distributions[name], 0.95, method="linear")
                ),
            }
            for name in _UPPER_CAPABILITY
        }
    )
    capability["preference_mean_margin"] = {
        "point": point["preference_mean_margin"],
        "lower_95": float(
            np.quantile(
                distributions["preference_mean_margin"], 0.05, method="linear"
            )
        ),
    }
    capability["corruption_coverage"] = {"point": point["corruption_coverage"]}
    integrity_payload = dict(integrity)
    integrity_payload["unparseable_rate"] = {
        "point": point["parse_failure_rate"],
        "upper_95": float(
            np.quantile(distributions["parse_failure_rate"], 0.95, method="linear")
        ),
    }
    return {
        "schema_version": STRUCTURED_FACTS_SCHEMA_VERSION,
        "execution_version": STRUCTURED_FACTS_EXECUTION_VERSION,
        "artifact_type": STRUCTURED_DEVELOPMENT_ARTIFACT,
        "seed": 42,
        "checkpoint_manifest_sha256": checkpoint_manifest_sha256,
        "descriptor_normalization_source": "frozen_original_zinc_training_std",
        "point_metrics": point,
        "capability": capability,
        "integrity": integrity_payload,
        "bootstrap": {
            "draws": draws,
            "seed": seed,
            "unit": "complete_murcko_scaffold",
            "confidence": "one_sided_95",
            "quantile_interpolation": "linear",
            "scaffold_count": len(ordered_blocks),
        },
    }


def evaluate_structured_development_gate(report: Mapping) -> dict:
    if (
        report.get("schema_version") != STRUCTURED_FACTS_SCHEMA_VERSION
        or report.get("execution_version") != STRUCTURED_FACTS_EXECUTION_VERSION
        or report.get("artifact_type") != STRUCTURED_DEVELOPMENT_ARTIFACT
        or report.get("descriptor_normalization_source")
        != "frozen_original_zinc_training_std"
    ):
        raise ValueError("structured development gate report identity is invalid")
    legacy = dict(report)
    legacy.update(
        {
            "schema_version": 3,
            "execution_version": "route_b_stage2_seed42_adapter_only_v1",
            "artifact_type": "stage2_seed42_development_gate_report",
        }
    )
    result = evaluate_development_gate(legacy)
    integrity = report.get("integrity")
    if not isinstance(integrity, Mapping):
        raise ValueError("structured development integrity is missing")
    failed = set(result["failed_gates"])
    failed.update(
        field for field in STRUCTURED_TASK_INTEGRITY_FIELDS if integrity.get(field) != 0
    )
    return {"status": "pass" if not failed else "fail", "failed_gates": sorted(failed)}


def evaluate_structured_graph_use_gate(report: Mapping) -> dict:
    if (
        report.get("schema_version") != STRUCTURED_FACTS_SCHEMA_VERSION
        or report.get("execution_version") != STRUCTURED_FACTS_EXECUTION_VERSION
        or report.get("artifact_type") != STRUCTURED_GRAPH_USE_ARTIFACT
        or report.get("seed") != 42
        or not is_sha256(report.get("checkpoint_manifest_sha256"))
        or not has_candidate_isolation_fields(report)
        or report.get("sealed_data_accessed") is not False
    ):
        raise ValueError("structured graph-use report identity is invalid")
    legacy = dict(report)
    legacy.update(
        {
            "schema_version": 3,
            "execution_version": "route_b_stage2_seed42_adapter_only_v1",
            "artifact_type": "stage2_seed42_graph_use_report",
        }
    )
    return evaluate_graph_use_gate(legacy)


def select_structured_best_epoch(epoch_results: Sequence[Mapping]) -> dict:
    raise RuntimeError("Unbound historical selection is retired; use the project-root v2 selection CLI with its frozen policy.")


def _read_gate_json(path: Path, label: str) -> dict:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"{label} is unreadable") from error
    if not isinstance(payload, dict):
        raise ValueError(f"{label} must contain one JSON object")
    return payload


def _write_gate_json(path: Path, payload: Mapping, *, exclusive: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if exclusive and path.exists():
        raise FileExistsError(path)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary_path = Path(temporary)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(dict(payload), handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        if exclusive and path.exists():
            raise FileExistsError(path)
        temporary_path.replace(path)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise


class StructuredFactsGateController:
    """Persist the schema-7 development and graph-use protocol."""

    _STATES = {
        "initial",
        "seed42_trained",
        "development_passed",
        "checkpoint_frozen",
        "terminal_fail",
    }

    def __init__(self, state_path: str | Path, *, frozen_config_sha256: str) -> None:
        if not is_sha256(frozen_config_sha256):
            raise ValueError("structured gate requires a frozen config SHA256")
        self.state_path = Path(state_path).expanduser().resolve()
        self.payload = {
            "schema_version": STRUCTURED_FACTS_SCHEMA_VERSION,
            "execution_version": STRUCTURED_FACTS_EXECUTION_VERSION,
            "artifact_type": "stage2_structured_facts_gate_state",
            "state": "initial",
            "frozen_config_sha256": frozen_config_sha256,
            "history": [],
            "selected_checkpoint_manifest_sha256": None,
            **CANDIDATE_ISOLATION_FIELDS,
            "sealed_data_accessed": False,
        }
        _write_gate_json(self.state_path, self.payload, exclusive=True)

    @classmethod
    def load(cls, state_path: str | Path) -> "StructuredFactsGateController":
        path = Path(state_path).expanduser().resolve()
        payload = _read_gate_json(path, "structured gate state")
        if (
            payload.get("schema_version") != STRUCTURED_FACTS_SCHEMA_VERSION
            or payload.get("execution_version") != STRUCTURED_FACTS_EXECUTION_VERSION
            or payload.get("artifact_type") != "stage2_structured_facts_gate_state"
            or payload.get("state") not in cls._STATES
            or not is_sha256(payload.get("frozen_config_sha256"))
            or not isinstance(payload.get("history"), list)
            or not has_candidate_isolation_fields(payload)
            or payload.get("sealed_data_accessed") is not False
        ):
            raise ValueError("structured gate state is invalid")
        instance = cls.__new__(cls)
        instance.state_path = path
        instance.payload = payload
        return instance

    @property
    def state(self) -> str:
        return str(self.payload["state"])

    def _require(self, expected: str) -> None:
        if self.state.startswith("terminal"):
            raise RuntimeError("structured gate protocol is terminal")
        if self.state != expected:
            raise RuntimeError(
                f"structured gate requires {expected}, current state is {self.state}"
            )

    def _transition(self, state: str, evidence: Mapping[str, str]) -> None:
        self.payload["state"] = state
        self.payload["history"].append({"state": state, "evidence": dict(evidence)})
        _write_gate_json(self.state_path, self.payload, exclusive=False)

    def record_seed42_trained(self, training_manifest_path: str | Path) -> None:
        self._require("initial")
        path = Path(training_manifest_path).expanduser().resolve()
        payload = _read_gate_json(path, "structured training summary")
        if (
            payload.get("schema_version") != STRUCTURED_FACTS_SCHEMA_VERSION
            or payload.get("execution_version") != STRUCTURED_FACTS_EXECUTION_VERSION
            or payload.get("artifact_type")
            != "stage2_structured_facts_training_summary"
            or payload.get("status") != "completed"
            or payload.get("seed") != 42
            or payload.get("global_step") != 5_616
            or not has_candidate_isolation_fields(payload)
            or payload.get("sealed_data_accessed") is not False
        ):
            raise ValueError("structured training summary is not valid schema 7 evidence")
        self._transition(
            "seed42_trained", {"training_manifest_sha256": sha256_file(path)}
        )

    def record_development(
        self,
        selection_manifest_path: str | Path,
        development_report_path: str | Path,
    ) -> None:
        self._require("seed42_trained")
        selection_path = Path(selection_manifest_path).expanduser().resolve()
        report_path = Path(development_report_path).expanduser().resolve()
        selection = _read_gate_json(selection_path, "structured checkpoint selection")
        report = _read_gate_json(report_path, "structured development report")
        checkpoint_sha256 = selection.get("selected_checkpoint_manifest_sha256")
        if (
            selection.get("schema_version") != STRUCTURED_FACTS_SCHEMA_VERSION
            or selection.get("execution_version") != STRUCTURED_FACTS_EXECUTION_VERSION
            or selection.get("artifact_type")
            != "stage2_structured_facts_checkpoint_selection"
            or selection.get("status") != "selected"
            or not is_sha256(checkpoint_sha256)
            or not has_candidate_isolation_fields(selection)
            or selection.get("sealed_data_accessed") is not False
            or report.get("checkpoint_manifest_sha256") != checkpoint_sha256
        ):
            raise ValueError("structured development does not bind the selected checkpoint")
        result = evaluate_structured_development_gate(report)
        evidence = {
            "selection_manifest_sha256": sha256_file(selection_path),
            "development_report_sha256": sha256_file(report_path),
        }
        if result["status"] != "pass":
            self._transition("terminal_fail", evidence)
            return
        self.payload["selected_checkpoint_manifest_sha256"] = checkpoint_sha256
        self._transition("development_passed", evidence)

    def freeze_checkpoint(
        self,
        checkpoint_manifest_path: str | Path,
        graph_use_report_path: str | Path,
    ) -> None:
        self._require("development_passed")
        checkpoint_path = Path(checkpoint_manifest_path).expanduser().resolve()
        graph_path = Path(graph_use_report_path).expanduser().resolve()
        checkpoint_sha256 = sha256_file(checkpoint_path)
        graph = _read_gate_json(graph_path, "structured graph-use report")
        if (
            checkpoint_sha256 != self.payload["selected_checkpoint_manifest_sha256"]
            or graph.get("checkpoint_manifest_sha256") != checkpoint_sha256
        ):
            raise ValueError("structured graph-use does not bind the selected checkpoint")
        result = evaluate_structured_graph_use_gate(graph)
        evidence = {
            "checkpoint_manifest_sha256": checkpoint_sha256,
            "graph_use_report_sha256": sha256_file(graph_path),
        }
        if result["status"] != "pass":
            self._transition("terminal_fail", evidence)
            return
        self._transition("checkpoint_frozen", evidence)


def numeric_score(metrics: Mapping[str, float]) -> float:
    count = metrics.get("count_exact_accuracy")
    descriptor = metrics.get("descriptor_macro_nmae")
    if (
        not isinstance(count, (int, float))
        or not math.isfinite(float(count))
        or not isinstance(descriptor, (int, float))
        or not math.isfinite(float(descriptor))
    ):
        raise ValueError("structured numeric score metrics are invalid")
    return float(
        (float(count) + max(0.0, 1.0 - min(float(descriptor), 1.0))) / 2.0
    )


def build_structured_mixer_proxy_result(
    *,
    records: Sequence[Mapping],
    baseline_records: Sequence[Mapping] | None,
    mixer_depth: int,
    checkpoint_manifest_sha256: str,
    internal_split_manifest_sha256: str,
    task_plan_manifest_sha256: str,
    cache_manifest_sha256: str,
    validation_language_loss: float,
    descriptor_training_standard_deviations: Mapping[str, float],
    integrity: Mapping,
    draws: int = 2_000,
    seed: int = 20_260_716,
    _paired_comparison_metrics: Sequence[str] | None = None,
) -> dict:
    if (
        mixer_depth not in MIXER_PARAMETER_COUNTS
        or any(
            not is_sha256(value)
            for value in (
                checkpoint_manifest_sha256,
                internal_split_manifest_sha256,
                task_plan_manifest_sha256,
                cache_manifest_sha256,
            )
        )
        or not isinstance(validation_language_loss, (int, float))
        or not math.isfinite(float(validation_language_loss))
        or draws <= 0
    ):
        raise ValueError("structured mixer proxy identity is invalid")
    point = compute_structured_generation_metrics(
        records,
        descriptor_training_standard_deviations=descriptor_training_standard_deviations,
    )
    value_parser = DeterministicParser()
    caption_parser = ControlledCaptionParser()
    parse_failures = []
    scaffold_hashes = []
    for record in records:
        parsed = (
            caption_parser.parse(str(record.get("raw_output", "")))
            if record.get("assigned_task_type") == "caption"
            else value_parser.parse(
                str(record.get("raw_output", "")),
                str(record.get("answer_type", "")),
            )
        )
        parse_failures.append(float(not parsed.ok))
        scaffold_hashes.append(str(record.get("scaffold_hash", "")))
    parse_interval = scaffold_block_bootstrap(
        parse_failures,
        scaffold_hashes,
        draws=draws,
        seed=seed,
    )
    point["unparseable_upper_95"] = parse_interval.one_sided_upper_95
    point_numeric = numeric_score(point)
    comparison = None
    if mixer_depth == 0:
        if baseline_records is not None:
            raise ValueError("depth-zero mixer proxy cannot compare against itself")
    else:
        if baseline_records is None or len(baseline_records) != len(records):
            raise ValueError("mixer proxy requires paired depth-zero records")
        paired = []
        blocks: dict[str, list[int]] = {}
        for index, (before, after) in enumerate(zip(baseline_records, records)):
            if (
                before.get("molecule_hash") != after.get("molecule_hash")
                or before.get("scaffold_hash") != after.get("scaffold_hash")
                or not is_sha256(after.get("scaffold_hash"))
            ):
                raise ValueError("mixer proxy records are not molecule/scaffold paired")
            paired.append((before, after))
            blocks.setdefault(after["scaffold_hash"], []).append(index)
        baseline_point = compute_structured_generation_metrics(
            baseline_records,
            descriptor_training_standard_deviations=(
                descriptor_training_standard_deviations
            ),
        )
        ordered_blocks = [blocks[key] for key in sorted(blocks)]
        names = (
            (
                "binary_balanced_accuracy",
                "local_macro_f1",
                "caption_fact_precision",
                "caption_fact_recall",
                "caption_false_fact_rate",
                "preference_accuracy",
                "preference_auroc",
                "numeric_score",
            )
            if _paired_comparison_metrics is None
            else tuple(_paired_comparison_metrics)
        )
        if (
            not names
            or len(set(names)) != len(names)
            or "numeric_score" not in names
            or any(name != "numeric_score" and name not in point for name in names)
        ):
            raise ValueError("structured paired comparison metrics are invalid")
        distributions = {name: [] for name in names}
        rng = np.random.default_rng(seed)
        attempts = 0
        maximum_attempts = max(1_000, draws * 1_000)
        while len(distributions[names[0]]) < draws and attempts < maximum_attempts:
            attempts += 1
            chosen = rng.integers(0, len(ordered_blocks), size=len(ordered_blocks))
            indices = [
                item
                for block_index in chosen
                for item in ordered_blocks[int(block_index)]
            ]
            before_sample = [baseline_records[index] for index in indices]
            after_sample = [records[index] for index in indices]
            try:
                before_metrics = compute_structured_generation_metrics(
                    before_sample,
                    descriptor_training_standard_deviations=(
                        descriptor_training_standard_deviations
                    ),
                    _allow_resampled_duplicates=True,
                )
                after_metrics = compute_structured_generation_metrics(
                    after_sample,
                    descriptor_training_standard_deviations=(
                        descriptor_training_standard_deviations
                    ),
                    _allow_resampled_duplicates=True,
                )
            except ValueError:
                continue
            values = {
                name: float(after_metrics[name]) - float(before_metrics[name])
                for name in names
                if name != "numeric_score"
            }
            values["numeric_score"] = numeric_score(after_metrics) - numeric_score(
                before_metrics
            )
            if any(not math.isfinite(value) for value in values.values()):
                continue
            for name, value in values.items():
                distributions[name].append(value)
        if len(distributions[names[0]]) != draws:
            raise ValueError("mixer proxy paired bootstrap did not produce enough draws")
        point_differences = {
            name: float(point[name]) - float(baseline_point[name])
            for name in names
            if name != "numeric_score"
        }
        point_differences["numeric_score"] = point_numeric - numeric_score(
            baseline_point
        )
        comparison = {
            name: {
                "point": point_differences[name],
                "lower_95": float(
                    np.quantile(distributions[name], 0.05, method="linear")
                ),
                "upper_95": float(
                    np.quantile(distributions[name], 0.95, method="linear")
                ),
                "draws": draws,
                "seed": seed,
                "unit_count": len(ordered_blocks),
                "quantile_interpolation": "linear",
            }
            for name in names
        }
    return {
        "schema_version": STRUCTURED_FACTS_SCHEMA_VERSION,
        "execution_version": STRUCTURED_FACTS_EXECUTION_VERSION,
        "artifact_type": "stage2_structured_mixer_proxy_result",
        "status": "pass",
        "mixer_depth": mixer_depth,
        "adapter_parameter_count": MIXER_PARAMETER_COUNTS[mixer_depth],
        "checkpoint_manifest_sha256": checkpoint_manifest_sha256,
        "internal_split_manifest_sha256": internal_split_manifest_sha256,
        "task_plan_manifest_sha256": task_plan_manifest_sha256,
        "cache_manifest_sha256": cache_manifest_sha256,
        "validation_language_loss": float(validation_language_loss),
        "metrics": point,
        "numeric_score": point_numeric,
        "comparison_to_depth0": comparison,
        "integrity": dict(integrity),
    }


def build_structured_contract_proxy_result(
    *,
    records: Sequence[Mapping],
    baseline_records: Sequence[Mapping] | None,
    contract_candidate_id: str,
    checkpoint_manifest_sha256: str,
    internal_split_manifest_sha256: str,
    task_multiset_sha256: str,
    evaluation_task_plan_sha256: str,
    cache_manifest_sha256: str,
    validation_language_loss: float,
    descriptor_training_standard_deviations: Mapping[str, float],
    integrity: Mapping,
    draws: int = 2_000,
    seed: int = 20_260_716,
) -> dict:
    """Build a depth-zero v7 result while reusing the paired metric engine.

    The legacy depth selector below chooses only whether the shared evaluator
    computes a paired comparison. Its architecture identity is discarded and
    never enters the v7 artifact.
    """

    from .structured_contract_selection import (
        BASELINE_CANDIDATE,
        COMPARISON_METRICS,
    )
    from .structured_facts import structured_contract_candidate

    candidate = structured_contract_candidate(contract_candidate_id)
    is_baseline = contract_candidate_id == BASELINE_CANDIDATE
    legacy = build_structured_mixer_proxy_result(
        records=records,
        baseline_records=baseline_records,
        mixer_depth=0 if is_baseline else 1,
        checkpoint_manifest_sha256=checkpoint_manifest_sha256,
        internal_split_manifest_sha256=internal_split_manifest_sha256,
        task_plan_manifest_sha256=evaluation_task_plan_sha256,
        cache_manifest_sha256=cache_manifest_sha256,
        validation_language_loss=validation_language_loss,
        descriptor_training_standard_deviations=(
            descriptor_training_standard_deviations
        ),
        integrity=integrity,
        draws=draws,
        seed=seed,
        _paired_comparison_metrics=COMPARISON_METRICS,
    )
    return {
        "schema_version": STRUCTURED_FACTS_SCHEMA_VERSION,
        "execution_version": STRUCTURED_FACTS_EXECUTION_VERSION,
        "artifact_type": "stage2_structured_contract_proxy_result",
        "status": "pass",
        **candidate,
        "checkpoint_manifest_sha256": checkpoint_manifest_sha256,
        "internal_split_manifest_sha256": internal_split_manifest_sha256,
        "task_multiset_sha256": task_multiset_sha256,
        "evaluation_task_plan_sha256": evaluation_task_plan_sha256,
        "cache_manifest_sha256": cache_manifest_sha256,
        "validation_language_loss": float(validation_language_loss),
        "metrics": legacy["metrics"],
        "numeric_score": legacy["numeric_score"],
        "comparison_to_baseline": legacy["comparison_to_depth0"],
        "integrity": dict(integrity),
    }


def build_structured_contract_epoch_diagnostic(
    *,
    records: Sequence[Mapping],
    contract_candidate_id: str,
    checkpoint_manifest_sha256: str,
    checkpoint_global_step: int,
    internal_split_manifest_sha256: str,
    task_multiset_sha256: str,
    evaluation_task_plan_sha256: str,
    cache_manifest_sha256: str,
    validation_language_loss: float,
    descriptor_training_standard_deviations: Mapping[str, float],
    integrity: Mapping,
    draws: int = 2_000,
    seed: int = 20_260_716,
) -> dict:
    """Build a single-candidate epoch metric snapshot without reselection."""

    from .structured_facts import structured_contract_candidate

    if checkpoint_global_step not in {938, 1_876}:
        raise ValueError("v7 epoch diagnostic checkpoint step is invalid")
    candidate = structured_contract_candidate(contract_candidate_id)
    legacy = build_structured_mixer_proxy_result(
        records=records,
        baseline_records=None,
        mixer_depth=0,
        checkpoint_manifest_sha256=checkpoint_manifest_sha256,
        internal_split_manifest_sha256=internal_split_manifest_sha256,
        task_plan_manifest_sha256=evaluation_task_plan_sha256,
        cache_manifest_sha256=cache_manifest_sha256,
        validation_language_loss=validation_language_loss,
        descriptor_training_standard_deviations=(
            descriptor_training_standard_deviations
        ),
        integrity=integrity,
        draws=draws,
        seed=seed,
    )
    return {
        "schema_version": STRUCTURED_FACTS_SCHEMA_VERSION,
        "execution_version": STRUCTURED_FACTS_EXECUTION_VERSION,
        "artifact_type": "stage2_structured_contract_epoch_diagnostic",
        "status": "pass",
        **candidate,
        "checkpoint_manifest_sha256": checkpoint_manifest_sha256,
        "checkpoint_global_step": checkpoint_global_step,
        "internal_split_manifest_sha256": internal_split_manifest_sha256,
        "task_multiset_sha256": task_multiset_sha256,
        "evaluation_task_plan_sha256": evaluation_task_plan_sha256,
        "cache_manifest_sha256": cache_manifest_sha256,
        "validation_language_loss": float(validation_language_loss),
        "metrics": legacy["metrics"],
        "numeric_score": legacy["numeric_score"],
        "integrity": dict(integrity),
    }
