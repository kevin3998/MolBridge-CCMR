"""Seed-42 development selection, frozen gates, and single-use sealed control."""

from __future__ import annotations

import json
import hashlib
import math
import os
import tempfile
from pathlib import Path
from typing import Mapping, Sequence

import torch
import numpy as np
import torch.nn.functional as functional

from .bootstrap import paired_scaffold_block_bootstrap
from .caption_parser import CaptionParseResult, ControlledCaptionParser
from .conditional_entry import EXECUTION_VERSION, SCHEMA_VERSION
from .ddp_training import (
    Stage2TrainingBatch,
    collate_stage2_training_samples,
)
from .hashing import is_sha256, sha256_file
from .inputs import MolecularGenerationBatch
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


_LOWER_CAPABILITY_THRESHOLDS = {
    "binary_balanced_accuracy": 0.85,
    "count_exact_accuracy": 0.80,
    "local_macro_f1": 0.80,
    "caption_fact_precision": 0.90,
    "caption_fact_recall": 0.75,
    "preference_accuracy": 0.75,
    "preference_auroc": 0.80,
}
_UPPER_CAPABILITY_THRESHOLDS = {
    "descriptor_macro_nmae": 0.50,
    "caption_false_fact_rate": 0.10,
}
_POSITIVE_CAPABILITY = ("preference_mean_margin",)
_GRAPH_AT_LEAST = {
    "fixed_null_advantage": 0.10,
    "full_shuffle_advantage": 0.10,
}
_GRAPH_POSITIVE = (
    "atom_level_effect",
    "motif_level_effect",
    "global_level_effect",
    "motif_deletion_vs_sham",
    "bond_corruption_margin",
)


def validation_composite_from_metrics(metrics: Mapping[str, float]) -> float:
    from .checkpoint_selection_v2 import main_score
    return main_score(metrics)[0]


def compute_generation_metrics(
    records: Sequence[Mapping],
    *,
    descriptor_training_standard_deviations: Mapping[str, float],
    _allow_resampled_duplicates: bool = False,
) -> dict[str, float | int]:
    if not records:
        raise ValueError("generation metrics require non-empty records")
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
    for raw_record in records:
        record = dict(raw_record)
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
            raise ValueError("generation metric record identity or text is invalid")
        identities.append(identity)
        task = record.get("assigned_task_type")
        answer_type = record.get("answer_type")
        predicted_value = None
        truth_value = None
        if answer_type in {"caption", "preference"}:
            truth_parse = caption_parser.parse(record["target"])
            output_parse = caption_parser.parse(record["raw_output"])
            if not truth_parse.ok:
                raise ValueError("generation target caption is not controlled")
            parsed_outputs += 1
            if not output_parse.ok:
                parse_failures += 1
            predicted_value = output_parse.facts if output_parse.ok else None
            truth_value = truth_parse.facts
        else:
            truth_parse = parser.parse(record["target"], str(answer_type))
            output_parse = parser.parse(record["raw_output"], str(answer_type))
            if not truth_parse.ok:
                raise ValueError("generation target is not parser-valid")
            parsed_outputs += 1
            if not output_parse.ok:
                parse_failures += 1
            predicted_value = output_parse.value if output_parse.ok else None
            truth_value = truth_parse.value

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
                    raise ValueError("preference metric record is incomplete")
                preference_labels.append(label)
                preference_margins.append(float(margin))
    if not _allow_resampled_duplicates and len(set(identities)) != len(identities):
        raise ValueError("generation metric records contain duplicate molecules")
    binary = binary_balanced_accuracy(binary_truth, binary_predicted)
    count = count_exact_accuracy(count_truth, count_predicted)
    local = local_macro_f1(local_truth, local_predicted)
    descriptor = descriptor_macro_nmae(
        descriptor_truth,
        descriptor_predicted,
        descriptor_training_standard_deviations,
    )
    caption = caption_fact_metrics(caption_truth, caption_predicted)
    preference = preference_metrics(
        correct_is_first=preference_labels,
        paired_margins=preference_margins,
    )
    metrics: dict[str, float | int] = {
        "binary_balanced_accuracy": binary,
        "count_exact_accuracy": count,
        "local_macro_f1": local,
        "descriptor_macro_nmae": descriptor,
        "caption_fact_precision": caption["fact_precision"],
        "caption_fact_recall": caption["fact_recall"],
        "caption_false_fact_rate": caption["false_fact_rate"],
        "preference_accuracy": preference["accuracy"],
        "preference_auroc": preference["auroc"],
        "preference_mean_margin": preference["mean_paired_margin"],
        "corruption_coverage": (
            corruption_available / preference_assigned if preference_assigned else 0.0
        ),
        "parse_failure_count": parse_failures,
        "parse_failure_rate": parse_failures / parsed_outputs,
    }
    metrics["validation_composite"] = validation_composite_from_metrics(metrics)
    return metrics


def build_development_gate_report(
    records: Sequence[Mapping],
    *,
    checkpoint_manifest_sha256: str,
    descriptor_training_standard_deviations: Mapping[str, float],
    integrity: Mapping,
    draws: int = 10_000,
    seed: int = 20260716,
) -> dict:
    if not is_sha256(checkpoint_manifest_sha256) or draws <= 0:
        raise ValueError("development report checkpoint or bootstrap draws are invalid")
    point = compute_generation_metrics(
        records,
        descriptor_training_standard_deviations=(
            descriptor_training_standard_deviations
        ),
    )
    scaffold_blocks: dict[str, list[int]] = {}
    for index, record in enumerate(records):
        scaffold = record.get("scaffold_hash")
        if not is_sha256(scaffold):
            raise ValueError("development bootstrap scaffold identity is invalid")
        scaffold_blocks.setdefault(scaffold, []).append(index)
    ordered_blocks = [scaffold_blocks[key] for key in sorted(scaffold_blocks)]
    interval_metrics = tuple(
        _LOWER_CAPABILITY_THRESHOLDS
    ) + tuple(_UPPER_CAPABILITY_THRESHOLDS) + _POSITIVE_CAPABILITY + (
        "parse_failure_rate",
    )
    distributions = {name: [] for name in interval_metrics}
    rng = np.random.default_rng(seed)
    attempts = 0
    maximum_attempts = max(1000, draws * 1000)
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
            metrics = compute_generation_metrics(
                sampled,
                descriptor_training_standard_deviations=(
                    descriptor_training_standard_deviations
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
        raise ValueError("development bootstrap could not produce enough valid draws")

    capability = {}
    for name in _LOWER_CAPABILITY_THRESHOLDS:
        capability[name] = {
            "point": point[name],
            "lower_95": float(
                np.quantile(distributions[name], 0.05, method="linear")
            ),
        }
    for name in _UPPER_CAPABILITY_THRESHOLDS:
        capability[name] = {
            "point": point[name],
            "upper_95": float(
                np.quantile(distributions[name], 0.95, method="linear")
            ),
        }
    for name in _POSITIVE_CAPABILITY:
        capability[name] = {
            "point": point[name],
            "lower_95": float(
                np.quantile(distributions[name], 0.05, method="linear")
            ),
        }
    capability["corruption_coverage"] = {
        "point": point["corruption_coverage"]
    }
    integrity_payload = dict(integrity)
    integrity_payload["unparseable_rate"] = {
        "point": point["parse_failure_rate"],
        "upper_95": float(
            np.quantile(
                distributions["parse_failure_rate"],
                0.95,
                method="linear",
            )
        ),
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "execution_version": EXECUTION_VERSION,
        "artifact_type": "stage2_seed42_development_gate_report",
        "seed": 42,
        "checkpoint_manifest_sha256": checkpoint_manifest_sha256,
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


def greedy_generate_from_embeds(
    model: torch.nn.Module,
    prompts: MolecularGenerationBatch,
    *,
    tokenizer,
    max_new_tokens: int,
) -> list[dict]:
    """Deterministic cached greedy decoding for prompts containing molecular embeds."""

    if max_new_tokens <= 0 or max_new_tokens > 96:
        raise ValueError("generation max_new_tokens must be between 1 and 96")
    end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if not isinstance(end_id, int) or not isinstance(pad_id, int):
        raise ValueError("generation tokenizer special-token IDs are invalid")
    batch_size = prompts.inputs_embeds.shape[0]
    if len(prompts.lengths) != batch_size:
        raise ValueError("generation prompt lengths do not match the batch")
    was_training = model.training
    model.eval()
    generated: list[list[int]] = [[] for _ in range(batch_size)]
    active = torch.ones(
        batch_size,
        dtype=torch.bool,
        device=prompts.inputs_embeds.device,
    )
    terminated = [False] * batch_size
    attention_mask = prompts.attention_mask
    try:
        with torch.inference_mode():
            output = model(
                inputs_embeds=prompts.inputs_embeds,
                attention_mask=attention_mask,
                position_ids=prompts.position_ids,
                past_key_values=None,
                use_cache=True,
                return_dict=True,
            )
            if output.past_key_values is None:
                raise RuntimeError("generation backend did not return a KV cache")
            row = torch.arange(batch_size, device=output.logits.device)
            last = torch.tensor(
                [length - 1 for length in prompts.lengths],
                dtype=torch.long,
                device=output.logits.device,
            )
            next_ids = output.logits[row, last].argmax(dim=-1)
            past_key_values = output.past_key_values
            for step in range(max_new_tokens):
                active_before = active.clone()
                for index, token in enumerate(next_ids.tolist()):
                    if not bool(active_before[index]):
                        continue
                    if token == end_id:
                        active[index] = False
                        terminated[index] = True
                    else:
                        generated[index].append(int(token))
                if not torch.any(active) or step == max_new_tokens - 1:
                    break
                feed_ids = torch.where(
                    active_before,
                    next_ids,
                    torch.full_like(next_ids, pad_id),
                )
                token_embeddings = model.get_input_embeddings()(feed_ids[:, None])
                attention_mask = torch.cat(
                    [attention_mask, active_before.to(attention_mask.dtype)[:, None]],
                    dim=1,
                )
                positions = torch.tensor(
                    [length + step for length in prompts.lengths],
                    dtype=torch.long,
                    device=token_embeddings.device,
                )[:, None]
                output = model(
                    inputs_embeds=token_embeddings,
                    attention_mask=attention_mask,
                    position_ids=positions,
                    past_key_values=past_key_values,
                    use_cache=True,
                    return_dict=True,
                )
                if output.past_key_values is None:
                    raise RuntimeError("generation backend dropped its KV cache")
                past_key_values = output.past_key_values
                next_ids = output.logits[:, -1].argmax(dim=-1)
    finally:
        model.train(was_training)
    return [
        {
            "text": tokenizer.decode(token_ids, skip_special_tokens=False).strip(),
            "token_ids": token_ids,
            "termination": "im_end" if ended else "max_new_tokens",
        }
        for token_ids, ended in zip(generated, terminated)
    ]


def _sequence_log_scores(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    shifted_logits = logits[:, :-1]
    shifted_labels = labels[:, 1:]
    valid = shifted_labels != -100
    safe_labels = shifted_labels.masked_fill(~valid, 0)
    scores = functional.log_softmax(shifted_logits, dim=-1).gather(
        -1, safe_labels.unsqueeze(-1)
    ).squeeze(-1)
    counts = valid.sum(dim=1)
    if torch.any(counts == 0):
        raise ValueError("preference score has no assistant targets")
    return (scores * valid).sum(dim=1) / counts


def _preference_margins(
    batch: Stage2TrainingBatch,
    *,
    adapter: torch.nn.Module,
    model: torch.nn.Module,
    input_builder,
) -> dict[int, float]:
    indices = torch.nonzero(batch.preference_mask, as_tuple=False).flatten().tolist()
    if not indices:
        return {}
    parameter = next(adapter.parameters())
    index_tensor = torch.tensor(indices, dtype=torch.long, device=parameter.device)
    correct = batch.correct_tokens.to(parameter.device, parameter.dtype).index_select(
        0, index_tensor
    )
    corrupted = batch.corrupted_tokens.to(
        parameter.device, parameter.dtype
    ).index_select(0, index_tensor)
    embeddings = adapter(torch.cat([correct, corrupted], dim=0))
    questions = tuple(batch.questions[index] for index in indices)
    answers = tuple(batch.answers[index] for index in indices)
    task_types = tuple(batch.task_types[index] for index in indices)
    causal = input_builder.build(
        embeddings,
        questions=questions + questions,
        answers=answers + answers,
        task_types=task_types + task_types,
    )
    output = model(
        inputs_embeds=causal.inputs_embeds,
        attention_mask=causal.attention_mask,
        position_ids=causal.position_ids,
        use_cache=False,
        return_dict=True,
    )
    if not torch.isfinite(output.logits).all():
        raise FloatingPointError("preference evaluator produced non-finite logits")
    scores = _sequence_log_scores(output.logits, causal.labels)
    count = len(indices)
    differences = scores[:count] - scores[count:]
    return {index: float(value) for index, value in zip(indices, differences.tolist())}


def generate_development_records(
    dataset,
    *,
    adapter: torch.nn.Module,
    model: torch.nn.Module,
    input_builder,
    batch_size: int,
) -> tuple[dict, ...]:
    """Generate deterministic raw answers and preference margins in task order."""

    if batch_size <= 0 or len(dataset) != len(dataset.records):
        raise ValueError("development generation dataset or batch size is invalid")
    allowed_fields = (
        "molecule_hash",
        "scaffold_hash",
        "assigned_task_type",
        "effective_task_type",
        "answer_type",
        "fact_ids",
        "target",
        "preference_mask",
    )
    adapter_was_training = adapter.training
    model_was_training = model.training
    adapter.eval()
    model.eval()
    generated_records = []
    try:
        with torch.inference_mode():
            for start in range(0, len(dataset), batch_size):
                end = min(start + batch_size, len(dataset))
                samples = [dataset[index] for index in range(start, end)]
                batch = collate_stage2_training_samples(samples)
                parameter = next(adapter.parameters())
                correct = batch.correct_tokens.to(parameter.device, parameter.dtype)
                adapted = adapter(correct)
                generations: dict[int, dict] = {}
                caption_indices = [
                    index
                    for index, task_type in enumerate(batch.task_types)
                    if task_type == "caption"
                ]
                qa_indices = [
                    index
                    for index in range(len(samples))
                    if index not in set(caption_indices)
                ]
                for indices, limit in ((qa_indices, 32), (caption_indices, 96)):
                    if not indices:
                        continue
                    index_tensor = torch.tensor(
                        indices,
                        dtype=torch.long,
                        device=adapted.device,
                    )
                    prompts = input_builder.build_generation_prompts(
                        adapted.index_select(0, index_tensor),
                        questions=tuple(batch.questions[index] for index in indices),
                    )
                    outputs = greedy_generate_from_embeds(
                        model,
                        prompts,
                        tokenizer=input_builder.tokenizer,
                        max_new_tokens=limit,
                    )
                    generations.update(zip(indices, outputs))
                margins = _preference_margins(
                    batch,
                    adapter=adapter,
                    model=model,
                    input_builder=input_builder,
                )
                for local_index, (sample, task_record) in enumerate(
                    zip(samples, dataset.records[start:end])
                ):
                    record = {field: task_record[field] for field in allowed_fields}
                    generation = generations[local_index]
                    record.update(
                        {
                            "raw_output": generation["text"],
                            "generation_token_ids": generation["token_ids"],
                            "generation_termination": generation["termination"],
                        }
                    )
                    if task_record["assigned_task_type"] == "preference":
                        available = bool(sample.preference_mask)
                        record["corruption_available"] = available
                        if available:
                            correct_is_first = int(
                                hashlib.sha256(
                                    (
                                        "preference_orientation\0"
                                        + sample.molecule_hash
                                    ).encode("utf-8")
                                ).hexdigest(),
                                16,
                            ) % 2 == 0
                            correct_margin = margins[local_index]
                            record["correct_is_first"] = correct_is_first
                            record["paired_margin"] = (
                                correct_margin
                                if correct_is_first
                                else -correct_margin
                            )
                    generated_records.append(record)
    finally:
        adapter.train(adapter_was_training)
        model.train(model_was_training)
    return tuple(generated_records)


def _read_object(path: str | Path, label: str) -> dict:
    source = Path(path).expanduser().resolve()
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"{label} is unreadable") from error
    if not isinstance(payload, dict):
        raise ValueError(f"{label} must contain one JSON object")
    return payload


def _write_json_atomic(path: Path, payload: Mapping, *, exclusive: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        if exclusive:
            os.link(temporary, path)
        else:
            temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def select_seed42_best_epoch(epoch_results: Sequence[Mapping]) -> dict:
    raise RuntimeError("Unbound historical selection is retired; use the project-root v2 selection CLI with its frozen policy.")


def _valid_report_identity(report: Mapping, artifact_type: str) -> bool:
    return (
        report.get("schema_version") == SCHEMA_VERSION
        and report.get("execution_version") == EXECUTION_VERSION
        and report.get("artifact_type") == artifact_type
        and report.get("seed") == 42
        and is_sha256(report.get("checkpoint_manifest_sha256"))
    )


def evaluate_development_gate(report: Mapping) -> dict:
    if not _valid_report_identity(report, "stage2_seed42_development_gate_report"):
        raise ValueError("seed-42 development gate report identity is invalid")
    capability = report.get("capability")
    integrity = report.get("integrity")
    if not isinstance(capability, Mapping) or not isinstance(integrity, Mapping):
        raise ValueError("seed-42 development gate sections are missing")
    failed = []
    for name, threshold in _LOWER_CAPABILITY_THRESHOLDS.items():
        value = capability.get(name, {}).get("lower_95")
        if not isinstance(value, (int, float)) or not math.isfinite(value) or value < threshold:
            failed.append(name)
    for name, threshold in _UPPER_CAPABILITY_THRESHOLDS.items():
        value = capability.get(name, {}).get("upper_95")
        if not isinstance(value, (int, float)) or not math.isfinite(value) or value > threshold:
            failed.append(name)
    for name in _POSITIVE_CAPABILITY:
        value = capability.get(name, {}).get("lower_95")
        if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            failed.append(name)
    coverage = capability.get("corruption_coverage", {}).get("point")
    if not isinstance(coverage, (int, float)) or not math.isfinite(coverage) or coverage < 0.80:
        failed.append("corruption_coverage")
    zero_fields = (
        "benchmark_overlap_count",
        "prompt_identifier_count",
        "forbidden_metadata_access_count",
        "battery_claim_count",
        "missing_empty_nonfinite_count",
    )
    failed.extend(name for name in zero_fields if integrity.get(name) != 0)
    if integrity.get("sample_coverage") != 1.0:
        failed.append("sample_coverage")
    parse_upper = integrity.get("unparseable_rate", {}).get("upper_95")
    if not isinstance(parse_upper, (int, float)) or not math.isfinite(parse_upper) or parse_upper > 0.01:
        failed.append("unparseable_rate")
    for name in (
        "deterministic_generation",
        "deterministic_parser",
        "provenance_pass",
    ):
        if integrity.get(name) is not True:
            failed.append(name)
    failed.extend(
        field
        for field, expected in CANDIDATE_ISOLATION_FIELDS.items()
        if integrity.get(field) is not expected
    )
    if integrity.get("sealed_data_accessed") is not False:
        failed.append("sealed_data_accessed")
    return {
        "status": "pass" if not failed else "fail",
        "failed_gates": sorted(set(failed)),
    }


def evaluate_graph_use_gate(report: Mapping) -> dict:
    if not _valid_report_identity(report, "stage2_seed42_graph_use_report"):
        raise ValueError("seed-42 graph-use report identity is invalid")
    effects = report.get("effects")
    if not isinstance(effects, Mapping):
        raise ValueError("seed-42 graph-use effects are missing")
    failed = []
    for name, threshold in _GRAPH_AT_LEAST.items():
        value = effects.get(name, {}).get("lower_95")
        if not isinstance(value, (int, float)) or not math.isfinite(value) or value < threshold:
            failed.append(name)
    for name in _GRAPH_POSITIVE:
        value = effects.get(name, {}).get("lower_95")
        if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            failed.append(name)
    if report.get("motif_comparison_unit") != "complete_six_motif_token_set":
        failed.append("motif_comparison_unit")
    if report.get("fixed_slot_interpretability_claimed") is not False:
        failed.append("fixed_slot_interpretability_claimed")
    failed.extend(
        field
        for field, expected in CANDIDATE_ISOLATION_FIELDS.items()
        if report.get(field) is not expected
    )
    if report.get("sealed_data_accessed") is not False:
        failed.append("sealed_data_accessed")
    return {
        "status": "pass" if not failed else "fail",
        "failed_gates": sorted(set(failed)),
    }


def build_graph_use_report(
    *,
    checkpoint_manifest_sha256: str,
    comparisons: Mapping[str, Mapping[str, Sequence]],
    draws: int = 10_000,
    seed: int = 20260716,
) -> dict:
    expected = set(_GRAPH_AT_LEAST) | set(_GRAPH_POSITIVE)
    if not is_sha256(checkpoint_manifest_sha256) or set(comparisons) != expected:
        raise ValueError("graph-use comparisons or checkpoint identity are invalid")
    effects = {}
    for name in sorted(expected):
        comparison = comparisons[name]
        if set(comparison) != {"baseline", "treatment", "scaffold_hashes"}:
            raise ValueError(f"graph-use comparison {name} has invalid fields")
        result = paired_scaffold_block_bootstrap(
            baseline=comparison["baseline"],
            treatment=comparison["treatment"],
            scaffold_hashes=comparison["scaffold_hashes"],
            draws=draws,
            seed=seed,
        )
        effects[name] = {
            "point": result.point_estimate,
            "lower_95": result.one_sided_lower_95,
            "upper_95": result.one_sided_upper_95,
            "scaffold_count": result.unit_count,
        }
    return {
        "schema_version": SCHEMA_VERSION,
        "execution_version": EXECUTION_VERSION,
        "artifact_type": "stage2_seed42_graph_use_report",
        "seed": 42,
        "checkpoint_manifest_sha256": checkpoint_manifest_sha256,
        "effects": effects,
        "bootstrap": {
            "draws": draws,
            "seed": seed,
            "unit": "complete_murcko_scaffold",
            "confidence": "one_sided_95",
            "quantile_interpolation": "linear",
        },
        "motif_comparison_unit": "complete_six_motif_token_set",
        "fixed_slot_interpretability_claimed": False,
        **CANDIDATE_ISOLATION_FIELDS,
        "sealed_data_accessed": False,
    }


class Seed42GateController:
    def __init__(
        self,
        state_path: str | Path,
        *,
        frozen_config_sha256: str,
    ) -> None:
        if not is_sha256(frozen_config_sha256):
            raise ValueError("seed-42 controller requires a frozen config SHA256")
        self.state_path = Path(state_path).expanduser().resolve()
        self.payload = {
            "schema_version": SCHEMA_VERSION,
            "execution_version": EXECUTION_VERSION,
            "artifact_type": "stage2_seed42_gate_state",
            "state": "initial",
            "frozen_config_sha256": frozen_config_sha256,
            "history": [],
            "selected_checkpoint_manifest_sha256": None,
            "sealed_receipt_sha256": None,
            **CANDIDATE_ISOLATION_FIELDS,
        }
        _write_json_atomic(self.state_path, self.payload, exclusive=True)

    @classmethod
    def load(cls, state_path: str | Path) -> "Seed42GateController":
        path = Path(state_path).expanduser().resolve()
        payload = _read_object(path, "seed-42 gate state")
        if (
            payload.get("schema_version") != SCHEMA_VERSION
            or payload.get("execution_version") != EXECUTION_VERSION
            or payload.get("artifact_type") != "stage2_seed42_gate_state"
            or payload.get("state")
            not in {
                "initial",
                "seed42_trained",
                "development_passed",
                "checkpoint_frozen",
                "sealed_consumed_once",
                "terminal_pass",
                "terminal_fail",
            }
            or not is_sha256(payload.get("frozen_config_sha256"))
            or not isinstance(payload.get("history"), list)
            or not has_candidate_isolation_fields(payload)
        ):
            raise ValueError("seed-42 gate state is invalid")
        instance = cls.__new__(cls)
        instance.state_path = path
        instance.payload = payload
        return instance

    @property
    def state(self) -> str:
        return str(self.payload["state"])

    def _require(self, expected: str) -> None:
        if self.state.startswith("terminal"):
            raise RuntimeError("seed-42 gate protocol is terminal")
        if self.state != expected:
            raise RuntimeError(
                f"seed-42 gate requires {expected}, current state is {self.state}"
            )

    def _transition(self, state: str, evidence: Mapping[str, str]) -> None:
        self.payload["state"] = state
        self.payload["history"].append({"state": state, "evidence": dict(evidence)})
        _write_json_atomic(self.state_path, self.payload, exclusive=False)

    def record_seed42_trained(self, training_manifest_path: str | Path) -> None:
        self._require("initial")
        path = Path(training_manifest_path).expanduser().resolve()
        payload = _read_object(path, "seed-42 training manifest")
        if payload.get("status") != "complete":
            raise ValueError("seed-42 training manifest is incomplete")
        self._transition(
            "seed42_trained",
            {"training_manifest_sha256": sha256_file(path)},
        )

    def record_development(
        self,
        selection_manifest_path: str | Path,
        development_report_path: str | Path,
    ) -> None:
        self._require("seed42_trained")
        selection_path = Path(selection_manifest_path).expanduser().resolve()
        report_path = Path(development_report_path).expanduser().resolve()
        selection = _read_object(selection_path, "seed-42 selection manifest")
        report = _read_object(report_path, "seed-42 development report")
        checkpoint_sha = selection.get("selected_checkpoint_manifest_sha256")
        if (
            selection.get("artifact_type") != "stage2_seed42_checkpoint_selection"
            or selection.get("status") != "selected"
            or selection.get("seed") != 42
            or not has_candidate_isolation_fields(selection)
            or not is_sha256(checkpoint_sha)
            or report.get("checkpoint_manifest_sha256") != checkpoint_sha
        ):
            raise ValueError("development report does not bind the selected checkpoint")
        result = evaluate_development_gate(report)
        evidence = {
            "selection_manifest_sha256": sha256_file(selection_path),
            "development_report_sha256": sha256_file(report_path),
        }
        if result["status"] != "pass":
            self._transition("terminal_fail", evidence)
            return
        self.payload["selected_checkpoint_manifest_sha256"] = checkpoint_sha
        self._transition("development_passed", evidence)

    def freeze_checkpoint(
        self,
        checkpoint_manifest_path: str | Path,
        graph_use_report_path: str | Path,
    ) -> None:
        self._require("development_passed")
        checkpoint_path = Path(checkpoint_manifest_path).expanduser().resolve()
        graph_path = Path(graph_use_report_path).expanduser().resolve()
        checkpoint_sha = sha256_file(checkpoint_path)
        graph = _read_object(graph_path, "seed-42 graph-use report")
        if (
            checkpoint_sha != self.payload["selected_checkpoint_manifest_sha256"]
            or graph.get("checkpoint_manifest_sha256") != checkpoint_sha
        ):
            raise ValueError("graph-use report does not bind the selected checkpoint")
        result = evaluate_graph_use_gate(graph)
        evidence = {
            "checkpoint_manifest_sha256": checkpoint_sha,
            "graph_use_report_sha256": sha256_file(graph_path),
        }
        if result["status"] != "pass":
            self._transition("terminal_fail", evidence)
            return
        self._transition("checkpoint_frozen", evidence)

    def claim_sealed_once(
        self,
        authorization_manifest_path: str | Path,
        receipt_path: str | Path,
    ) -> None:
        self._require("checkpoint_frozen")
        authorization_path = Path(authorization_manifest_path).expanduser().resolve()
        authorization = _read_object(
            authorization_path, "seed-42 sealed authorization"
        )
        checkpoint_sha = self.payload["selected_checkpoint_manifest_sha256"]
        if (
            authorization.get("schema_version") != SCHEMA_VERSION
            or authorization.get("execution_version") != EXECUTION_VERSION
            or authorization.get("artifact_type")
            != "stage2_seed42_sealed_authorization"
            or authorization.get("status") != "approved"
            or authorization.get("checkpoint_manifest_sha256") != checkpoint_sha
            or authorization.get("frozen_config_sha256")
            != self.payload["frozen_config_sha256"]
        ):
            raise ValueError("sealed authorization does not bind frozen Stage 2 state")
        receipt = Path(receipt_path).expanduser().resolve()
        receipt.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": SCHEMA_VERSION,
            "execution_version": EXECUTION_VERSION,
            "artifact_type": "stage2_seed42_sealed_receipt",
            "status": "consumed_once",
            "checkpoint_manifest_sha256": checkpoint_sha,
            "frozen_config_sha256": self.payload["frozen_config_sha256"],
            "authorization_manifest_sha256": sha256_file(authorization_path),
            **CANDIDATE_ISOLATION_FIELDS,
            "sealed_data_accessed": True,
        }
        descriptor = os.open(
            receipt,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL,
            0o600,
        )
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, indent=2, sort_keys=True)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
        except Exception:
            receipt.unlink(missing_ok=True)
            raise
        self.payload["sealed_receipt_sha256"] = sha256_file(receipt)
        self._transition(
            "sealed_consumed_once",
            {
                "sealed_receipt_sha256": self.payload["sealed_receipt_sha256"],
                "authorization_manifest_sha256": sha256_file(authorization_path),
            },
        )

    def record_sealed_result(self, sealed_report_path: str | Path) -> None:
        self._require("sealed_consumed_once")
        report_path = Path(sealed_report_path).expanduser().resolve()
        report = _read_object(report_path, "seed-42 sealed gate report")
        if (
            report.get("schema_version") != SCHEMA_VERSION
            or report.get("execution_version") != EXECUTION_VERSION
            or report.get("artifact_type") != "stage2_seed42_sealed_gate_report"
            or report.get("status") not in {"pass", "fail"}
            or report.get("seed") != 42
            or report.get("checkpoint_manifest_sha256")
            != self.payload["selected_checkpoint_manifest_sha256"]
            or report.get("sealed_receipt_sha256")
            != self.payload["sealed_receipt_sha256"]
            or not has_candidate_isolation_fields(report)
            or report.get("sealed_data_accessed") is not True
        ):
            raise ValueError("sealed report does not bind the consumed frozen state")
        passed = report.get("status") == "pass" and all(
            report.get(field) is True
            for field in (
                "capability_pass",
                "graph_use_pass",
                "integrity_pass",
                "provenance_pass",
            )
        )
        self._transition(
            "terminal_pass" if passed else "terminal_fail",
            {"sealed_report_sha256": sha256_file(report_path)},
        )
