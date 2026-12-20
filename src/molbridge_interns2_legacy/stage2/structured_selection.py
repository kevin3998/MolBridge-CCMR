"""Training-pool-only scaffold selection and mechanical mixer choice."""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import tempfile
from collections import defaultdict
from dataclasses import dataclass
from typing import Mapping, Sequence

from .hashing import canonical_json_sha256, is_sha256, sha256_file
from .provenance import CANDIDATE_ISOLATION_FIELDS, has_candidate_isolation_fields
from .schemas import STRUCTURED_FACTS_EXECUTION_VERSION, STRUCTURED_FACTS_SCHEMA_VERSION
from .structured_facts import MIXER_PARAMETER_COUNTS
from .structured_facts import validate_structured_artifact_identity

LEGACY_MIXER_SCHEMA_VERSION = 6
LEGACY_MIXER_EXECUTION_VERSION = (
    "route_b_stage2_seed42_adapter_only_structured_facts_output_contract_v2"
)

@dataclass(frozen=True)
class InternalScaffoldSelection:
    validation: tuple[dict[str, str], ...]
    fitting_pool: tuple[dict[str, str], ...]
    validation_scaffold_hashes: frozenset[str]


def _identity_record(raw: Mapping[str, str]) -> dict[str, str]:
    record = {
        "molecule_hash": raw.get("molecule_hash", ""),
        "scaffold_hash": raw.get("scaffold_hash", ""),
    }
    if not is_sha256(record["molecule_hash"]) or not is_sha256(
        record["scaffold_hash"]
    ):
        raise ValueError("internal selection record is not hash-only")
    return record


def _domain_key(domain: str, value: str) -> str:
    return hashlib.sha256(f"{domain}\0{value}".encode()).hexdigest()


def select_internal_scaffold_validation(
    records: Sequence[Mapping[str, str]],
    *,
    expected_count: int = 20_000,
    forbidden_scaffold_hashes: set[str] | frozenset[str] = frozenset(),
) -> InternalScaffoldSelection:
    if expected_count <= 0 or any(
        not is_sha256(value) for value in forbidden_scaffold_hashes
    ):
        raise ValueError("internal validation selection inputs are invalid")
    normalized = tuple(_identity_record(record) for record in records)
    identities = [record["molecule_hash"] for record in normalized]
    if len(set(identities)) != len(identities):
        raise ValueError("internal selection contains duplicate molecules")
    if any(
        record["scaffold_hash"] in forbidden_scaffold_hashes
        for record in normalized
    ):
        raise ValueError("internal training pool contains a forbidden scaffold")
    groups: dict[str, list[dict[str, str]]] = defaultdict(list)
    for record in normalized:
        groups[record["scaffold_hash"]].append(record)
    ordered_groups = sorted(
        groups.items(),
        key=lambda item: _domain_key("v6-internal-validation", item[0]),
    )
    selected_scaffolds: set[str] = set()
    remaining = expected_count
    for scaffold, group in ordered_groups:
        if len(group) <= remaining:
            selected_scaffolds.add(scaffold)
            remaining -= len(group)
        if remaining == 0:
            break
    if remaining != 0:
        raise ValueError("exact internal validation count is impossible without splitting scaffolds")
    validation = tuple(
        sorted(
            (
                record
                for record in normalized
                if record["scaffold_hash"] in selected_scaffolds
            ),
            key=lambda record: (
                _domain_key("v6-internal-validation", record["scaffold_hash"]),
                record["molecule_hash"],
            ),
        )
    )
    fitting = tuple(
        sorted(
            (
                record
                for record in normalized
                if record["scaffold_hash"] not in selected_scaffolds
            ),
            key=lambda record: record["molecule_hash"],
        )
    )
    if len(validation) != expected_count:
        raise RuntimeError("internal validation count drifted after selection")
    return InternalScaffoldSelection(
        validation=validation,
        fitting_pool=fitting,
        validation_scaffold_hashes=frozenset(selected_scaffolds),
    )


def _write_identity_payload(root, label: str, records: Sequence[Mapping]) -> dict:
    from pathlib import Path

    temporary = Path(root) / f".{label}.tmp"
    temporary.write_text(
        json.dumps(list(records), sort_keys=True, separators=(",", ":")),
        encoding="utf-8",
    )
    digest = sha256_file(temporary)
    destination = Path(root) / f"sha256-{digest}-{label}.json"
    temporary.replace(destination)
    return {
        "path": destination.name,
        "sha256": digest,
        "size_bytes": destination.stat().st_size,
        "record_count": len(records),
    }


def publish_internal_scaffold_selection(
    output_dir,
    records: Sequence[Mapping[str, str]],
    *,
    source_training_pool_manifest_sha256: str,
    expected_count: int = 20_000,
    forbidden_scaffold_hashes: set[str] | frozenset[str] = frozenset(),
    formal: bool = True,
) -> dict:
    from pathlib import Path

    if not is_sha256(source_training_pool_manifest_sha256):
        raise ValueError("internal selection source manifest SHA256 is invalid")
    if formal and (len(records) != 160_000 or expected_count != 20_000):
        raise ValueError("formal internal selection requires 160k/20k records")
    selection = select_internal_scaffold_validation(
        records,
        expected_count=expected_count,
        forbidden_scaffold_hashes=forbidden_scaffold_hashes,
    )
    output = Path(output_dir).expanduser().resolve()
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}.", dir=output.parent))
    try:
        validation_file = _write_identity_payload(
            staging, "internal-validation", selection.validation
        )
        fitting_file = _write_identity_payload(
            staging, "fitting-pool", selection.fitting_pool
        )
        manifest = {
            "schema_version": STRUCTURED_FACTS_SCHEMA_VERSION,
            "execution_version": STRUCTURED_FACTS_EXECUTION_VERSION,
            "artifact_type": "stage2_structured_internal_scaffold_selection",
            "status": "pass",
            "formal": formal,
            "model_selection_only": True,
            "algorithm": "sha256_complete_scaffold_greedy_skip_oversized_v1",
            "validation_count": len(selection.validation),
            "fitting_pool_count": len(selection.fitting_pool),
            "validation_scaffold_count": len(selection.validation_scaffold_hashes),
            "validation_identity_sha256": canonical_json_sha256(selection.validation),
            "fitting_identity_sha256": canonical_json_sha256(selection.fitting_pool),
            "source_training_pool_manifest_sha256": source_training_pool_manifest_sha256,
            "validation_file": validation_file,
            "fitting_file": fitting_file,
            **CANDIDATE_ISOLATION_FIELDS,
            "sealed_data_accessed": False,
        }
        (staging / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        staging.replace(output)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return manifest


def _load_identity_payload(root, descriptor: Mapping) -> tuple[dict[str, str], ...]:
    from pathlib import Path

    relative = descriptor.get("path")
    path = (Path(root) / relative).resolve() if isinstance(relative, str) else Path(root)
    if (
        not isinstance(relative, str)
        or not path.is_relative_to(Path(root))
        or not path.is_file()
        or path.stat().st_size != descriptor.get("size_bytes")
        or sha256_file(path) != descriptor.get("sha256")
    ):
        raise ValueError("internal scaffold identity file hash mismatch")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError("internal scaffold identity file is unreadable") from error
    if (
        not isinstance(payload, list)
        or len(payload) != descriptor.get("record_count")
        or any(
            not isinstance(record, dict)
            or set(record) != {"molecule_hash", "scaffold_hash"}
            for record in payload
        )
    ):
        raise ValueError("internal scaffold identity records differ")
    return tuple(payload)


def load_internal_scaffold_selection(path) -> tuple[dict, tuple[dict, ...], tuple[dict, ...]]:
    from pathlib import Path

    source = Path(path).expanduser().resolve()
    try:
        manifest = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError("internal scaffold selection is unreadable") from error
    if (
        not isinstance(manifest, dict)
        or manifest.get("schema_version") != STRUCTURED_FACTS_SCHEMA_VERSION
        or manifest.get("execution_version") != STRUCTURED_FACTS_EXECUTION_VERSION
        or manifest.get("artifact_type")
        != "stage2_structured_internal_scaffold_selection"
        or manifest.get("status") != "pass"
        or manifest.get("model_selection_only") is not True
        or not is_sha256(manifest.get("source_training_pool_manifest_sha256"))
        or not has_candidate_isolation_fields(manifest)
        or manifest.get("sealed_data_accessed") is not False
    ):
        raise ValueError("internal scaffold selection identity is invalid")
    validation = _load_identity_payload(source.parent, manifest.get("validation_file", {}))
    fitting = _load_identity_payload(source.parent, manifest.get("fitting_file", {}))
    if (
        len(validation) != manifest.get("validation_count")
        or len(fitting) != manifest.get("fitting_pool_count")
        or canonical_json_sha256(validation)
        != manifest.get("validation_identity_sha256")
        or canonical_json_sha256(fitting) != manifest.get("fitting_identity_sha256")
        or {record["molecule_hash"] for record in validation}
        & {record["molecule_hash"] for record in fitting}
        or {record["scaffold_hash"] for record in validation}
        & {record["scaffold_hash"] for record in fitting}
    ):
        raise ValueError("internal scaffold selection aggregate differs")
    return manifest, validation, fitting


def select_proxy_fitting_records(
    zinc_records: Sequence[Mapping[str, str]],
    chembl_records: Sequence[Mapping[str, str]],
    *,
    zinc_count: int = 60_000,
    chembl_count: int = 60_000,
) -> tuple[dict[str, str], ...]:
    if zinc_count <= 0 or chembl_count <= 0:
        raise ValueError("proxy fitting counts must be positive")
    sources = {}
    selected = []
    for source_name, raw_records, count in (
        ("zinc", zinc_records, zinc_count),
        ("chembl", chembl_records, chembl_count),
    ):
        normalized = tuple(_identity_record(record) for record in raw_records)
        identities = [record["molecule_hash"] for record in normalized]
        if len(set(identities)) != len(identities) or len(normalized) < count:
            raise ValueError("proxy fitting source is duplicate or undersized")
        ranked = sorted(
            normalized,
            key=lambda record: _domain_key(
                f"v6-proxy-fit:{source_name}", record["molecule_hash"]
            ),
        )[:count]
        for record in ranked:
            identity = record["molecule_hash"]
            if identity in sources:
                raise ValueError("proxy fitting sources overlap by molecule")
            sources[identity] = source_name
            selected.append({**record, "source": source_name})
    return tuple(
        sorted(
            selected,
            key=lambda record: _domain_key(
                "v6-proxy-fit-order", record["molecule_hash"]
            ),
        )
    )


_LOWER_NON_DEGRADATION = {
    "binary_balanced_accuracy": -0.01,
    "local_macro_f1": -0.01,
    "caption_fact_precision": -0.01,
    "caption_fact_recall": -0.01,
    "preference_accuracy": -0.02,
    "preference_auroc": -0.01,
}


def _integrity_eligible(candidate: Mapping) -> bool:
    integrity = candidate.get("integrity")
    metrics = candidate.get("metrics")
    if not isinstance(integrity, Mapping) or not isinstance(metrics, Mapping):
        return False
    return bool(
        candidate.get("status") == "pass"
        and integrity.get("sample_coverage") == 1.0
        and integrity.get("sealed_data_accessed") is False
        and integrity.get("candidate_library_accessed") is False
        and all(
            integrity.get(field) == 0
            for field in (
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
        )
        and integrity.get("deterministic_generation") is True
        and integrity.get("deterministic_parser") is True
        and isinstance(metrics.get("unparseable_upper_95"), (int, float))
        and float(metrics["unparseable_upper_95"]) <= 0.01
    )


def _validate_candidate(candidate: Mapping, depth: int) -> dict:
    normalized = dict(candidate)
    metrics = normalized.get("metrics")
    numeric = normalized.get("numeric_score")
    if (
        normalized.get("schema_version") != LEGACY_MIXER_SCHEMA_VERSION
        or normalized.get("execution_version") != LEGACY_MIXER_EXECUTION_VERSION
        or normalized.get("artifact_type") != "stage2_structured_mixer_proxy_result"
        or normalized.get("mixer_depth") != depth
        or normalized.get("adapter_parameter_count") != MIXER_PARAMETER_COUNTS[depth]
        or not is_sha256(normalized.get("checkpoint_manifest_sha256"))
        or any(
            not is_sha256(normalized.get(field))
            for field in (
                "internal_split_manifest_sha256",
                "task_plan_manifest_sha256",
                "cache_manifest_sha256",
            )
        )
        or not isinstance(normalized.get("validation_language_loss"), (int, float))
        or not math.isfinite(float(normalized["validation_language_loss"]))
        or not isinstance(metrics, Mapping)
        or not isinstance(numeric, (int, float))
        or not math.isfinite(float(numeric))
    ):
        raise ValueError("mixer proxy candidate identity is invalid")
    count = metrics.get("count_exact_accuracy")
    descriptor = metrics.get("descriptor_macro_nmae")
    if not isinstance(count, (int, float)) or not isinstance(descriptor, (int, float)):
        raise ValueError("mixer proxy candidate numeric metrics are missing")
    expected_numeric = (float(count) + max(0.0, 1.0 - min(float(descriptor), 1.0))) / 2.0
    if not math.isclose(float(numeric), expected_numeric, abs_tol=1e-12):
        raise ValueError("mixer proxy numeric score is inconsistent")
    comparison = normalized.get("comparison_to_depth0")
    if depth == 0:
        if comparison is not None:
            raise ValueError("depth-zero proxy must not compare against itself")
    else:
        expected_metrics = set(_LOWER_NON_DEGRADATION) | {
            "caption_false_fact_rate",
            "numeric_score",
        }
        if not isinstance(comparison, Mapping) or set(comparison) != expected_metrics:
            raise ValueError("mixer paired scaffold bootstrap metrics are incomplete")
        unit_counts = set()
        for interval in comparison.values():
            if (
                not isinstance(interval, Mapping)
                or interval.get("draws") != 2_000
                or interval.get("seed") != 20_260_716
                or not isinstance(interval.get("unit_count"), int)
                or interval["unit_count"] <= 0
                or interval.get("quantile_interpolation") != "linear"
            ):
                raise ValueError("mixer paired scaffold bootstrap contract drifted")
            unit_counts.add(interval["unit_count"])
        if len(unit_counts) != 1:
            raise ValueError("mixer paired scaffold bootstrap units differ")
    return normalized


def _mixer_eligible(candidate: Mapping, baseline_numeric: float) -> bool:
    if not _integrity_eligible(candidate):
        return False
    comparison = candidate.get("comparison_to_depth0")
    if not isinstance(comparison, Mapping):
        return False
    for metric, threshold in _LOWER_NON_DEGRADATION.items():
        interval = comparison.get(metric)
        if not isinstance(interval, Mapping) or not isinstance(
            interval.get("lower_95"), (int, float)
        ) or float(interval["lower_95"]) < threshold:
            return False
    false_interval = comparison.get("caption_false_fact_rate")
    numeric_interval = comparison.get("numeric_score")
    return bool(
        isinstance(false_interval, Mapping)
        and isinstance(false_interval.get("upper_95"), (int, float))
        and float(false_interval["upper_95"]) <= 0.01
        and float(candidate["numeric_score"]) - baseline_numeric >= 0.02 - 1e-12
        and isinstance(numeric_interval, Mapping)
        and isinstance(numeric_interval.get("lower_95"), (int, float))
        and float(numeric_interval["lower_95"]) > 0.0
    )


def build_mixer_selection(candidates: Sequence[Mapping]) -> dict:
    if len(candidates) != 3:
        raise ValueError("mixer selection requires exactly three candidates")
    by_depth = {candidate.get("mixer_depth"): candidate for candidate in candidates}
    if set(by_depth) != {0, 1, 2}:
        raise ValueError("mixer selection candidate depths are incomplete")
    normalized = {
        depth: _validate_candidate(by_depth[depth], depth) for depth in (0, 1, 2)
    }
    common_fields = (
        "internal_split_manifest_sha256",
        "task_plan_manifest_sha256",
        "cache_manifest_sha256",
    )
    if any(
        normalized[depth][field] != normalized[0][field]
        for depth in (1, 2)
        for field in common_fields
    ):
        raise ValueError("mixer candidates do not share common proxy inputs")
    eligible = {
        depth: _integrity_eligible(normalized[depth]) for depth in (0, 1, 2)
    }
    if not any(eligible.values()):
        raise ValueError("all mixer candidates failed integrity or parse eligibility")
    if not eligible[0]:
        raise ValueError("depth-zero baseline failed integrity or parse eligibility")
    baseline_numeric = float(normalized[0]["numeric_score"])
    qualified = [
        depth
        for depth in (1, 2)
        if _mixer_eligible(normalized[depth], baseline_numeric)
    ]
    if not qualified:
        selected_depth = 0
        reason = "no_mixer_candidate_qualified"
    elif len(qualified) == 1:
        selected_depth = qualified[0]
        reason = "only_eligible_mixer_candidate"
    else:
        first, second = normalized[1], normalized[2]
        difference = float(second["numeric_score"]) - float(first["numeric_score"])
        if math.isclose(difference, 0.0, abs_tol=1e-12):
            selected_depth = min(
                (1, 2),
                key=lambda depth: (
                    float(normalized[depth]["validation_language_loss"]),
                    depth,
                ),
            )
            reason = "numeric_tie_language_loss_then_depth"
        elif abs(difference) < 0.005:
            selected_depth = 1
            reason = "eligible_numeric_tie_prefers_shallower"
        else:
            selected_depth = 2 if difference > 0 else 1
            reason = "highest_eligible_numeric_score"
    selected = normalized[selected_depth]
    return {
        "schema_version": LEGACY_MIXER_SCHEMA_VERSION,
        "execution_version": LEGACY_MIXER_EXECUTION_VERSION,
        "artifact_type": "stage2_structured_mixer_selection",
        "status": "selected",
        "selected_mixer_depth": selected_depth,
        "selected_adapter_parameter_count": MIXER_PARAMETER_COUNTS[selected_depth],
        "selected_checkpoint_manifest_sha256": selected[
            "checkpoint_manifest_sha256"
        ],
        "selection_reason": reason,
        "selection_basis": "numeric_gain_with_paired_non_degradation",
        "manual_override_allowed": False,
        "common_proxy_inputs": {
            field: normalized[0][field] for field in common_fields
        },
        "candidates": [normalized[depth] for depth in (0, 1, 2)],
        **CANDIDATE_ISOLATION_FIELDS,
        "sealed_data_accessed": False,
    }


def publish_mixer_selection(
    output_path: str | os.PathLike[str], candidates: Sequence[Mapping]
) -> dict:
    from pathlib import Path

    output = Path(output_path).expanduser().resolve()
    if output.exists():
        raise FileExistsError(output)
    payload = build_mixer_selection(candidates)
    output.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{output.name}.", dir=output.parent
    )
    temporary_path = Path(temporary)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        if output.exists():
            raise FileExistsError(output)
        temporary_path.replace(output)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise
    return payload


def load_mixer_selection(path: str | os.PathLike[str]) -> dict:
    from pathlib import Path

    source = Path(path).expanduser().resolve()
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError("mixer selection is unreadable") from error
    if not isinstance(payload, dict):
        raise ValueError("mixer selection must contain one object")
    if (
        payload.get("schema_version") != LEGACY_MIXER_SCHEMA_VERSION
        or payload.get("execution_version") != LEGACY_MIXER_EXECUTION_VERSION
        or payload.get("artifact_type") != "stage2_structured_mixer_selection"
    ):
        raise ValueError("legacy mixer selection requires schema 6 identity")
    candidates = payload.get("candidates")
    if not isinstance(candidates, list) or build_mixer_selection(candidates) != payload:
        raise ValueError("mixer selection differs from its mechanical recomputation")
    return payload
