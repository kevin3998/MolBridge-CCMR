from __future__ import annotations

import hashlib
import json
import math
import multiprocessing
import os
import platform
import resource
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
from torch import Tensor

from .config import load_config
from .graph_encoder import sha256_file
from .stage1b_provenance import build_versions, source_git_commit
from .stage1b_v2_gates import (
    bootstrap_scaffold_statistic,
    bootstrap_scaffold_statistic_reference,
)
from .stage1b_v2_optimized_data import Stage1BV2OptimizedShardDataset


BOOTSTRAP_SEED = 20260715
CONFIDENCE_LEVEL = 0.95
FORMAL_MOLECULE_COUNT = 19_957
FORMAL_SCAFFOLD_COUNT = 8_653
MAX_RESULT_ERROR = 1e-12
MINIMUM_SPEEDUP = 20.0
MAX_MEAN_SECONDS = 120.0
MAX_QUANTILE_SECONDS = 300.0
MAX_MEDIAN_SECONDS = 300.0
MAX_PEAK_RSS_BYTES = 8 * 1024**3


def build_calibration_bootstrap_layouts(
    records: Sequence[Mapping[str, Any]],
) -> dict[str, tuple[str, ...]]:
    molecule_scaffolds = []
    deletion_scaffolds = []
    for record in records:
        scaffold = str(record["scaffold"])
        target_count = int(record["static_target_base_window"])
        if target_count < 0:
            raise ValueError("calibration target windows must be nonnegative")
        molecule_scaffolds.append(scaffold)
        deletion_scaffolds.extend([scaffold] * target_count)
    if not molecule_scaffolds:
        raise ValueError("calibration layout must be nonempty")
    return {
        "molecule": tuple(molecule_scaffolds),
        "deletion": tuple(deletion_scaffolds),
    }


def deterministic_synthetic_values(count: int) -> Tensor:
    if count <= 0:
        raise ValueError("synthetic value count must be positive")
    indices = torch.arange(count, dtype=torch.float64)
    return torch.remainder(indices * 48_271.0, 104_729.0) / 104_729.0


def _peak_rss_bytes() -> int:
    peak = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return peak if sys.platform == "darwin" else peak * 1024


def run_bootstrap_case(
    values: Tensor,
    scaffold_ids: Sequence[str],
    *,
    statistic: str,
    quantile: float | None,
    draws: int,
    implementation: str,
) -> dict[str, Any]:
    implementations = {
        "reference": bootstrap_scaffold_statistic_reference,
        "optimized": bootstrap_scaffold_statistic,
    }
    try:
        bootstrap = implementations[implementation]
    except KeyError as error:
        raise ValueError(f"unsupported bootstrap implementation: {implementation}") from error
    started = time.perf_counter()
    result = bootstrap(
        values,
        scaffold_ids,
        statistic=statistic,
        quantile=quantile,
        draws=draws,
        seed=BOOTSTRAP_SEED,
        confidence_level=CONFIDENCE_LEVEL,
    )
    elapsed = time.perf_counter() - started
    result_values = (
        result["estimate"],
        result["lower_one_sided"],
        result["upper_one_sided"],
    )
    return {
        "implementation": implementation,
        "draws": draws,
        "elapsed_seconds": elapsed,
        "peak_rss_bytes": _peak_rss_bytes(),
        "finite": all(math.isfinite(value) for value in result_values),
        "result": result,
    }


def _bootstrap_case_worker(
    connection,
    scaffold_ids: tuple[str, ...],
    statistic: str,
    quantile: float | None,
    draws: int,
    implementation: str,
) -> None:
    try:
        result = run_bootstrap_case(
            deterministic_synthetic_values(len(scaffold_ids)),
            scaffold_ids,
            statistic=statistic,
            quantile=quantile,
            draws=draws,
            implementation=implementation,
        )
        result["worker_pid"] = os.getpid()
        connection.send({"status": "ok", "result": result})
    except Exception:
        connection.send({"status": "error", "traceback": traceback.format_exc()})
    finally:
        connection.close()


def run_isolated_bootstrap_case(
    scaffold_ids: Sequence[str],
    *,
    statistic: str,
    quantile: float | None,
    draws: int,
    implementation: str,
) -> dict[str, Any]:
    context = multiprocessing.get_context("spawn")
    receiver, sender = context.Pipe(duplex=False)
    process = context.Process(
        target=_bootstrap_case_worker,
        args=(
            sender,
            tuple(scaffold_ids),
            statistic,
            quantile,
            draws,
            implementation,
        ),
    )
    process.start()
    sender.close()
    try:
        message = receiver.recv()
    except EOFError as error:
        process.join()
        raise RuntimeError(
            f"bootstrap benchmark worker exited without a result: {process.exitcode}"
        ) from error
    finally:
        receiver.close()
    process.join()
    if process.exitcode != 0:
        raise RuntimeError(
            f"bootstrap benchmark worker failed with exit code {process.exitcode}"
        )
    if message["status"] != "ok":
        raise RuntimeError(message["traceback"])
    return message["result"]


def assess_bootstrap_benchmark(
    cases: Mapping[str, Mapping[str, Any]],
    *,
    molecule_count: int,
    scaffold_count: int,
) -> dict[str, Any]:
    expected_cases = {"mean", "quantile_p99_9", "deletion_median"}
    if set(cases) != expected_cases:
        raise ValueError("bootstrap benchmark requires all three locked cases")

    speedups = {
        name: float(case["reference_reduced"]["elapsed_seconds"])
        / float(case["optimized_reduced"]["elapsed_seconds"])
        for name, case in cases.items()
    }
    full_runtimes = {
        name: float(case["optimized_full"]["elapsed_seconds"])
        for name, case in cases.items()
    }
    runtime_limits = {
        "mean": MAX_MEAN_SECONDS,
        "quantile_p99_9": MAX_QUANTILE_SECONDS,
        "deletion_median": MAX_MEDIAN_SECONDS,
    }
    peak_rss = max(
        int(case["optimized_full"]["peak_rss_bytes"])
        for case in cases.values()
    )
    maximum_error = max(
        float(case["maximum_result_absolute_error"])
        for case in cases.values()
    )
    all_finite = all(
        bool(case["optimized_full"]["finite"])
        for case in cases.values()
    )
    gates = {
        "formal_layout": {
            "molecule_count": molecule_count,
            "expected_molecule_count": FORMAL_MOLECULE_COUNT,
            "scaffold_count": scaffold_count,
            "expected_scaffold_count": FORMAL_SCAFFOLD_COUNT,
            "pass": (
                molecule_count == FORMAL_MOLECULE_COUNT
                and scaffold_count == FORMAL_SCAFFOLD_COUNT
            ),
        },
        "minimum_speedup": {
            "values": speedups,
            "threshold": MINIMUM_SPEEDUP,
            "pass": min(speedups.values()) >= MINIMUM_SPEEDUP,
        },
        "full_runtime": {
            "values_seconds": full_runtimes,
            "limits_seconds": runtime_limits,
            "pass": all(
                full_runtimes[name] <= runtime_limits[name]
                for name in expected_cases
            ),
        },
        "peak_rss": {
            "value_bytes": peak_rss,
            "threshold_bytes": MAX_PEAK_RSS_BYTES,
            "pass": peak_rss <= MAX_PEAK_RSS_BYTES,
        },
        "numerical_equivalence": {
            "maximum_absolute_error": maximum_error,
            "threshold": MAX_RESULT_ERROR,
            "pass": maximum_error <= MAX_RESULT_ERROR,
        },
        "finite_results": {
            "pass": all_finite,
        },
    }
    return {
        "gates": gates,
        "status": "pass" if all(gate["pass"] for gate in gates.values()) else "fail",
    }


def build_bootstrap_benchmark_report(
    cases: Mapping[str, Mapping[str, Any]],
    *,
    molecule_count: int,
    scaffold_count: int,
    deletion_observation_count: int,
    reference_draws: int,
    full_draws: int,
    provenance: Mapping[str, Any],
) -> dict[str, Any]:
    assessment = assess_bootstrap_benchmark(
        cases,
        molecule_count=molecule_count,
        scaffold_count=scaffold_count,
    )
    return {
        "schema_version": 1,
        "stage": "route_b_stage1b_v2_bootstrap_optimization_validation",
        "dataset_role": "development_calibration_layout_only",
        "bootstrap_unit": "scaffold",
        "bootstrap_seed": BOOTSTRAP_SEED,
        "confidence_level": CONFIDENCE_LEVEL,
        "quantile_interpolation": "linear",
        "reference_draws": reference_draws,
        "full_draws": full_draws,
        "molecule_count": molecule_count,
        "scaffold_count": scaffold_count,
        "deletion_observation_count": deletion_observation_count,
        "cases": dict(cases),
        "gates": assessment["gates"],
        "candidate_library_accessed": False,
        "sealed_data_accessed": False,
        "formal_evaluation_workflow_modified": False,
        "provenance": dict(provenance),
        "status": assessment["status"],
    }


def _maximum_result_error(reference: Mapping[str, Any], optimized: Mapping[str, Any]) -> float:
    fields = ("estimate", "lower_one_sided", "upper_one_sided")
    return max(
        abs(float(reference["result"][field]) - float(optimized["result"][field]))
        for field in fields
    )


def _run_locked_cases(
    layouts: Mapping[str, tuple[str, ...]],
    *,
    reference_draws: int,
    full_draws: int,
) -> dict[str, dict[str, Any]]:
    specifications = {
        "mean": (layouts["molecule"], "mean", None),
        "quantile_p99_9": (layouts["molecule"], "quantile", 0.999),
        "deletion_median": (layouts["deletion"], "median", None),
    }
    cases = {}
    for name, (scaffolds, statistic, quantile) in specifications.items():
        print(
            f"benchmarking {name}: reference {reference_draws} draws",
            file=sys.stderr,
            flush=True,
        )
        reference = run_isolated_bootstrap_case(
            scaffolds,
            statistic=statistic,
            quantile=quantile,
            draws=reference_draws,
            implementation="reference",
        )
        print(
            f"benchmarking {name}: optimized {reference_draws} draws",
            file=sys.stderr,
            flush=True,
        )
        optimized_reduced = run_isolated_bootstrap_case(
            scaffolds,
            statistic=statistic,
            quantile=quantile,
            draws=reference_draws,
            implementation="optimized",
        )
        print(f"benchmarking {name}: optimized {full_draws} draws", file=sys.stderr, flush=True)
        optimized_full = run_isolated_bootstrap_case(
            scaffolds,
            statistic=statistic,
            quantile=quantile,
            draws=full_draws,
            implementation="optimized",
        )
        cases[name] = {
            "statistic": statistic,
            "quantile": quantile,
            "observation_count": len(scaffolds),
            "reference_reduced": reference,
            "optimized_reduced": optimized_reduced,
            "optimized_full": optimized_full,
            "maximum_result_absolute_error": _maximum_result_error(
                reference,
                optimized_reduced,
            ),
        }
    return cases


def _canonical_config_sha256(config: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        config,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def run_bootstrap_optimization_validation(
    *,
    config_path: str | Path,
    output_path: str | Path,
    reference_draws: int = 100,
    full_draws: int = 10_000,
) -> dict[str, Any]:
    if reference_draws <= 0 or full_draws <= 0:
        raise ValueError("benchmark draw counts must be positive")
    config = load_config(config_path)
    dataset = Stage1BV2OptimizedShardDataset(
        config["data"]["processed_root"],
        split=config["data"]["calibration_split"],
    )
    layouts = build_calibration_bootstrap_layouts(dataset)
    molecule_scaffolds = layouts["molecule"]
    cases = _run_locked_cases(
        layouts,
        reference_draws=reference_draws,
        full_draws=full_draws,
    )
    manifest_path = dataset.root / "manifest.json"
    provenance = {
        "source_git_commit": source_git_commit(),
        "config_sha256": _canonical_config_sha256(config),
        "data_manifest_path": str(manifest_path),
        "data_manifest_sha256": sha256_file(manifest_path),
        "environment": {
            **build_versions(),
            "platform": platform.platform(),
        },
    }
    report = build_bootstrap_benchmark_report(
        cases,
        molecule_count=len(molecule_scaffolds),
        scaffold_count=len(dict.fromkeys(molecule_scaffolds)),
        deletion_observation_count=len(layouts["deletion"]),
        reference_draws=reference_draws,
        full_draws=full_draws,
        provenance=provenance,
    )
    destination = Path(output_path).expanduser().resolve()
    if destination.exists():
        raise FileExistsError(f"bootstrap validation report already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(
        json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, destination)
    return report
