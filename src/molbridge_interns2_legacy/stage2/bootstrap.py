"""Complete-scaffold block bootstrap for formal Stage 2 intervals."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

from .schemas import BOOTSTRAP_SEED


@dataclass(frozen=True)
class BootstrapResult:
    point_estimate: float
    one_sided_lower_95: float
    one_sided_upper_95: float
    draws: int
    seed: int
    unit_count: int
    quantile_interpolation: str = "linear"


def scaffold_metric_bootstrap(
    *,
    record_count: int,
    scaffold_hashes: Sequence[str],
    metric: Callable[[list[int]], float],
    draws: int = 10_000,
    seed: int = BOOTSTRAP_SEED,
) -> BootstrapResult:
    """Recompute an arbitrary metric after sampling complete scaffold blocks."""

    if record_count <= 0 or len(scaffold_hashes) != record_count or draws <= 0:
        raise ValueError("metric bootstrap inputs are inconsistent")
    blocks: dict[str, list[int]] = {}
    for index, scaffold in enumerate(scaffold_hashes):
        if not isinstance(scaffold, str) or not scaffold:
            raise ValueError("metric bootstrap requires scaffold identities")
        blocks.setdefault(scaffold, []).append(index)
    ordered = [blocks[key] for key in sorted(blocks)]
    all_indices = list(range(record_count))
    point = float(metric(all_indices))
    if not np.isfinite(point):
        raise ValueError("metric bootstrap point estimate is non-finite")
    rng = np.random.default_rng(seed)
    estimates = []
    attempts = 0
    maximum_attempts = max(draws * 100, 1000)
    while len(estimates) < draws and attempts < maximum_attempts:
        attempts += 1
        selected = rng.integers(0, len(ordered), size=len(ordered))
        indices = [index for block in selected for index in ordered[int(block)]]
        try:
            estimate = float(metric(indices))
        except ValueError:
            continue
        if np.isfinite(estimate):
            estimates.append(estimate)
    if len(estimates) != draws:
        raise ValueError("metric bootstrap could not produce enough valid draws")
    values = np.asarray(estimates, dtype=np.float64)
    return BootstrapResult(
        point_estimate=point,
        one_sided_lower_95=float(np.quantile(values, 0.05, method="linear")),
        one_sided_upper_95=float(np.quantile(values, 0.95, method="linear")),
        draws=draws,
        seed=seed,
        unit_count=len(ordered),
    )


def scaffold_block_bootstrap(
    values: Sequence[float],
    scaffold_hashes: Sequence[str],
    *,
    draws: int = 10_000,
    seed: int = BOOTSTRAP_SEED,
) -> BootstrapResult:
    if len(values) != len(scaffold_hashes) or not values or draws <= 0:
        raise ValueError("bootstrap inputs must be equal, non-empty, and draws positive")
    blocks: dict[str, list[float]] = {}
    for value, scaffold in zip(values, scaffold_hashes):
        if not np.isfinite(value) or not scaffold:
            raise ValueError("bootstrap values must be finite with scaffold identities")
        blocks.setdefault(scaffold, []).append(float(value))
    ordered = [np.asarray(blocks[key], dtype=np.float64) for key in sorted(blocks)]
    rng = np.random.default_rng(seed)
    estimates = np.empty(draws, dtype=np.float64)
    for draw in range(draws):
        indices = rng.integers(0, len(ordered), size=len(ordered))
        sample = np.concatenate([ordered[index] for index in indices])
        estimates[draw] = sample.mean()
    lower = np.quantile(estimates, 0.05, method="linear")
    upper = np.quantile(estimates, 0.95, method="linear")
    return BootstrapResult(
        point_estimate=float(np.mean(values)),
        one_sided_lower_95=float(lower),
        one_sided_upper_95=float(upper),
        draws=draws,
        seed=seed,
        unit_count=len(ordered),
    )


def paired_scaffold_block_bootstrap(
    baseline: Sequence[float],
    treatment: Sequence[float],
    scaffold_hashes: Sequence[str],
    *,
    draws: int = 10_000,
    seed: int = BOOTSTRAP_SEED,
) -> BootstrapResult:
    if len(baseline) != len(treatment):
        raise ValueError("paired bootstrap inputs must have equal length")
    differences = []
    for before, after in zip(baseline, treatment):
        if not np.isfinite(before) or not np.isfinite(after):
            raise ValueError("paired bootstrap values must be finite")
        differences.append(float(after) - float(before))
    return scaffold_block_bootstrap(
        differences,
        scaffold_hashes,
        draws=draws,
        seed=seed,
    )
