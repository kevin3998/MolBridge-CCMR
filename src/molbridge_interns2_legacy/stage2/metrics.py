"""Deterministic Stage 2 QA, caption, and preference metrics."""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
from sklearn.metrics import roc_auc_score


def binary_balanced_accuracy(
    truth: Sequence[bool],
    predicted: Sequence[bool | None],
) -> float:
    if len(truth) != len(predicted) or not truth:
        raise ValueError("binary metric inputs must be equal and non-empty")
    recalls = []
    for label in (True, False):
        indices = [index for index, value in enumerate(truth) if value is label]
        if not indices:
            raise ValueError("balanced accuracy requires both binary classes")
        recalls.append(
            sum(predicted[index] is label for index in indices) / len(indices)
        )
    return float(np.mean(recalls))


def count_exact_accuracy(
    truth: Sequence[int],
    predicted: Sequence[int | None],
) -> float:
    if len(truth) != len(predicted) or not truth:
        raise ValueError("count metric inputs must be equal and non-empty")
    return sum(expected == actual for expected, actual in zip(truth, predicted)) / len(
        truth
    )


def local_macro_f1(
    truth: Sequence[bool],
    predicted: Sequence[bool | None],
) -> float:
    if len(truth) != len(predicted) or not truth:
        raise ValueError("local metric inputs must be equal and non-empty")
    forced = [
        (not expected) if actual is None else actual
        for expected, actual in zip(truth, predicted)
    ]
    scores = []
    for label in (True, False):
        true_positive = sum(
            expected is label and actual is label
            for expected, actual in zip(truth, forced)
        )
        false_positive = sum(
            expected is not label and actual is label
            for expected, actual in zip(truth, forced)
        )
        false_negative = sum(
            expected is label and actual is not label
            for expected, actual in zip(truth, forced)
        )
        denominator = 2 * true_positive + false_positive + false_negative
        scores.append(0.0 if denominator == 0 else 2 * true_positive / denominator)
    return float(np.mean(scores))


def descriptor_macro_nmae(
    truth: Mapping[str, Sequence[float]],
    predicted: Mapping[str, Sequence[float | None]],
    training_standard_deviations: Mapping[str, float],
) -> float:
    if (
        set(truth) != set(predicted)
        or set(truth) != set(training_standard_deviations)
    ):
        raise ValueError("descriptor metric registries must match")
    scores = []
    for descriptor in sorted(truth):
        expected = truth[descriptor]
        actual = predicted[descriptor]
        scale = training_standard_deviations[descriptor]
        if len(expected) != len(actual) or not expected or scale <= 0:
            raise ValueError("descriptor metric inputs or training standard deviation are invalid")
        normalized_errors = [
            1.0 if estimate is None else abs(value - estimate) / scale
            for value, estimate in zip(expected, actual)
        ]
        scores.append(float(np.mean(normalized_errors)))
    return float(np.mean(scores))


def caption_fact_metrics(
    truth: Sequence[set[str]],
    predicted: Sequence[set[str] | None],
) -> dict[str, float]:
    if len(truth) != len(predicted) or not truth:
        raise ValueError("caption metric inputs must be equal and non-empty")
    precision = []
    recall = []
    false_rate = []
    for expected, actual in zip(truth, predicted):
        if actual is None:
            precision.append(0.0)
            recall.append(0.0)
            false_rate.append(1.0)
            continue
        true_positive = len(expected & actual)
        false_positive = len(actual - expected)
        precision.append(true_positive / len(actual) if actual else 0.0)
        recall.append(true_positive / len(expected) if expected else 1.0)
        false_rate.append(float(false_positive > 0))
    return {
        "fact_precision": float(np.mean(precision)),
        "fact_recall": float(np.mean(recall)),
        "false_fact_rate": float(np.mean(false_rate)),
    }


def preference_metrics(
    *,
    correct_is_first: Sequence[bool],
    paired_margins: Sequence[float],
) -> dict[str, float]:
    if len(correct_is_first) != len(paired_margins) or not correct_is_first:
        raise ValueError("preference metric inputs must be equal and non-empty")
    labels = np.asarray(correct_is_first, dtype=np.int64)
    margins = np.asarray(paired_margins, dtype=np.float64)
    if not np.isfinite(margins).all() or len(np.unique(labels)) != 2:
        raise ValueError("preference AUROC requires finite scores and both labels")
    predictions = margins > 0
    correct_minus_corrupted = np.where(labels == 1, margins, -margins)
    return {
        "accuracy": float(np.mean(predictions == labels)),
        "auroc": float(roc_auc_score(labels, margins)),
        "mean_paired_margin": float(np.mean(correct_minus_corrupted)),
    }
