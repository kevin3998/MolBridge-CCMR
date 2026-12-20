"""Frozen public contracts for the Stage 2 targeted-facts v5 activation."""

from __future__ import annotations

import math
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any

import yaml

from .schemas import (
    TARGETED_FACTS_EVALUATION_TEMPLATE_VERSION,
    TARGETED_FACTS_EXECUTION_VERSION,
    TARGETED_FACTS_SCHEMA_VERSION,
    TARGETED_FACTS_TRAIN_TEMPLATE_VERSION,
)


TARGETED_FACTS_READINESS_STATUS = (
    "ready_for_stage2_seed42_adapter_only_targeted_facts"
)
TARGETED_FACTS_TASK_RATIOS = {"caption": 0.1875, "binary": 0.25, "count": 0.25, "local": 0.1875, "preference": 0.125}
ZINC_TRAIN_COUNT = 179_607
CHEMBL_TRAIN_POOL_COUNT = 160_000
CHEMBL_EPOCH_COUNT = 60_000
RECORDS_PER_EPOCH = ZINC_TRAIN_COUNT + CHEMBL_EPOCH_COUNT
OPTIMIZER_STEPS_PER_EPOCH = 1_872
TOTAL_OPTIMIZER_STEPS = 5_616
WARMUP_STEPS = 169

_DECIMAL_PLACES = {
    "molecular_weight": 3,
    "tpsa": 2,
    "mol_log_p": 5,
    "mollogp": 5,
    "fraction_csp3": 6,
}
_INTEGER_DESCRIPTOR_IDS = {
    "h_bond_donor_count",
    "h_bond_acceptor_count",
    "hbd",
    "hba",
}


def _finite_number(value: Any) -> float:
    if isinstance(value, bool):
        raise ValueError("numeric target cannot be boolean")
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError("numeric target is not a number") from error
    if not math.isfinite(number):
        raise ValueError("numeric target must be finite")
    return number


def _integer(value: Any, *, signed: bool) -> int:
    number = _finite_number(value)
    if not number.is_integer() or (not signed and number < 0):
        raise ValueError("integer target violates its signedness/integrality contract")
    return int(number)


def canonical_numeric_target(fact_id: str, value: Any) -> str:
    """Serialize one fact value without leaking a locale or formatting choice."""

    if fact_id == "total_formal_charge":
        return str(_integer(value, signed=True))
    if fact_id in _INTEGER_DESCRIPTOR_IDS or fact_id not in _DECIMAL_PLACES:
        return str(_integer(value, signed=False))
    number = _finite_number(value)
    places = _DECIMAL_PLACES[fact_id]
    quantum = Decimal(1).scaleb(-places)
    rendered = Decimal(str(number)).quantize(quantum, rounding=ROUND_HALF_UP)
    if rendered == 0:
        rendered = abs(rendered)
    return f"{rendered:.{places}f}"


def _expected_config() -> dict[str, Any]:
    return {
        "schema_version": TARGETED_FACTS_SCHEMA_VERSION,
        "execution_version": TARGETED_FACTS_EXECUTION_VERSION,
        "train_template_version": TARGETED_FACTS_TRAIN_TEMPLATE_VERSION,
        "evaluation_template_version": TARGETED_FACTS_EVALUATION_TEMPLATE_VERSION,
        "backend_id": "chemdfm_v2_14b",
        "molecular_tokens": {
            "count": 16,
            "hidden_size": 768,
            "levels": {"atom": 8, "motif": 6, "global": 2},
        },
        "adapter": {
            "input_dim": 768,
            "bottleneck_dim": 2048,
            "output_dim": 5120,
            "dropout": 0.1,
            "parameter_count": 12_079_872,
        },
        "update_policy": {
            "mode": "molecular_adapter_only",
            "trainable_components": ["molecular_adapter"],
            "frozen_components": ["stage1a", "stage1b", "chemdfm"],
        },
        "inputs": {
            "chat_format": "qwen_chatml",
            "max_total_length": 256,
            "qa_target_max_tokens": 32,
            "caption_target_max_tokens": 96,
            "padding_side": "right",
            "silent_truncation": False,
        },
        "data": {
            "training_sources": ["zinc_stage1b_train", "chembl_37_structure_train"],
            "zinc_count": ZINC_TRAIN_COUNT,
            "chembl_train_pool_count": CHEMBL_TRAIN_POOL_COUNT,
            "chembl_count_per_epoch": CHEMBL_EPOCH_COUNT,
            "records_per_epoch": RECORDS_PER_EPOCH,
            "chembl_development_count": 20_000,
            "chembl_sealed_reserved_count": 20_000,
        },
        "tasks": {
            "ratios": TARGETED_FACTS_TASK_RATIOS,
            "count_bins": ["0", "1", "2-3", "4-7", "8-15", "16+"],
            "descriptor_quantiles": 5,
            "numeric_values": "canonical_raw",
        },
        "training": {
            "seeds": [42],
            "epochs": 3,
            "global_effective_batch_size": 128,
            "microbatch_per_gpu": 8,
            "world_size": 4,
            "gradient_accumulation_steps": 4,
            "adapter_learning_rate": 0.0002,
            "warmup_fraction": 0.03,
            "warmup_steps": WARMUP_STEPS,
            "optimizer_steps_per_epoch": OPTIMIZER_STEPS_PER_EPOCH,
            "total_optimizer_steps": TOTAL_OPTIMIZER_STEPS,
            "scheduler": "cosine",
            "adamw_betas": [0.9, 0.95],
            "weight_decay": 0.01,
            "gradient_clip": 1.0,
            "language_loss_reduction": "per_record_assistant_mean",
            "preference_loss_coefficient": 1.0,
        },
        "readiness_status": TARGETED_FACTS_READINESS_STATUS,
    }


def validate_targeted_facts_config(path: str | Path) -> dict[str, Any]:
    try:
        payload = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as error:
        raise ValueError("targeted-facts schema 5 config is unreadable") from error
    if not isinstance(payload, dict) or payload.get("schema_version") != 5:
        raise ValueError("targeted-facts formal activation requires schema 5")
    if payload != _expected_config():
        raise ValueError("targeted-facts schema 5 config differs from the frozen contract")
    return payload
