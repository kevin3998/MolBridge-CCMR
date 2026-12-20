"""Frozen public contracts for the Stage 2 structured-facts v7 activation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from .schemas import (
    STRUCTURED_FACTS_ADAPTER_ARCHITECTURE_VERSION,
    STRUCTURED_FACTS_CAPTION_REGISTRY_VERSION,
    STRUCTURED_FACTS_EVALUATION_TEMPLATE_VERSION,
    STRUCTURED_FACTS_EXECUTION_VERSION,
    STRUCTURED_FACTS_PARSER_CONTRACT_VERSION,
    STRUCTURED_FACTS_PREFERENCE_CONTRACT_VERSION,
    STRUCTURED_FACTS_SCHEMA_VERSION,
    STRUCTURED_FACTS_SYSTEM_PROMPT_VERSION,
    STRUCTURED_FACTS_TRAIN_TEMPLATE_VERSION,
    STRUCTURED_FACTS_OUTPUT_CONTRACT_VERSION,
)
from .targeted_facts import (
    CHEMBL_EPOCH_COUNT,
    CHEMBL_TRAIN_POOL_COUNT,
    OPTIMIZER_STEPS_PER_EPOCH,
    RECORDS_PER_EPOCH,
    TARGETED_FACTS_TASK_RATIOS,
    TOTAL_OPTIMIZER_STEPS,
    WARMUP_STEPS,
    ZINC_TRAIN_COUNT,
    canonical_numeric_target,
)


STRUCTURED_FACTS_READINESS_STATUS = (
    "ready_for_stage2_seed42_adapter_only_structured_facts_output_contract_v3"
)
MIXER_PARAMETER_COUNTS = {0: 12_079_872, 1: 17_595_392, 2: 23_109_376}
INTERNAL_VALIDATION_COUNT = 20_000
PROXY_RECORDS_PER_EPOCH = 120_000
PROXY_OPTIMIZER_STEPS_PER_EPOCH = 938
PROXY_TOTAL_OPTIMIZER_STEPS = 1_876
PROXY_WARMUP_STEPS = 57
CONTRACT_CANDIDATES = {
    "compact_lambda1_legacy": {
        "preference_loss_coefficient": 1.0,
        "batch_order_strategy": "legacy_record_order",
    },
    "compact_lambda05_legacy": {
        "preference_loss_coefficient": 0.5,
        "batch_order_strategy": "legacy_record_order",
    },
    "compact_lambda05_balanced": {
        "preference_loss_coefficient": 0.5,
        "batch_order_strategy": "balanced_task_interleaver_v1",
    },
}


def structured_contract_candidate(candidate_id: str) -> dict[str, Any]:
    try:
        candidate = CONTRACT_CANDIDATES[candidate_id]
    except (KeyError, TypeError) as error:
        raise ValueError("structured v7 contract candidate is not registered") from error
    return {
        "contract_candidate_id": candidate_id,
        "mixer_depth": 0,
        "adapter_parameter_count": MIXER_PARAMETER_COUNTS[0],
        **candidate,
    }


def _expected_config() -> dict[str, Any]:
    return {
        "schema_version": STRUCTURED_FACTS_SCHEMA_VERSION,
        "execution_version": STRUCTURED_FACTS_EXECUTION_VERSION,
        "train_template_version": STRUCTURED_FACTS_TRAIN_TEMPLATE_VERSION,
        "evaluation_template_version": STRUCTURED_FACTS_EVALUATION_TEMPLATE_VERSION,
        "parser_contract_version": STRUCTURED_FACTS_PARSER_CONTRACT_VERSION,
        "adapter_architecture_version": STRUCTURED_FACTS_ADAPTER_ARCHITECTURE_VERSION,
        "caption_registry_version": STRUCTURED_FACTS_CAPTION_REGISTRY_VERSION,
        "preference_contract_version": STRUCTURED_FACTS_PREFERENCE_CONTRACT_VERSION,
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
            "mixer_depth": 0,
            "parameter_count": 12_079_872,
            "architecture_selection_manifest_required": False,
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
            "system_prompt_version": STRUCTURED_FACTS_SYSTEM_PROMPT_VERSION,
        },
        "data": {
            "training_sources": ["zinc_stage1b_train", "chembl_37_structure_train"],
            "zinc_train_pool_count": ZINC_TRAIN_COUNT,
            "chembl_train_pool_count": CHEMBL_TRAIN_POOL_COUNT,
            "source_counts_per_epoch": "bound_task_manifest",
            "records_per_epoch": RECORDS_PER_EPOCH,
            "chembl_development_count": 20_000,
            "chembl_sealed_reserved_count": 20_000,
        },
        "tasks": {
            "ratios": TARGETED_FACTS_TASK_RATIOS,
            "caption_fact_count": 3,
            "caption_groups": ["ring_topology", "functional_group", "local_environment"],
            "caption_polarity_patterns": ["2_present_1_absent", "1_present_2_absent"],
            "count_bins": ["0", "1", "2-3", "4-7", "8-15", "16+"],
            "numeric_values": "canonical_raw",
            "preference_answer_format": "native_fact_answer_type",
            "output_contract_version": STRUCTURED_FACTS_OUTPUT_CONTRACT_VERSION,
        },
        "model_selection": {
            "contract_candidates": CONTRACT_CANDIDATES,
            "internal_validation_count": INTERNAL_VALIDATION_COUNT,
            "zinc_fit_count": 60_000,
            "chembl_fit_count": 60_000,
            "records_per_epoch": PROXY_RECORDS_PER_EPOCH,
            "epochs": 2,
            "optimizer_steps_per_epoch": PROXY_OPTIMIZER_STEPS_PER_EPOCH,
            "total_optimizer_steps": PROXY_TOTAL_OPTIMIZER_STEPS,
            "warmup_steps": PROXY_WARMUP_STEPS,
            "bootstrap_draws": 2_000,
            "bootstrap_seed": 20_260_716,
            "numeric_score_min_gain": 0.01,
            "numeric_score_lower_95_min_exclusive": 0.0,
            "count_exact_lower_95_min": -0.01,
            "binary_local_caption_lower_95_min": -0.01,
            "caption_false_fact_upper_95_max": 0.01,
            "preference_accuracy_lower_95_min": -0.02,
            "preference_auroc_lower_95_min": -0.01,
            "simple_tie_threshold": 0.005,
            "unparseable_upper_95_max": 0.01,
            "caption_template_parse_failure_rate_max": 0.01,
            "manual_override_allowed": False,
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
            "preference_loss_coefficient": 0.5,
            "batch_order_strategy": "balanced_task_interleaver_v1",
        },
        "training_revision": {
            "version": "five_task_rdkit_v1_20260923",
            "task_manifest_sha256": "43a6084658995223850867e939ccce063075008e9e131c94acf4dfd0b12759e5",
            "selection_rule_version": "main_adapter_five_task_macro_v2",
            "contract_candidate_id": "compact_lambda05_balanced",
        },
        "readiness_status": STRUCTURED_FACTS_READINESS_STATUS,
    }


def validate_structured_facts_config(path: str | Path) -> dict[str, Any]:
    try:
        payload = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as error:
        raise ValueError("structured-facts schema 7 config is unreadable") from error
    if not isinstance(payload, dict) or payload.get("schema_version") != 7:
        raise ValueError("structured-facts formal activation requires schema 7")
    if payload != _expected_config():
        raise ValueError("structured-facts schema 7 config differs from the frozen contract")
    return payload


def validate_structured_artifact_identity(
    payload: dict[str, Any], *, artifact_type: str | None = None
) -> None:
    if payload.get("schema_version") != STRUCTURED_FACTS_SCHEMA_VERSION:
        raise ValueError("structured-facts artifact requires schema 7")
    if payload.get("execution_version") != STRUCTURED_FACTS_EXECUTION_VERSION:
        raise ValueError("structured-facts artifact execution version mismatch")
    if artifact_type is not None and payload.get("artifact_type") != artifact_type:
        raise ValueError("structured-facts artifact type mismatch")
