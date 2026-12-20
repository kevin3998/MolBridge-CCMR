"""Deterministic Stage 2 dataset and distributed global-batch primitives."""

from __future__ import annotations

import json
import math
import time
from contextlib import ExitStack
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Mapping, Sequence

import torch
import torch.distributed as dist
import torch.nn.functional as functional
from torch import Tensor
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import Dataset
from transformers import AutoModelForCausalLM

from .conditional_entry import EXECUTION_VERSION, SCHEMA_VERSION
from .formal_cache import load_seed42_token_cache_manifest
from .formal_tasks import load_development_task_plan, load_formal_task_plan
from .facts import build_structure_fact_registry

# The immutable registry is reused across hundreds of thousands of prompts.
build_structure_fact_registry = lru_cache(maxsize=1)(build_structure_fact_registry)
from .hashing import canonical_json_sha256, is_sha256, sha256_file
from .inputs import ChatMLInputBuilder
from .optimization import Stage2LRSchedule, apply_learning_rates
from .parsing import DeterministicParser
from .schemas import (
    STRUCTURED_FACTS_EVALUATION_TEMPLATE_VERSION,
    STRUCTURED_FACTS_TRAIN_TEMPLATE_VERSION,
    TARGETED_FACTS_EVALUATION_TEMPLATE_VERSION,
    TARGETED_FACTS_TRAIN_TEMPLATE_VERSION,
    TARGETED_EVALUATION_TEMPLATE_VERSION,
    TARGETED_TRAIN_TEMPLATE_VERSION,
)
from .templates import (
    TemplateRegistry,
    load_default_train_templates,
    load_template_registry,
)
from .token_cache import load_token_cache_shard
from .trainable import freeze_causal_backend

STAGE2_TASK_TYPES = (
    "caption",
    "binary",
    "count",
    "local",
    "preference",
)


@dataclass(frozen=True)
class PlannedSample:
    dataset_index: int
    sample_weight: float


@dataclass(frozen=True)
class PlannedOptimizerStep:
    optimizer_step_index: int
    microbatches: tuple[tuple[PlannedSample, ...], ...]
    global_real_count: int


@dataclass(frozen=True)
class Stage2TrainingSample:
    molecule_hash: str
    correct_tokens: Tensor
    corrupted_tokens: Tensor
    question: str
    answer: str
    task_type: str
    preference_mask: bool
    sample_weight: float


@dataclass(frozen=True)
class Stage2TrainingBatch:
    correct_tokens: Tensor
    corrupted_tokens: Tensor
    questions: tuple[str, ...]
    answers: tuple[str, ...]
    task_types: tuple[str, ...]
    preference_mask: Tensor
    sample_weights: Tensor


@dataclass(frozen=True)
class Stage2MicrobatchResult:
    language_loss_sum: Tensor
    language_target_count: int
    preference_loss_sum: Tensor
    preference_pair_count: int
    task_language_loss_sums: Mapping[str, float]
    task_language_target_counts: Mapping[str, int]
    task_record_counts: Mapping[str, int]
    task_assistant_token_counts: Mapping[str, int]


@dataclass(frozen=True)
class Stage2OptimizerStepReport:
    optimizer_step: int
    language_target_count: int
    preference_pair_count: int
    preference_loss_coefficient: float
    language_loss: float
    preference_loss: float
    scaled_preference_loss: float
    gradient_norm: float
    gradient_clipped: bool
    nonfinite_count: int
    task_language_losses: Mapping[str, float]
    task_record_counts: Mapping[str, int]
    task_assistant_token_counts: Mapping[str, int]
    task_effective_updates: Mapping[str, int]


@dataclass(frozen=True)
class Stage2EpochReport:
    epoch: int
    start_global_step: int
    end_global_step: int
    optimizer_steps_completed: int
    last_gradient_norm: float | None
    preference_loss_coefficient: float
    mean_language_loss: float | None
    mean_preference_loss: float | None
    mean_scaled_preference_loss: float | None
    gradient_clipped_steps: int
    nonfinite_count: int
    task_language_losses: Mapping[str, float]
    task_record_counts: Mapping[str, int]
    task_assistant_token_counts: Mapping[str, int]
    task_effective_updates: Mapping[str, int]


def wrap_stage2_adapter_ddp(
    adapter: torch.nn.Module,
    *,
    local_rank: int,
) -> DistributedDataParallel:
    """Wrap only the trainable adapter in DDP."""

    return DistributedDataParallel(
        adapter,
        device_ids=[local_rank],
        output_device=local_rank,
        broadcast_buffers=False,
    )


def prime_stage2_adapter_ddp(adapter: torch.nn.Module) -> None:
    """Rebuild DDP buckets before a checkpoint restores all mutable state."""

    parameter = next(parameter for parameter in adapter.parameters() if parameter.requires_grad)
    dummy = torch.zeros(
        (1, 16, 768),
        device=parameter.device,
        dtype=parameter.dtype,
    )
    adapter.zero_grad(set_to_none=True)
    adapter(dummy).sum().backward()
    adapter.zero_grad(set_to_none=True)


def collate_stage2_training_samples(
    samples: Sequence[Stage2TrainingSample],
) -> Stage2TrainingBatch:
    if not samples:
        raise ValueError("cannot collate an empty Stage 2 microbatch")
    correct = torch.stack([sample.correct_tokens for sample in samples])
    corrupted = torch.stack([sample.corrupted_tokens for sample in samples])
    if (
        correct.dtype != torch.float32
        or corrupted.dtype != torch.float32
        or correct.shape[1:] != (16, 768)
        or corrupted.shape != correct.shape
        or not torch.isfinite(correct).all()
        or not torch.isfinite(corrupted).all()
    ):
        raise ValueError("Stage 2 collator requires finite FP32 [B,16,768] tokens")
    return Stage2TrainingBatch(
        correct_tokens=correct,
        corrupted_tokens=corrupted,
        questions=tuple(sample.question for sample in samples),
        answers=tuple(sample.answer for sample in samples),
        task_types=tuple(sample.task_type for sample in samples),
        preference_mask=torch.tensor(
            [sample.preference_mask for sample in samples], dtype=torch.bool
        ),
        sample_weights=torch.tensor(
            [sample.sample_weight for sample in samples], dtype=torch.float32
        ),
    )


def weighted_language_loss_terms(
    logits: Tensor,
    labels: Tensor,
    sample_weights: Tensor,
) -> tuple[Tensor, int]:
    """Return weighted assistant-token NLL sum and active target-token count."""

    token_loss_sums, target_counts, _, weights = _record_language_loss_values(
        logits, labels, sample_weights
    )
    loss_sum = (token_loss_sums * weights).sum()
    target_count = int((target_counts * weights).detach().sum().item())
    return loss_sum, target_count


def _record_language_loss_values(
    logits: Tensor,
    labels: Tensor,
    sample_weights: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Return per-record token sums, token counts, means, and binary weights."""

    if (
        logits.ndim != 3
        or labels.shape != logits.shape[:2]
        or sample_weights.shape != (logits.shape[0],)
    ):
        raise ValueError("record language loss inputs have incompatible shapes")
    weights = sample_weights.to(device=logits.device, dtype=logits.dtype)
    if torch.any((weights != 0) & (weights != 1)):
        raise ValueError("record language loss requires binary sample weights")
    shifted_logits = logits[:, :-1, :].contiguous()
    shifted_labels = labels[:, 1:].contiguous()
    valid = shifted_labels != -100
    target_counts = valid.sum(dim=1)
    active = weights > 0
    if torch.any(active & (target_counts == 0)):
        raise ValueError("real language record contains no assistant target")
    safe_labels = shifted_labels.masked_fill(~valid, 0)
    token_losses = functional.cross_entropy(
        shifted_logits.view(-1, shifted_logits.shape[-1]),
        safe_labels.view(-1),
        reduction="none",
    ).view_as(shifted_labels)
    token_loss_sums = (token_losses * valid).sum(dim=1)
    denominators = target_counts.clamp_min(1).to(dtype=token_losses.dtype)
    record_means = token_loss_sums / denominators
    return token_loss_sums, target_counts, record_means, weights


def weighted_record_language_loss_terms(
    logits: Tensor,
    labels: Tensor,
    sample_weights: Tensor,
) -> tuple[Tensor, int]:
    """Return the sum of per-record assistant mean NLLs and real count."""

    _, _, record_means, weights = _record_language_loss_values(
        logits, labels, sample_weights
    )
    active = weights > 0
    return (record_means * weights).sum(), int(active.sum().item())


def weighted_preference_loss_terms(
    correct_scores: Tensor,
    corrupted_scores: Tensor,
    preference_mask: Tensor,
    sample_weights: Tensor,
) -> tuple[Tensor, int]:
    """Return paired preference loss sum and active pair count."""

    if not (
        correct_scores.shape
        == corrupted_scores.shape
        == preference_mask.shape
        == sample_weights.shape
    ):
        raise ValueError("preference loss inputs must have identical shapes")
    active_weights = (
        preference_mask.to(device=correct_scores.device, dtype=correct_scores.dtype)
        * sample_weights.to(device=correct_scores.device, dtype=correct_scores.dtype)
    )
    losses = functional.softplus(0.2 - (correct_scores - corrupted_scores))
    loss_sum = (losses * active_weights).sum()
    pair_count = int(active_weights.detach().sum().item())
    return loss_sum, pair_count


def _assistant_sequence_scores(logits: Tensor, labels: Tensor) -> Tensor:
    if logits.ndim != 3 or labels.shape != logits.shape[:2]:
        raise ValueError("assistant score inputs have incompatible shapes")
    shifted_logits = logits[:, :-1, :]
    shifted_labels = labels[:, 1:]
    valid = shifted_labels != -100
    safe_labels = shifted_labels.masked_fill(~valid, 0)
    token_scores = functional.log_softmax(shifted_logits, dim=-1).gather(
        -1, safe_labels.unsqueeze(-1)
    ).squeeze(-1)
    counts = valid.sum(dim=1)
    if torch.any(counts == 0):
        raise ValueError("assistant score sequence has no target tokens")
    return (token_scores * valid).sum(dim=1) / counts


def _model_forward(model: torch.nn.Module, causal_batch) -> Tensor:
    output = model(
        inputs_embeds=causal_batch.inputs_embeds,
        attention_mask=causal_batch.attention_mask,
        position_ids=causal_batch.position_ids,
        use_cache=False,
        return_dict=True,
    )
    logits = output.logits
    if not torch.isfinite(logits).all():
        raise FloatingPointError("Stage 2 model produced non-finite logits")
    return logits


def forward_stage2_microbatch(
    batch: Stage2TrainingBatch,
    *,
    adapter: torch.nn.Module,
    model: torch.nn.Module,
    input_builder: ChatMLInputBuilder,
    language_loss_reduction: str = "assistant_token_mean",
) -> Stage2MicrobatchResult:
    """Run correct language supervision and active correct/corrupt preference pairs."""

    adapter_parameter = next(parameter for parameter in adapter.parameters())
    device = adapter_parameter.device
    dtype = adapter_parameter.dtype
    correct_tokens = batch.correct_tokens.to(device=device, dtype=dtype)
    active = batch.preference_mask & (batch.sample_weights > 0)
    active_indices = torch.nonzero(active, as_tuple=False).flatten().tolist()
    corrupt_indices = active_indices if active_indices else [0]
    corrupt_index_tensor = torch.tensor(
        corrupt_indices,
        dtype=torch.long,
        device=device,
    )
    corrupted_tokens = batch.corrupted_tokens.to(device=device, dtype=dtype)
    combined_tokens = torch.cat(
        [correct_tokens, corrupted_tokens.index_select(0, corrupt_index_tensor)],
        dim=0,
    )
    combined_embeddings = adapter(combined_tokens)
    combined_questions = batch.questions + tuple(
        batch.questions[index] for index in corrupt_indices
    )
    combined_answers = batch.answers + tuple(
        batch.answers[index] for index in corrupt_indices
    )
    combined_task_types = batch.task_types + tuple(
        batch.task_types[index] for index in corrupt_indices
    )
    combined_inputs = input_builder.build(
        combined_embeddings,
        questions=combined_questions,
        answers=combined_answers,
        task_types=combined_task_types,
    )
    combined_logits = _model_forward(model, combined_inputs)
    correct_count = batch.correct_tokens.shape[0]
    correct_logits = combined_logits[:correct_count]
    correct_labels = combined_inputs.labels[:correct_count]
    weights = batch.sample_weights.to(device=correct_logits.device)
    token_loss_sums, assistant_token_counts, record_means, weights = (
        _record_language_loss_values(correct_logits, correct_labels, weights)
    )
    if language_loss_reduction == "assistant_token_mean":
        record_language_numerators = token_loss_sums
        record_language_denominators = assistant_token_counts
    elif language_loss_reduction == "per_record_assistant_mean":
        record_language_numerators = record_means
        record_language_denominators = torch.ones_like(assistant_token_counts)
    else:
        raise ValueError("unknown Stage 2 language loss reduction")
    language_sum = (record_language_numerators * weights).sum()
    target_count = int(
        (record_language_denominators * weights).detach().sum().item()
    )

    task_language_loss_sums = {task: 0.0 for task in STAGE2_TASK_TYPES}
    task_language_target_counts = {task: 0 for task in STAGE2_TASK_TYPES}
    task_record_counts = {task: 0 for task in STAGE2_TASK_TYPES}
    task_assistant_token_counts = {task: 0 for task in STAGE2_TASK_TYPES}
    for index, task_type in enumerate(batch.task_types):
        if task_type not in task_language_loss_sums:
            raise ValueError(f"unknown Stage 2 task type {task_type!r}")
        if float(weights[index].detach()) == 0.0:
            continue
        task_language_loss_sums[task_type] += float(
            record_language_numerators[index].detach()
        )
        task_language_target_counts[task_type] += int(
            record_language_denominators[index].detach()
        )
        task_record_counts[task_type] += 1
        task_assistant_token_counts[task_type] += int(
            assistant_token_counts[index].detach()
        )

    if not active_indices:
        preference_sum = combined_logits.sum() * 0.0
        preference_count = 0
    else:
        index_tensor = torch.tensor(active_indices, dtype=torch.long, device=device)
        correct_scores = _assistant_sequence_scores(
            correct_logits.index_select(
                0,
                index_tensor.to(device=correct_logits.device),
            ),
            correct_labels.index_select(
                0,
                index_tensor.to(device=correct_labels.device),
            ),
        )
        corrupted_scores = _assistant_sequence_scores(
            combined_logits[correct_count:],
            combined_inputs.labels[correct_count:],
        )
        preference_sum, preference_count = weighted_preference_loss_terms(
            correct_scores,
            corrupted_scores,
            torch.ones_like(correct_scores, dtype=torch.bool),
            torch.ones_like(correct_scores),
        )
    return Stage2MicrobatchResult(
        language_loss_sum=language_sum,
        language_target_count=target_count,
        preference_loss_sum=preference_sum,
        preference_pair_count=preference_count,
        task_language_loss_sums=task_language_loss_sums,
        task_language_target_counts=task_language_target_counts,
        task_record_counts=task_record_counts,
        task_assistant_token_counts=task_assistant_token_counts,
    )


def _local_step_counts(
    batches: Sequence[Stage2TrainingBatch],
    input_builder: ChatMLInputBuilder,
    *,
    language_loss_reduction: str = "assistant_token_mean",
) -> tuple[int, int, int]:
    real_count = 0
    target_count = 0
    preference_count = 0
    for batch in batches:
        for answer, preference, weight in zip(
            batch.answers,
            batch.preference_mask.tolist(),
            batch.sample_weights.tolist(),
        ):
            if weight == 0.0:
                continue
            if weight != 1.0:
                raise ValueError("Stage 2 step contains a non-binary sample weight")
            real_count += 1
            if language_loss_reduction == "assistant_token_mean":
                target_count += len(
                    input_builder.tokenizer.encode(answer, add_special_tokens=False)
                ) + 1
            elif language_loss_reduction == "per_record_assistant_mean":
                target_count += 1
            else:
                raise ValueError("unknown Stage 2 language loss reduction")
            preference_count += int(preference)
    return real_count, target_count, preference_count


def normalized_stage2_loss(
    *,
    language_loss_sum: Tensor,
    global_language_targets: int,
    preference_pair_loss_sum: Tensor,
    global_preference_pairs: int,
    world_size: int,
    preference_loss_coefficient: float,
) -> Tensor:
    """Apply the v7 DDP-normalized language plus scaled pair-loss contract."""

    if (
        global_language_targets <= 0
        or global_preference_pairs < 0
        or world_size <= 0
        or not math.isfinite(preference_loss_coefficient)
        or preference_loss_coefficient < 0.0
    ):
        raise ValueError("invalid Stage 2 normalized-loss inputs")
    loss = language_loss_sum * (world_size / global_language_targets)
    if global_preference_pairs > 0:
        loss = loss + preference_loss_coefficient * (
            preference_pair_loss_sum * (world_size / global_preference_pairs)
        )
    return loss


def train_stage2_optimizer_step(
    step: PlannedOptimizerStep,
    *,
    dataset: Stage2TaskCacheDataset,
    adapter: torch.nn.Module,
    model: torch.nn.Module,
    input_builder: ChatMLInputBuilder,
    optimizer: torch.optim.Optimizer,
    schedule: Stage2LRSchedule,
    optimizer_step: int,
    world_size: int,
    language_loss_reduction: str = "assistant_token_mean",
    preference_loss_coefficient: float = 1.0,
) -> Stage2OptimizerStepReport:
    """Execute one globally normalized optimizer update with DDP accumulation."""

    if (
        optimizer_step <= 0
        or step.optimizer_step_index < 0
        or not math.isfinite(preference_loss_coefficient)
        or preference_loss_coefficient < 0.0
    ):
        raise ValueError("optimizer and epoch-local plan steps must be non-negative")
    if world_size <= 0 or not step.microbatches:
        raise ValueError("optimizer step requires a positive world size and microbatches")
    batches = [
        collate_stage2_training_samples([dataset[item] for item in microbatch])
        for microbatch in step.microbatches
    ]
    local_counts = _local_step_counts(
        batches,
        input_builder,
        language_loss_reduction=language_loss_reduction,
    )
    device = next(parameter for parameter in adapter.parameters()).device
    counts = torch.tensor(local_counts, dtype=torch.long, device=device)
    if world_size > 1:
        if not dist.is_available() or not dist.is_initialized():
            raise RuntimeError("multi-rank optimizer step requires initialized DDP")
        if dist.get_world_size() != world_size:
            raise ValueError("optimizer step world size differs from process group")
        dist.all_reduce(counts, op=dist.ReduceOp.SUM)
    global_real, global_targets, global_preferences = (
        int(value) for value in counts.tolist()
    )
    if global_real != step.global_real_count or global_targets <= 0:
        raise ValueError("optimizer step global sample or target count mismatch")

    apply_learning_rates(optimizer, schedule, optimizer_step=optimizer_step)
    optimizer.zero_grad(set_to_none=True)
    observed_targets = 0
    observed_preferences = 0
    local_language_loss_sum = 0.0
    local_preference_loss_sum = 0.0
    local_task_loss_sums = {task: 0.0 for task in STAGE2_TASK_TYPES}
    local_task_target_counts = {task: 0 for task in STAGE2_TASK_TYPES}
    local_task_record_counts = {task: 0 for task in STAGE2_TASK_TYPES}
    local_task_token_counts = {task: 0 for task in STAGE2_TASK_TYPES}
    for batch_index, batch in enumerate(batches):
        synchronize = batch_index == len(batches) - 1
        with ExitStack() as stack:
            if not synchronize:
                no_sync = getattr(adapter, "no_sync", None)
                if no_sync is not None:
                    stack.enter_context(no_sync())
            result = forward_stage2_microbatch(
                batch,
                adapter=adapter,
                model=model,
                input_builder=input_builder,
                language_loss_reduction=language_loss_reduction,
            )
            observed_targets += result.language_target_count
            observed_preferences += result.preference_pair_count
            local_language_loss_sum += float(result.language_loss_sum.detach())
            local_preference_loss_sum += float(result.preference_loss_sum.detach())
            for task_type in STAGE2_TASK_TYPES:
                local_task_loss_sums[task_type] += (
                    result.task_language_loss_sums[task_type]
                )
                local_task_target_counts[task_type] += (
                    result.task_language_target_counts[task_type]
                )
                local_task_record_counts[task_type] += (
                    result.task_record_counts[task_type]
                )
                local_task_token_counts[task_type] += (
                    result.task_assistant_token_counts[task_type]
                )
            loss = normalized_stage2_loss(
                language_loss_sum=result.language_loss_sum,
                global_language_targets=global_targets,
                preference_pair_loss_sum=result.preference_loss_sum,
                global_preference_pairs=global_preferences,
                world_size=world_size,
                preference_loss_coefficient=preference_loss_coefficient,
            )
            if not torch.isfinite(loss):
                raise FloatingPointError("Stage 2 optimizer step produced non-finite loss")
            loss.backward()
    if (
        observed_targets != local_counts[1]
        or observed_preferences != local_counts[2]
    ):
        raise RuntimeError("forward targets differ from precomputed optimizer counts")
    parameters = [parameter for parameter in adapter.parameters() if parameter.requires_grad]
    gradient_norm = torch.nn.utils.clip_grad_norm_(parameters, max_norm=1.0)
    if not torch.isfinite(gradient_norm):
        raise FloatingPointError("Stage 2 optimizer step produced non-finite gradients")
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    report_sums = torch.tensor(
        [local_language_loss_sum, local_preference_loss_sum],
        dtype=torch.float64,
        device=device,
    )
    if world_size > 1:
        dist.all_reduce(report_sums, op=dist.ReduceOp.SUM)
    language_loss = float(report_sums[0]) / global_targets
    preference_loss = (
        float(report_sums[1]) / global_preferences
        if global_preferences > 0
        else 0.0
    )
    task_report_values = []
    for task_type in STAGE2_TASK_TYPES:
        task_report_values.extend(
            (
                local_task_loss_sums[task_type],
                local_task_target_counts[task_type],
                local_task_record_counts[task_type],
                local_task_token_counts[task_type],
            )
        )
    task_report_sums = torch.tensor(
        task_report_values,
        dtype=torch.float64,
        device=device,
    )
    if world_size > 1:
        dist.all_reduce(task_report_sums, op=dist.ReduceOp.SUM)
    task_report_values = task_report_sums.tolist()
    task_language_losses = {}
    task_record_counts = {}
    task_assistant_token_counts = {}
    task_effective_updates = {}
    for task_index, task_type in enumerate(STAGE2_TASK_TYPES):
        loss_sum, denominator, record_count, token_count = task_report_values[
            4 * task_index : 4 * task_index + 4
        ]
        task_language_losses[task_type] = (
            loss_sum / denominator if denominator > 0 else 0.0
        )
        task_record_counts[task_type] = int(record_count)
        task_assistant_token_counts[task_type] = int(token_count)
        task_effective_updates[task_type] = int(record_count > 0)
    gradient_norm_value = float(gradient_norm)
    return Stage2OptimizerStepReport(
        optimizer_step=optimizer_step,
        language_target_count=global_targets,
        preference_pair_count=global_preferences,
        preference_loss_coefficient=float(preference_loss_coefficient),
        language_loss=language_loss,
        preference_loss=preference_loss,
        scaled_preference_loss=preference_loss * preference_loss_coefficient,
        gradient_norm=gradient_norm_value,
        gradient_clipped=gradient_norm_value > 1.0,
        nonfinite_count=0,
        task_language_losses=task_language_losses,
        task_record_counts=task_record_counts,
        task_assistant_token_counts=task_assistant_token_counts,
        task_effective_updates=task_effective_updates,
    )


def train_stage2_epoch(
    *,
    dataset: Stage2TaskCacheDataset,
    batch_plan,
    adapter: torch.nn.Module,
    model: torch.nn.Module,
    input_builder: ChatMLInputBuilder,
    optimizer: torch.optim.Optimizer,
    schedule: Stage2LRSchedule,
    initial_global_step: int,
    checkpoint_manager=None,
    language_loss_reduction: str = "assistant_token_mean",
    preference_loss_coefficient: float = 1.0,
) -> Stage2EpochReport:
    """Train or resume one epoch and checkpoint only after complete updates."""

    if initial_global_step < 0 or initial_global_step > schedule.total_optimizer_steps:
        raise ValueError("initial global step is outside the frozen schedule")
    start = initial_global_step
    global_step = initial_global_step
    completed = 0
    last_gradient_norm: float | None = None
    language_losses = []
    preference_losses = []
    scaled_preference_losses = []
    gradient_clipped_steps = 0
    nonfinite_count = 0
    task_loss_sums = {task: 0.0 for task in STAGE2_TASK_TYPES}
    task_loss_denominators = {task: 0 for task in STAGE2_TASK_TYPES}
    task_record_counts = {task: 0 for task in STAGE2_TASK_TYPES}
    task_assistant_token_counts = {task: 0 for task in STAGE2_TASK_TYPES}
    task_effective_updates = {task: 0 for task in STAGE2_TASK_TYPES}
    while True:
        try:
            planned_step = batch_plan.next_optimizer_step()
        except StopIteration:
            break
        global_step += 1
        if global_step > schedule.total_optimizer_steps:
            raise ValueError("epoch would exceed the frozen optimizer schedule")
        report = train_stage2_optimizer_step(
            planned_step,
            dataset=dataset,
            adapter=adapter,
            model=model,
            input_builder=input_builder,
            optimizer=optimizer,
            schedule=schedule,
            optimizer_step=global_step,
            world_size=batch_plan.world_size,
            language_loss_reduction=language_loss_reduction,
            preference_loss_coefficient=preference_loss_coefficient,
        )
        completed += 1
        if batch_plan.rank == 0 and (completed <= 3 or global_step % 10 == 0):
            print(json.dumps({"event": "optimizer_step", "epoch": batch_plan.epoch + 1,
                              "global_step": global_step, "unix_time": time.time(),
                              "language_loss": report.language_loss,
                              "preference_loss": report.preference_loss,
                              "gradient_norm": report.gradient_norm,
                              "nonfinite_count": report.nonfinite_count}), flush=True)
        last_gradient_norm = report.gradient_norm
        language_losses.append(report.language_loss)
        gradient_clipped_steps += int(report.gradient_clipped)
        nonfinite_count += report.nonfinite_count
        for task_type in STAGE2_TASK_TYPES:
            denominator = (
                report.task_assistant_token_counts[task_type]
                if language_loss_reduction == "assistant_token_mean"
                else report.task_record_counts[task_type]
            )
            task_loss_sums[task_type] += (
                report.task_language_losses[task_type] * denominator
            )
            task_loss_denominators[task_type] += denominator
            task_record_counts[task_type] += report.task_record_counts[task_type]
            task_assistant_token_counts[task_type] += (
                report.task_assistant_token_counts[task_type]
            )
            task_effective_updates[task_type] += report.task_effective_updates[
                task_type
            ]
        if report.preference_pair_count > 0:
            preference_losses.append(report.preference_loss)
            scaled_preference_losses.append(report.scaled_preference_loss)
        is_epoch_end = (
            batch_plan.next_optimizer_step_index == batch_plan.total_optimizer_steps
        )
        if checkpoint_manager is not None and (
            global_step % 500 == 0 or is_epoch_end
        ):
            checkpoint_manager.save_distributed(
                global_step=global_step,
                epoch=batch_plan.epoch,
                adapter=adapter,
                optimizer=optimizer,
                schedule=schedule,
                batch_plan=batch_plan,
                rank=batch_plan.rank,
                world_size=batch_plan.world_size,
                gradient_accumulation_steps=(
                    batch_plan.gradient_accumulation_steps
                ),
                optimizer_boundary=True,
            )
    return Stage2EpochReport(
        epoch=batch_plan.epoch,
        start_global_step=start,
        end_global_step=global_step,
        optimizer_steps_completed=completed,
        last_gradient_norm=last_gradient_norm,
        preference_loss_coefficient=float(preference_loss_coefficient),
        mean_language_loss=(
            sum(language_losses) / len(language_losses) if language_losses else None
        ),
        mean_preference_loss=(
            sum(preference_losses) / len(preference_losses)
            if preference_losses
            else None
        ),
        mean_scaled_preference_loss=(
            sum(scaled_preference_losses) / len(scaled_preference_losses)
            if scaled_preference_losses
            else None
        ),
        gradient_clipped_steps=gradient_clipped_steps,
        nonfinite_count=nonfinite_count,
        task_language_losses={
            task: (
                task_loss_sums[task] / task_loss_denominators[task]
                if task_loss_denominators[task] > 0
                else 0.0
            )
            for task in STAGE2_TASK_TYPES
        },
        task_record_counts=task_record_counts,
        task_assistant_token_counts=task_assistant_token_counts,
        task_effective_updates=task_effective_updates,
    )


def _fact_subject(fact_ids: Sequence[str]) -> str:
    if not fact_ids or any(not isinstance(value, str) or not value for value in fact_ids):
        raise ValueError("task fact_ids must contain registered string identities")
    subjects = [
        value.removesuffix("_present").replace("_", " ") for value in fact_ids
    ]
    if len(subjects) == 1:
        return subjects[0]
    return ", ".join(subjects[:-1]) + f", and {subjects[-1]}"


def _structured_caption_output_skeleton(fact_ids: Sequence[str]) -> str:
    if len(fact_ids) != 3:
        raise ValueError("structured caption output skeleton requires three facts")
    subjects = [
        value.removesuffix("_present").replace("_", " ") for value in fact_ids
    ]
    return "; ".join(f"{subject} is [present|absent]" for subject in subjects)


@lru_cache(maxsize=1)
def _targeted_caption_fact_contract() -> tuple[frozenset[str], dict[str, tuple[str, str]]]:
    registry = build_structure_fact_registry()
    subjects: dict[str, tuple[str, str]] = {}
    for fact_id in registry.fact_ids:
        subject = fact_id.removesuffix("_present").replace("_", " ")
        if subject in subjects:
            raise ValueError("targeted caption fact subjects are not unique")
        subjects[subject] = (fact_id, registry.get(fact_id).answer_type)
    return frozenset(registry.fact_ids), subjects


def validate_targeted_caption_record(record: Mapping) -> None:
    _validate_targeted_fact_record(
        record,
        expected_answer_type="caption",
        minimum_facts=1,
        maximum_facts=3,
    )


def validate_structured_caption_record(record: Mapping) -> None:
    fact_ids = record.get("fact_ids")
    if not isinstance(fact_ids, (list, tuple)) or len(fact_ids) != 3:
        raise ValueError("structured caption requires exactly three facts")
    registry = build_structure_fact_registry()
    for fact_id in fact_ids:
        fact = registry.get(fact_id)
        if fact.answer_type != "binary" or fact.group not in {
            "ring_topology",
            "functional_group",
            "local_environment",
        }:
            raise ValueError("structured caption fact must be qualitative binary")
    _validate_targeted_fact_record(
        record,
        expected_answer_type="caption",
        minimum_facts=3,
        maximum_facts=3,
    )
    target = str(record["target"]).strip().casefold().removesuffix(".")
    values = [statement.rsplit(" is ", 1)[-1] for statement in target.split("; ")]
    if values.count("present") not in {1, 2} or values.count("absent") not in {1, 2}:
        raise ValueError("structured caption violates the 1/2 polarity pattern")


def validate_structured_preference_record(
    record: Mapping, template_subtype: str | None
) -> None:
    fact_ids = record.get("fact_ids")
    if (
        not isinstance(fact_ids, (list, tuple))
        or len(fact_ids) != 1
        or record.get("assigned_task_type") != "preference"
        or record.get("effective_task_type") != "preference"
        or record.get("preference_mask") is not True
    ):
        raise ValueError("structured preference requires one active changed fact")
    registry = build_structure_fact_registry()
    try:
        fact = registry.get(fact_ids[0])
    except KeyError as error:
        raise ValueError("structured preference fact is not registered") from error
    answer_type = record.get("answer_type")
    if answer_type != fact.answer_type:
        raise ValueError("structured preference answer type differs from its fact")
    expected_subtype = (
        "preference_binary"
        if answer_type == "binary"
        else "preference_count"
        if answer_type in {"count", "integer", "signed_integer"}
        else "preference_descriptor"
    )
    if template_subtype != expected_subtype:
        raise ValueError("structured preference template subtype is incompatible")
    target = record.get("target")
    if not isinstance(target, str) or not DeterministicParser().parse(
        target, str(answer_type)
    ).ok:
        raise ValueError("structured preference target is not a native answer")


def _validate_targeted_fact_record(
    record: Mapping,
    *,
    expected_answer_type: str,
    minimum_facts: int,
    maximum_facts: int,
) -> None:
    fact_ids = record.get("fact_ids")
    if (
        not isinstance(fact_ids, (list, tuple))
        or not minimum_facts <= len(fact_ids) <= maximum_facts
        or any(not isinstance(value, str) or not value for value in fact_ids)
    ):
        if minimum_facts == maximum_facts == 1:
            raise ValueError("targeted preference requires exactly one fact")
        raise ValueError("targeted caption fact identities are invalid")
    if len(set(fact_ids)) != len(fact_ids):
        raise ValueError("targeted caption fact identities must be unique")
    registered, subjects = _targeted_caption_fact_contract()
    if any(fact_id not in registered for fact_id in fact_ids):
        raise ValueError("targeted caption fact identity is not registered")
    if record.get("answer_type") != expected_answer_type:
        raise ValueError("targeted fact answer type is invalid")
    target = record.get("target")
    if not isinstance(target, str):
        raise ValueError("targeted caption target is not text")
    normalized = " ".join(target.strip().casefold().split())
    if normalized.endswith("."):
        normalized = normalized[:-1]
    statements = [statement.strip() for statement in normalized.split(";")]
    if len(statements) != len(fact_ids) or any(not value for value in statements):
        raise ValueError("targeted caption target fact identities differ")
    parser = DeterministicParser()
    target_fact_ids = []
    for statement in statements:
        if statement.count(" is ") != 1:
            raise ValueError("targeted caption statement is not controlled")
        subject, raw_value = statement.split(" is ", 1)
        metadata = subjects.get(subject)
        if metadata is None:
            raise ValueError("targeted caption target fact is not registered")
        fact_id, answer_type = metadata
        if not parser.parse(raw_value, answer_type).ok:
            raise ValueError("targeted caption target value is not registered")
        target_fact_ids.append(fact_id)
    if tuple(target_fact_ids) != tuple(fact_ids):
        if set(target_fact_ids) == set(fact_ids):
            raise ValueError("targeted caption target fact order differs")
        raise ValueError("targeted caption target fact identities differ")


@lru_cache(maxsize=1)
def _rdkit_only_fact_ids() -> frozenset[str]:
    return frozenset(f.fact_id for f in build_structure_fact_registry() if f.group == "descriptor_proxy")


def render_task_question(record: Mapping, registry: TemplateRegistry) -> str:
    """Reconstruct a prompt from immutable template/fact IDs without shard text."""

    if record.get("assigned_task_type") == "descriptor" or any(
        fid in _rdkit_only_fact_ids()
        for fid in record.get("fact_ids", ())
    ):
        raise ValueError("Descriptor generation has been removed; use the RDKit backend")
    template_id = record.get("template_id")
    matches = [item for item in registry.templates if item.template_id == template_id]
    if len(matches) != 1:
        raise ValueError("task template_id is absent from the frozen registry")
    template = matches[0]
    if registry.version in {
        TARGETED_TRAIN_TEMPLATE_VERSION,
        TARGETED_EVALUATION_TEMPLATE_VERSION,
    }:
        if template.task_type == "caption":
            validate_targeted_caption_record(record)
        elif record.get("answer_type") == "caption":
            raise ValueError("targeted caption task uses a non-caption template")
    elif registry.version in {
        TARGETED_FACTS_TRAIN_TEMPLATE_VERSION,
        TARGETED_FACTS_EVALUATION_TEMPLATE_VERSION,
    }:
        if template.task_type == "caption":
            validate_targeted_caption_record(record)
        elif template.task_type == "preference":
            _validate_targeted_fact_record(
                record,
                expected_answer_type="preference",
                minimum_facts=1,
                maximum_facts=1,
            )
        elif record.get("answer_type") in {"caption", "preference"}:
            raise ValueError("targeted-facts task uses an incompatible template")
    elif registry.version in {
        STRUCTURED_FACTS_TRAIN_TEMPLATE_VERSION,
        STRUCTURED_FACTS_EVALUATION_TEMPLATE_VERSION,
    }:
        if template.task_type == "caption":
            validate_structured_caption_record(record)
        elif template.task_type == "preference":
            validate_structured_preference_record(record, template.subtype)
        elif (
            record.get("assigned_task_type") == "preference"
            and record.get("effective_task_type") == "preference"
        ):
            raise ValueError("structured preference uses a non-preference template")
        elif record.get("answer_type") == "caption":
            raise ValueError("structured caption task uses a non-caption template")
    try:
        subject = (
            _structured_caption_output_skeleton(record.get("fact_ids", ()))
            if registry.version
            in {
                STRUCTURED_FACTS_TRAIN_TEMPLATE_VERSION,
                STRUCTURED_FACTS_EVALUATION_TEMPLATE_VERSION,
            }
            and template.task_type == "caption"
            else _fact_subject(record.get("fact_ids", ()))
        )
        question = template.text.format(subject=subject)
    except (KeyError, IndexError, ValueError) as error:
        raise ValueError("task template cannot be rendered deterministically") from error
    if "{" in question or "}" in question:
        raise ValueError("task template contains an unresolved field")
    lowered = question.casefold()
    if "smiles" in lowered or "pubchem" in lowered:
        raise ValueError("task template contains a forbidden molecular identifier")
    return question


class Stage2TaskCacheDataset(Dataset[Stage2TrainingSample]):
    """Join immutable hash-only tasks to tensor-only molecular cache variants."""

    def __init__(
        self,
        records: Sequence[Mapping],
        *,
        cache_manifest_path: str | Path,
        template_registry: TemplateRegistry,
        expected_split_role: str = "zinc_train",
    ) -> None:
        self.records = tuple(dict(record) for record in records)
        if not self.records:
            raise ValueError("Stage 2 training dataset cannot be empty")
        identities = [record.get("molecule_hash") for record in self.records]
        if (
            len(set(identities)) != len(identities)
            or any(not is_sha256(value) for value in identities)
        ):
            raise ValueError("Stage 2 task identities must be unique SHA256 values")
        self.template_registry = template_registry
        self.questions = tuple(
            render_task_question(record, template_registry) for record in self.records
        )
        manifest_path = Path(cache_manifest_path).expanduser().resolve()
        self.cache_manifest = load_seed42_token_cache_manifest(manifest_path)
        self.cache_manifest_sha256 = sha256_file(manifest_path)
        if expected_split_role not in {"zinc_train", "chembl_development"}:
            raise ValueError("Stage 2 dataset split role is not publicly loadable")
        if self.cache_manifest.get("split_role") != expected_split_role:
            raise ValueError("Stage 2 task/cache split roles differ")

        self._locations: dict[tuple[str, int], tuple[Path, int]] = {}
        self._shard_tokens: dict[Path, Tensor] = {}
        for shard in self.cache_manifest["shards"]:
            shard_path = (manifest_path.parent / shard["path"]).resolve()
            payload = load_token_cache_shard(shard_path, mmap=True)
            self._shard_tokens[shard_path] = payload["tokens"]
            for row, (hash_bytes, variant) in enumerate(
                zip(payload["molecule_hash"], payload["variant_id"])
            ):
                identity = bytes(hash_bytes.tolist()).hex()
                key = (identity, int(variant))
                if key in self._locations:
                    raise ValueError("token cache contains duplicate molecule variants")
                self._locations[key] = (shard_path, row)
        task_set = set(identities)
        correct_set = {
            identity for identity, variant in self._locations if variant == 0
        }
        if not task_set.issubset(correct_set):
            raise ValueError("task plan identities are missing from the correct-token cache")
        for record in self.records:
            identity = record["molecule_hash"]
            if record.get("preference_mask") is True and (identity, 1) not in self._locations:
                raise ValueError("preference task is missing its corrupt token variant")

    def __len__(self) -> int:
        return len(self.records)

    def _tokens(self, identity: str, variant: int) -> Tensor:
        path, row = self._locations[(identity, variant)]
        return self._shard_tokens[path][row]

    def __getitem__(self, item: int | PlannedSample) -> Stage2TrainingSample:
        if isinstance(item, PlannedSample):
            index = item.dataset_index
            sample_weight = item.sample_weight
        else:
            index = int(item)
            sample_weight = 1.0
        if sample_weight not in {0.0, 1.0}:
            raise ValueError("planned sample weight must be zero or one")
        record = self.records[index]
        identity = record["molecule_hash"]
        correct = self._tokens(identity, 0)
        preference = record.get("preference_mask") is True
        corrupted = self._tokens(identity, 1) if preference else correct
        task_type = "caption" if record.get("answer_type") == "caption" else str(
            record.get("assigned_task_type")
        )
        return Stage2TrainingSample(
            molecule_hash=identity,
            correct_tokens=correct,
            corrupted_tokens=corrupted,
            question=self.questions[index],
            answer=str(record.get("target")),
            task_type=task_type,
            preference_mask=preference,
            sample_weight=sample_weight,
        )


def load_stage2_training_dataset(
    *,
    task_plan_manifest_path: str | Path,
    token_cache_manifest_path: str | Path,
    epoch: int,
    require_formal: bool = True,
) -> Stage2TaskCacheDataset:
    task_path = Path(task_plan_manifest_path).expanduser().resolve()
    cache_path = Path(token_cache_manifest_path).expanduser().resolve()
    records = load_formal_task_plan(task_path, epoch=epoch)
    # Descriptor is a deterministic RDKit service, never an adapter training task.
    records = tuple(
        record for record in records
        if record.get("answer_type") != "descriptor"
        and record.get("assigned_task_type") != "descriptor"
        and record.get("effective_task_type") != "descriptor"
    )
    try:
        task_manifest = json.loads(task_path.read_text(encoding="utf-8"))
        cache_manifest = json.loads(cache_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError("training task/cache manifest is unreadable") from error
    strict_cache = load_seed42_token_cache_manifest(cache_path)
    if strict_cache != cache_manifest:
        raise ValueError("training cache changed during strict validation")
    provenance = cache_manifest.get("provenance")
    templates = load_default_train_templates()
    if (
        (require_formal and cache_manifest.get("formal") is not True)
        or not isinstance(provenance, dict)
        or provenance.get("task_plan_manifest_sha256") != sha256_file(task_path)
        or provenance.get("fact_registry_sha256")
        != task_manifest.get("fact_registry_sha256")
        or provenance.get("template_registry_sha256")
        != task_manifest.get("train_template_registry_sha256")
        or task_manifest.get("train_template_registry_sha256")
        != templates.registry_sha256
        or cache_manifest.get("molecule_count") < len(records)
    ):
        raise ValueError("training task/cache provenance is inconsistent")
    return Stage2TaskCacheDataset(
        records,
        cache_manifest_path=cache_path,
        template_registry=templates,
    )


def load_stage2_development_dataset(
    *,
    task_plan_manifest_path: str | Path,
    token_cache_manifest_path: str | Path,
    require_formal: bool = True,
) -> Stage2TaskCacheDataset:
    task_path = Path(task_plan_manifest_path).expanduser().resolve()
    cache_path = Path(token_cache_manifest_path).expanduser().resolve()
    records = load_development_task_plan(task_path)
    # Descriptor is served by RDKit and excluded from model evaluation.
    records = tuple(
        record for record in records
        if record.get("answer_type") != "descriptor"
        and record.get("assigned_task_type") != "descriptor"
        and record.get("effective_task_type") != "descriptor"
    )
    try:
        task_manifest = json.loads(task_path.read_text(encoding="utf-8"))
        cache_manifest = json.loads(cache_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError("development task/cache manifest is unreadable") from error
    strict_cache = load_seed42_token_cache_manifest(cache_path)
    if strict_cache != cache_manifest:
        raise ValueError("development cache changed during strict validation")
    project_root = Path(__file__).resolve().parents[3]
    templates = load_template_registry(
        project_root / "configs/molbridge/stage2/evaluation_templates_v1.yaml"
    )
    provenance = cache_manifest.get("provenance")
    if (
        (require_formal and cache_manifest.get("formal") is not True)
        or not isinstance(provenance, dict)
        or provenance.get("task_plan_manifest_sha256") != sha256_file(task_path)
        or provenance.get("fact_registry_sha256")
        != task_manifest.get("fact_registry_sha256")
        or provenance.get("template_registry_sha256")
        != task_manifest.get("evaluation_template_registry_sha256")
        or task_manifest.get("evaluation_template_registry_sha256")
        != templates.registry_sha256
        or cache_manifest.get("molecule_count") < len(records)
    ):
        raise ValueError("development task/cache provenance is inconsistent")
    return Stage2TaskCacheDataset(
        records,
        cache_manifest_path=cache_path,
        template_registry=templates,
        expected_split_role="chembl_development",
    )


def load_stage2_causal_lm(
    model_root: str | Path,
    *,
    model_loader=AutoModelForCausalLM.from_pretrained,
) -> torch.nn.Module:
    """Load the local BF16/SDPA causal backend without selecting a device."""

    model = model_loader(
        str(Path(model_root).expanduser().resolve()),
        local_files_only=True,
        trust_remote_code=False,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    if not hasattr(model, "config"):
        raise ValueError("Stage 2 backend loader returned a model without config")
    if getattr(model.config, "attention_dropout", None) != 0.0:
        raise ValueError("Stage 2 frozen backend requires attention_dropout 0.0")
    model.config.use_cache = False
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    return freeze_causal_backend(model)


class DistributedGlobalBatchPlan:
    """Partition fixed task order into optimizer steps shared by all ranks."""

    def __init__(
        self,
        molecule_hashes: Sequence[str],
        *,
        epoch: int,
        seed: int,
        global_batch_size: int,
        world_size: int,
        rank: int,
        microbatch_size: int,
    ) -> None:
        self.molecule_hashes = tuple(molecule_hashes)
        self.epoch = epoch
        self.seed = seed
        self.global_batch_size = global_batch_size
        self.world_size = world_size
        self.rank = rank
        self.microbatch_size = microbatch_size
        if (
            not self.molecule_hashes
            or len(set(self.molecule_hashes)) != len(self.molecule_hashes)
            or any(not is_sha256(value) for value in self.molecule_hashes)
            or epoch < 0
            or seed != 42
            or global_batch_size != 128
            or world_size <= 0
            or rank < 0
            or rank >= world_size
            or microbatch_size <= 0
            or global_batch_size % (world_size * microbatch_size) != 0
        ):
            raise ValueError("distributed Stage 2 global-batch configuration is invalid")
        self.gradient_accumulation_steps = global_batch_size // (
            world_size * microbatch_size
        )
        self.total_optimizer_steps = math.ceil(
            len(self.molecule_hashes) / global_batch_size
        )
        self.next_optimizer_step_index = 0
        self.plan_sha256 = canonical_json_sha256(
            {
                "ordered_molecule_hashes": list(self.molecule_hashes),
                "padding_index": 0,
            }
        )

    def next_optimizer_step(self) -> PlannedOptimizerStep:
        step_index = self.next_optimizer_step_index
        if step_index >= self.total_optimizer_steps:
            raise StopIteration
        start = step_index * self.global_batch_size
        remaining = max(0, len(self.molecule_hashes) - start)
        real_count = min(self.global_batch_size, remaining)
        slots = [
            PlannedSample(start + offset, 1.0)
            for offset in range(real_count)
        ]
        slots.extend(
            PlannedSample(0, 0.0)
            for _ in range(self.global_batch_size - real_count)
        )
        microbatches = []
        group_size = self.world_size * self.microbatch_size
        for accumulation in range(self.gradient_accumulation_steps):
            rank_start = accumulation * group_size + self.rank * self.microbatch_size
            microbatches.append(
                tuple(slots[rank_start : rank_start + self.microbatch_size])
            )
        self.next_optimizer_step_index += 1
        return PlannedOptimizerStep(
            optimizer_step_index=step_index,
            microbatches=tuple(microbatches),
            global_real_count=real_count,
        )

    def state_dict(self) -> dict:
        return {
            "schema_version": SCHEMA_VERSION,
            "execution_version": EXECUTION_VERSION,
            "dataset_sha256": canonical_json_sha256(list(self.molecule_hashes)),
            "plan_sha256": self.plan_sha256,
            "epoch": self.epoch,
            "seed": self.seed,
            "global_batch_size": self.global_batch_size,
            "world_size": self.world_size,
            "rank": self.rank,
            "microbatch_size": self.microbatch_size,
            "gradient_accumulation_steps": self.gradient_accumulation_steps,
            "next_optimizer_step_index": self.next_optimizer_step_index,
            "total_optimizer_steps": self.total_optimizer_steps,
        }

    def load_state_dict(self, state: Mapping) -> None:
        current = self.state_dict()
        expected_keys = set(current)
        if set(state) != expected_keys:
            raise ValueError("distributed batch-plan state fields mismatch")
        position = state.get("next_optimizer_step_index")
        comparable = dict(state)
        comparable["next_optimizer_step_index"] = current[
            "next_optimizer_step_index"
        ]
        if comparable != current:
            raise ValueError("distributed batch-plan provenance mismatch")
        if not isinstance(position, int) or not 0 <= position <= self.total_optimizer_steps:
            raise ValueError("distributed batch-plan resume position is invalid")
        self.next_optimizer_step_index = position
