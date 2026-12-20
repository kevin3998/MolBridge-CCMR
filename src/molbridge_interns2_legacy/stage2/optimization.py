"""Optimizer grouping and exact Stage 2 learning-rate schedule."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn


ADAPTER_LR = 2e-4
WEIGHT_DECAY = 0.01


@dataclass(frozen=True)
class Stage2LRSchedule:
    total_optimizer_steps: int

    def __post_init__(self) -> None:
        if self.total_optimizer_steps < 2:
            raise ValueError("Stage 2 requires at least two optimizer steps")

    @property
    def warmup_steps(self) -> int:
        return max(1, math.ceil(0.03 * self.total_optimizer_steps))

    def multiplier(self, optimizer_step: int) -> float:
        if optimizer_step < 1 or optimizer_step > self.total_optimizer_steps:
            raise ValueError("optimizer_step is outside the configured run")
        if optimizer_step <= self.warmup_steps:
            return optimizer_step / self.warmup_steps
        progress = (optimizer_step - self.warmup_steps) / (
            self.total_optimizer_steps - self.warmup_steps
        )
        return 0.5 * (1.0 + math.cos(math.pi * progress))

def _adapter_no_decay_parameter_ids(adapter: nn.Module) -> set[int]:
    no_decay: set[int] = set()
    level_embedding = getattr(adapter, "level_embedding", None)
    for module in adapter.modules():
        for parameter_name, parameter in module.named_parameters(recurse=False):
            if (
                isinstance(module, nn.LayerNorm)
                or module is level_embedding
                or parameter_name.endswith("bias")
            ):
                no_decay.add(id(parameter))
    return no_decay


def build_stage2_optimizer(adapter: nn.Module) -> torch.optim.AdamW:
    adapter_decay = []
    adapter_no_decay = []
    no_decay_ids = _adapter_no_decay_parameter_ids(adapter)
    for name, parameter in adapter.named_parameters():
        if not parameter.requires_grad:
            raise RuntimeError(f"adapter parameter is unexpectedly frozen: {name}")
        target = adapter_no_decay if id(parameter) in no_decay_ids else adapter_decay
        target.append(parameter)
    if not adapter_decay or not adapter_no_decay:
        raise RuntimeError("Stage 2 optimizer parameter groups are incomplete")
    return torch.optim.AdamW(
        [
            {
                "params": adapter_decay,
                "lr": ADAPTER_LR,
                "base_lr": ADAPTER_LR,
                "weight_decay": WEIGHT_DECAY,
                "group_name": "adapter_decay",
            },
            {
                "params": adapter_no_decay,
                "lr": ADAPTER_LR,
                "base_lr": ADAPTER_LR,
                "weight_decay": 0.0,
                "group_name": "adapter_no_decay",
            },
        ],
        betas=(0.9, 0.95),
    )


def apply_learning_rates(
    optimizer: torch.optim.Optimizer,
    schedule: Stage2LRSchedule,
    *,
    optimizer_step: int,
) -> None:
    multiplier = schedule.multiplier(optimizer_step)
    for group in optimizer.param_groups:
        name = group.get("group_name")
        if name not in {"adapter_decay", "adapter_no_decay"}:
            raise RuntimeError(f"unknown Stage 2 optimizer group: {name!r}")
        group["lr"] = float(group["base_lr"]) * multiplier
