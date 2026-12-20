"""Frozen causal-language-model loading for semantic readout."""

from __future__ import annotations

from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

from .trainable import freeze_causal_backend


def load_frozen_causal_lm(
    model_root: str | Path,
    *,
    model_loader=AutoModelForCausalLM.from_pretrained,
) -> torch.nn.Module:
    model = model_loader(
        str(Path(model_root).expanduser().resolve()),
        local_files_only=True,
        trust_remote_code=False,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    if not hasattr(model, "config"):
        raise ValueError("backend loader returned a model without config")
    if getattr(model.config, "attention_dropout", None) != 0.0:
        raise ValueError("frozen backend requires attention_dropout 0.0")
    model.config.use_cache = False
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    return freeze_causal_backend(model)
