"""Strict trainable-scope contract for adapter-only Stage 2."""

from __future__ import annotations

from dataclasses import dataclass

from torch import nn


FORMAL_ADAPTER_PARAMETER_COUNT = 12_079_872


@dataclass(frozen=True)
class AdapterOnlyScopeAudit:
    adapter_parameters: int
    backend_trainable_parameters: int
    total_trainable_parameters: int
    unexpected_trainable_parameters: tuple[str, ...]


def freeze_causal_backend(model: nn.Module) -> nn.Module:
    """Freeze every backend parameter while retaining input autograd."""

    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def audit_adapter_only_scope(
    adapter: nn.Module,
    model: nn.Module,
    *,
    expected_adapter_parameters: int | None = None,
) -> AdapterOnlyScopeAudit:
    adapter_frozen = tuple(
        name for name, parameter in adapter.named_parameters() if not parameter.requires_grad
    )
    backend_trainable = tuple(
        name for name, parameter in model.named_parameters() if parameter.requires_grad
    )
    if adapter_frozen:
        raise RuntimeError(
            f"MolecularAdapter contains frozen parameters: {list(adapter_frozen)}"
        )
    if backend_trainable:
        raise RuntimeError(
            f"ChemDFM contains trainable parameters: {list(backend_trainable)}"
        )
    adapter_parameters = sum(parameter.numel() for parameter in adapter.parameters())
    if (
        expected_adapter_parameters is not None
        and adapter_parameters != expected_adapter_parameters
    ):
        raise RuntimeError(
            "MolecularAdapter parameter count mismatch: "
            f"expected {expected_adapter_parameters}, found {adapter_parameters}"
        )
    return AdapterOnlyScopeAudit(
        adapter_parameters=adapter_parameters,
        backend_trainable_parameters=0,
        total_trainable_parameters=adapter_parameters,
        unexpected_trainable_parameters=backend_trainable,
    )
