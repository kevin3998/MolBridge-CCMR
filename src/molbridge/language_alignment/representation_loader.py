"""Strict Stage 1B selected-checkpoint consumer for Stage 2 token encoding."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import torch
from torch import Tensor, nn

from ..molecular_representation.checkpoint import load_stage1b_v2_checkpoint
from ..molecular_representation.factory import build_stage1b_v2_model_from_config
from ..molecular_representation.supervision import Stage1BV2AuxiliaryHeads
from .conditional_entry import validate_stage1b_stage2_entry
from ..artifact_hashing import sha256_file
from .provenance import validate_stage1b_selected_manifest
from .token_cache import Stage1BEncoderAttestation


_LEVEL_IDS = torch.tensor([0] * 8 + [1] * 6 + [2] * 2, dtype=torch.long)
_LOADED_PROVENANCE_FIELDS = (
    "bridge_sha256",
    "heads_sha256",
    "encoder_sha256",
    "architecture_version",
    "execution_version",
)


@dataclass(frozen=True)
class SelectedStage1BEncoder:
    status: str
    reason: str | None
    token_model: nn.Module | None
    attestation: Stage1BEncoderAttestation | None
    selected_manifest: Mapping[str, Any] | None
    checkpoint_manifest: Mapping[str, Any] | None

    @torch.inference_mode()
    def encode_tokens(self, hierarchy: Any, relations: Any) -> Tensor:
        """Encode one strict Stage 1B batch as CPU FP32 [B,16,768] tokens."""

        if self.status != "pass" or self.token_model is None:
            raise RuntimeError("Stage 1B selected encoder is not available")
        output = self.token_model(hierarchy, relations)
        tokens = getattr(output, "tokens", None)
        token_mask = getattr(output, "token_mask", None)
        level_ids = getattr(output, "level_ids", None)
        if (
            not isinstance(tokens, Tensor)
            or tokens.ndim != 3
            or tokens.shape[1:] != (16, 768)
            or not isinstance(token_mask, Tensor)
            or token_mask.shape != tokens.shape[:2]
            or token_mask.dtype != torch.bool
            or not bool(token_mask.all())
            or not isinstance(level_ids, Tensor)
            or not torch.equal(level_ids.detach().cpu(), _LEVEL_IDS)
            or getattr(output, "encoder_frozen", None) is not True
            or getattr(output, "bridge_trained", None) is not True
            or not bool(torch.isfinite(tokens).all())
        ):
            raise ValueError("Stage 1B selected encoder emitted invalid token output")
        return tokens.detach().to(device="cpu", dtype=torch.float32)


def _blocked(reason: str) -> SelectedStage1BEncoder:
    return SelectedStage1BEncoder(
        status="blocked",
        reason=reason,
        token_model=None,
        attestation=None,
        selected_manifest=None,
        checkpoint_manifest=None,
    )


def resolve_stage1b_encoder_checkpoint(
    config: Mapping[str, Any],
    *,
    stage1b_code_root: str | Path,
) -> dict[str, Any]:
    """Bind the frozen Stage 1A encoder to an explicit Stage 1B code root."""

    root = Path(stage1b_code_root).expanduser().resolve()
    resolved = deepcopy(dict(config))
    encoder = resolved.get("molecular_encoder")
    if not root.is_dir() or not isinstance(encoder, dict):
        raise ValueError("Stage 1B encoder code root or config is invalid")
    relative = Path(str(encoder.get("checkpoint_path", "")))
    if not relative.parts or relative.is_absolute() or ".." in relative.parts:
        raise ValueError("Stage 1B encoder checkpoint must be repository-relative")
    checkpoint = (root / relative).resolve()
    if not checkpoint.is_relative_to(root) or not checkpoint.is_file():
        raise ValueError("Stage 1B encoder checkpoint is unavailable")
    expected = encoder.get("expected_sha256")
    if not isinstance(expected, str) or sha256_file(checkpoint) != expected:
        raise ValueError("Stage 1B encoder checkpoint SHA256 mismatch")
    encoder["checkpoint_path"] = str(checkpoint)
    return resolved


def load_selected_stage1b_encoder(
    config: Mapping[str, Any],
    *,
    selected_manifest_path: str | Path,
    device: str | torch.device = "cpu",
) -> SelectedStage1BEncoder:
    """Load only the gate-selected Stage 1B model and freeze it for Stage 2."""

    selected = validate_stage1b_selected_manifest(selected_manifest_path)
    if selected.status != "pass":
        return _blocked(str(selected.reason))
    selected_manifest = selected.manifest
    assert selected_manifest is not None
    checkpoint_path = selected.selected_checkpoint_manifest
    assert checkpoint_path is not None

    encoder_config = config.get("molecular_encoder")
    expected_encoder = (
        encoder_config.get("expected_sha256")
        if isinstance(encoder_config, Mapping)
        else None
    )
    if expected_encoder != selected_manifest["encoder_sha256"]:
        raise ValueError("Stage 1B selected encoder provenance mismatch")

    token_model = build_stage1b_v2_model_from_config(config)
    heads = Stage1BV2AuxiliaryHeads(hidden_dim=768, teacher_dim=600)
    checkpoint_manifest = load_stage1b_v2_checkpoint(
        checkpoint_path,
        fusion=token_model.fusion,
        bridge=token_model.bridge,
        heads=heads,
        expected_encoder_sha256=expected_encoder,
    )
    if (
        int(checkpoint_manifest.get("seed", -1))
        != selected_manifest["selected_seed"]
        or any(
            checkpoint_manifest.get(field) != selected_manifest[field]
            for field in _LOADED_PROVENANCE_FIELDS
        )
    ):
        raise ValueError("Stage 1B selected checkpoint provenance mismatch")

    token_model.to(torch.device(device))
    token_model.eval()
    for parameter in token_model.parameters():
        parameter.requires_grad_(False)
    for parameter in heads.parameters():
        parameter.requires_grad_(False)

    return SelectedStage1BEncoder(
        status="pass",
        reason=None,
        token_model=token_model,
        attestation=Stage1BEncoderAttestation(
            selected_checkpoint_manifest=checkpoint_path,
            selected_checkpoint_manifest_sha256=selected_manifest[
                "selected_checkpoint_manifest_sha256"
            ],
            strict_loaded=True,
        ),
        selected_manifest=dict(selected_manifest),
        checkpoint_manifest=dict(checkpoint_manifest),
    )


def load_conditional_stage1b_encoder(
    config: Mapping[str, Any],
    *,
    entry_manifest_path: str | Path,
    checkpoint_root: str | Path,
    device: str | torch.device = "cpu",
) -> SelectedStage1BEncoder:
    """Strictly consume the conditional seed-42 entry without claiming full pass."""

    root = Path(checkpoint_root).expanduser().resolve()
    try:
        entry = validate_stage1b_stage2_entry(
            entry_manifest_path,
            checkpoint_root=root,
        )
    except (OSError, ValueError):
        return _blocked("stage1b_conditional_entry_missing_or_invalid")
    candidate = entry["checkpoint_candidates"]["42"]
    common = entry["common_checkpoint_provenance"]
    checkpoint_path = (root / candidate["checkpoint_manifest"]).resolve()
    encoder_config = config.get("molecular_encoder")
    expected_encoder = (
        encoder_config.get("expected_sha256")
        if isinstance(encoder_config, Mapping)
        else None
    )
    if expected_encoder != common["encoder_sha256"]:
        raise ValueError("conditional Stage 1B encoder provenance mismatch")

    token_model = build_stage1b_v2_model_from_config(config)
    heads = Stage1BV2AuxiliaryHeads(hidden_dim=768, teacher_dim=600)
    checkpoint_manifest = load_stage1b_v2_checkpoint(
        checkpoint_path,
        fusion=token_model.fusion,
        bridge=token_model.bridge,
        heads=heads,
        expected_encoder_sha256=expected_encoder,
    )
    expected_loaded = {
        "bridge_sha256": candidate["bridge_sha256"],
        "heads_sha256": candidate["heads_sha256"],
        "encoder_sha256": common["encoder_sha256"],
        "architecture_version": common["architecture_version"],
        "execution_version": common["execution_version"],
    }
    if int(checkpoint_manifest.get("seed", -1)) != 42 or any(
        checkpoint_manifest.get(field) != value
        for field, value in expected_loaded.items()
    ):
        raise ValueError("conditional Stage 1B checkpoint provenance mismatch")

    token_model.to(torch.device(device))
    token_model.eval()
    for parameter in token_model.parameters():
        parameter.requires_grad_(False)
    for parameter in heads.parameters():
        parameter.requires_grad_(False)
    return SelectedStage1BEncoder(
        status="pass",
        reason=None,
        token_model=token_model,
        attestation=Stage1BEncoderAttestation(
            selected_checkpoint_manifest=checkpoint_path,
            selected_checkpoint_manifest_sha256=candidate[
                "checkpoint_manifest_sha256"
            ],
            strict_loaded=True,
        ),
        selected_manifest=dict(entry),
        checkpoint_manifest=dict(checkpoint_manifest),
    )
