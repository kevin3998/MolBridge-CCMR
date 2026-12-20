"""Backend-specific projection for the fixed Stage 1B token contract."""

from __future__ import annotations

import hashlib

import torch
from torch import Tensor, nn


LEVEL_IDS = torch.tensor([0] * 8 + [1] * 6 + [2] * 2, dtype=torch.long)

LEGACY_UNIT_VARIANCE_OUTPUT = "legacy_unit_variance_v1"
CHEMDFM_NATIVE_SCALE_OUTPUT = "chemdfm_native_embedding_scale_v1"
OUTPUT_CONTRACTS = frozenset(
    {LEGACY_UNIT_VARIANCE_OUTPUT, CHEMDFM_NATIVE_SCALE_OUTPUT}
)
# Mean L2 norm of the 152,064 frozen ChemDFM input-token embeddings.
CHEMDFM_NATIVE_MEAN_TOKEN_NORM = 1.1188551187515259


class MolecularTokenMixerBlock(nn.Module):
    """Pre-norm self-attention/FFN block without positional slot semantics."""

    def __init__(self, *, dropout: float) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(768)
        self.attention = nn.MultiheadAttention(
            embed_dim=768,
            num_heads=12,
            dropout=dropout,
            batch_first=True,
        )
        self.attention_residual_dropout = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(768)
        self.ffn_up = nn.Linear(768, 2048)
        self.activation = nn.GELU()
        self.ffn_dropout = nn.Dropout(dropout)
        self.ffn_down = nn.Linear(2048, 768)
        self.ffn_residual_dropout = nn.Dropout(dropout)

    def forward(self, tokens: Tensor) -> Tensor:
        normalized = self.norm1(tokens)
        attended, _weights = self.attention(
            normalized,
            normalized,
            normalized,
            need_weights=False,
        )
        tokens = tokens + self.attention_residual_dropout(attended)
        feed_forward = self.ffn_down(
            self.ffn_dropout(self.activation(self.ffn_up(self.norm2(tokens))))
        )
        return tokens + self.ffn_residual_dropout(feed_forward)

    def reset_parameters(self) -> None:
        self.norm1.reset_parameters()
        self.attention.out_proj.reset_parameters()
        self.attention._reset_parameters()
        self.norm2.reset_parameters()
        self.ffn_up.reset_parameters()
        self.ffn_down.reset_parameters()


class MolecularAdapter(nn.Module):
    """Project 16 hierarchical molecular tokens into an LLM hidden space."""

    def __init__(
        self,
        *,
        input_dim: int = 768,
        bottleneck_dim: int = 2048,
        output_dim: int,
        dropout: float = 0.1,
        mixer_depth: int = 0,
        output_contract: str = LEGACY_UNIT_VARIANCE_OUTPUT,
    ) -> None:
        super().__init__()
        if input_dim != 768:
            raise ValueError("Stage 2 molecular adapter input_dim must be 768")
        if bottleneck_dim != 2048:
            raise ValueError("Stage 2 molecular adapter bottleneck_dim must be 2048")
        if output_dim <= 0:
            raise ValueError("adapter output_dim must be positive")
        if isinstance(mixer_depth, bool) or mixer_depth not in {0, 1, 2}:
            raise ValueError("adapter mixer_depth must be one of 0, 1, or 2")
        if output_contract not in OUTPUT_CONTRACTS:
            raise ValueError("adapter output contract is not registered")
        if output_contract == CHEMDFM_NATIVE_SCALE_OUTPUT and output_dim != 5120:
            raise ValueError(
                "ChemDFM native-scale output requires output_dim=5120"
            )
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.mixer_depth = mixer_depth
        self.output_contract = output_contract
        self.output_scale = (
            CHEMDFM_NATIVE_MEAN_TOKEN_NORM / output_dim**0.5
            if output_contract == CHEMDFM_NATIVE_SCALE_OUTPUT
            else 1.0
        )
        # Define shared modules before depth-specific blocks so independent
        # construction cannot perturb their initialization order.
        self.level_embedding = nn.Embedding(3, input_dim)
        self.input_norm = nn.LayerNorm(input_dim)
        self.fc1 = nn.Linear(input_dim, bottleneck_dim)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(bottleneck_dim, output_dim)
        self.output_norm = nn.LayerNorm(
            output_dim,
            elementwise_affine=output_contract == LEGACY_UNIT_VARIANCE_OUTPUT,
        )
        self.mixer_blocks = nn.ModuleList(
            MolecularTokenMixerBlock(dropout=dropout) for _ in range(mixer_depth)
        )
        self.mixer_output_norm = (
            nn.LayerNorm(input_dim) if mixer_depth > 0 else None
        )
        self.register_buffer("_canonical_level_ids", LEVEL_IDS.clone(), persistent=False)

    def forward(
        self,
        molecular_tokens: Tensor,
        *,
        level_ids: Tensor | None = None,
    ) -> Tensor:
        if (
            molecular_tokens.ndim != 3
            or molecular_tokens.shape[1] != 16
            or molecular_tokens.shape[2] != 768
        ):
            raise ValueError("molecular tokens must have shape [B, 16, 768]")
        supplied = self._canonical_level_ids if level_ids is None else level_ids
        supplied = supplied.to(device=molecular_tokens.device, dtype=torch.long)
        if supplied.shape != (16,) or not torch.equal(
            supplied,
            self._canonical_level_ids.to(molecular_tokens.device),
        ):
            raise ValueError("level IDs must match the canonical 8/6/2 assignment")
        levels = self.level_embedding(supplied).unsqueeze(0)
        hidden = self.input_norm(molecular_tokens + levels)
        for block in self.mixer_blocks:
            hidden = block(hidden)
        if self.mixer_output_norm is not None:
            hidden = self.mixer_output_norm(hidden)
        hidden = self.fc1(hidden)
        hidden = self.activation(hidden)
        hidden = self.dropout(hidden)
        hidden = self.fc2(hidden)
        return self.output_norm(hidden) * self.output_scale


def _seed_for_domain(seed: int, domain: str) -> int:
    if isinstance(seed, bool) or seed < 0:
        raise ValueError("structured adapter seed must be a nonnegative integer")
    digest = hashlib.sha256(f"stage2-v6\0{seed}\0{domain}".encode()).digest()
    return int.from_bytes(digest[:8], "big") % (2**63 - 1)


def _reset_with_seed(seed: int, callback) -> None:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        callback()


def initialize_structured_molecular_adapter(
    adapter: MolecularAdapter, *, seed: int = 42
) -> MolecularAdapter:
    """Initialize shared and mixer parameters from independent hash domains."""

    def reset_common() -> None:
        adapter.level_embedding.reset_parameters()
        adapter.input_norm.reset_parameters()
        adapter.fc1.reset_parameters()
        adapter.fc2.reset_parameters()
        adapter.output_norm.reset_parameters()

    _reset_with_seed(_seed_for_domain(seed, "shared"), reset_common)
    for index, block in enumerate(adapter.mixer_blocks):
        _reset_with_seed(
            _seed_for_domain(seed, f"mixer-block:{index}"),
            block.reset_parameters,
        )
    if adapter.mixer_output_norm is not None:
        _reset_with_seed(
            _seed_for_domain(seed, "mixer-output-norm"),
            adapter.mixer_output_norm.reset_parameters,
        )
    return adapter


def build_structured_molecular_adapter(
    *,
    output_dim: int,
    mixer_depth: int,
    seed: int = 42,
    input_dim: int = 768,
    bottleneck_dim: int = 2048,
    dropout: float = 0.1,
    output_contract: str = LEGACY_UNIT_VARIANCE_OUTPUT,
) -> MolecularAdapter:
    adapter = MolecularAdapter(
        input_dim=input_dim,
        bottleneck_dim=bottleneck_dim,
        output_dim=output_dim,
        dropout=dropout,
        mixer_depth=mixer_depth,
        output_contract=output_contract,
    )
    return initialize_structured_molecular_adapter(adapter, seed=seed)
