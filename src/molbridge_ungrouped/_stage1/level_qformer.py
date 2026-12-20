from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any, Mapping, Tuple

import torch
from torch import Tensor, nn

from .graph_encoder import MoleculeSTMGraphEncoder
from .hierarchical_fusion import HierarchicalMemory, LayerwiseHierarchicalFusion
from .hierarchy_schema import HierarchicalGraphBatch


ATOM_LEVEL_ID = 0
MOTIF_LEVEL_ID = 1
GLOBAL_LEVEL_ID = 2


@dataclass(frozen=True)
class HierarchicalTokenOutput:
    tokens: Tensor
    token_mask: Tensor
    level_ids: Tensor
    molecule_ids: Tuple[str, ...]
    encoder_provenance: Mapping[str, Any]
    bridge_checkpoint_provenance: Mapping[str, Any]
    encoder_frozen: bool
    bridge_trained: bool


def _pad_packed(memory: Tensor, ptr: Tensor) -> tuple[Tensor, Tensor]:
    batch_size = int(ptr.shape[0] - 1)
    lengths = ptr[1:] - ptr[:-1]
    if batch_size <= 0 or torch.any(lengths <= 0):
        raise ValueError("Packed hierarchy memory requires at least one item per molecule.")
    max_length = int(lengths.max().item())
    padded = memory.new_zeros((batch_size, max_length, memory.shape[-1]))
    valid = torch.zeros((batch_size, max_length), dtype=torch.bool, device=memory.device)
    for graph_index in range(batch_size):
        start = int(ptr[graph_index].item())
        end = int(ptr[graph_index + 1].item())
        length = end - start
        padded[graph_index, :length] = memory[start:end]
        valid[graph_index, :length] = True
    return padded, valid


class LevelAwareQFormerBlock(nn.Module):
    def __init__(self, hidden_dim: int, num_heads: int, ffn_dim: int, dropout: float):
        super().__init__()
        self.self_norm = nn.LayerNorm(hidden_dim)
        self.self_attention = nn.MultiheadAttention(
            hidden_dim,
            num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.cross_norms = nn.ModuleDict(
            {name: nn.LayerNorm(hidden_dim) for name in ("atom", "motif", "global")}
        )
        self.cross_attentions = nn.ModuleDict(
            {
                name: nn.MultiheadAttention(
                    hidden_dim,
                    num_heads,
                    dropout=dropout,
                    batch_first=True,
                )
                for name in ("atom", "motif", "global")
            }
        )
        self.ffn_norm = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, hidden_dim),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        queries: Tensor,
        *,
        atom_memory: Tensor,
        atom_valid: Tensor,
        motif_memory: Tensor,
        motif_valid: Tensor,
        global_memory: Tensor,
        global_valid: Tensor,
        query_counts: tuple[int, int, int],
    ) -> Tensor:
        normalized = self.self_norm(queries)
        attended, _ = self.self_attention(normalized, normalized, normalized, need_weights=False)
        queries = queries + attended

        atom_count, motif_count, global_count = query_counts
        groups = torch.split(queries, (atom_count, motif_count, global_count), dim=1)
        memories = (atom_memory, motif_memory, global_memory)
        masks = (atom_valid, motif_valid, global_valid)
        names = ("atom", "motif", "global")
        updated = []
        for name, group, memory, valid in zip(names, groups, memories, masks):
            normalized_group = self.cross_norms[name](group)
            cross, _ = self.cross_attentions[name](
                normalized_group,
                memory,
                memory,
                key_padding_mask=~valid,
                need_weights=False,
            )
            updated.append(group + cross)
        queries = torch.cat(updated, dim=1)
        return queries + self.ffn(self.ffn_norm(queries))


class LevelAwareQFormer(nn.Module):
    def __init__(
        self,
        *,
        hidden_dim: int = 768,
        num_layers: int = 4,
        num_heads: int = 12,
        ffn_dim: int = 3072,
        dropout: float = 0.1,
        atom_queries: int = 8,
        motif_queries: int = 6,
        global_queries: int = 2,
    ):
        super().__init__()
        if (hidden_dim, num_layers, num_heads, ffn_dim) != (768, 4, 12, 3072):
            raise ValueError("The formal Stage 1B Q-Former requires 768/4/12/3072.")
        if (atom_queries, motif_queries, global_queries) != (8, 6, 2):
            raise ValueError("The formal Stage 1B token allocation is 8 atom + 6 motif + 2 global.")
        self.hidden_dim = hidden_dim
        self.query_counts = (atom_queries, motif_queries, global_queries)
        self.atom_queries = nn.Parameter(torch.empty(1, atom_queries, hidden_dim))
        self.motif_queries = nn.Parameter(torch.empty(1, motif_queries, hidden_dim))
        self.global_queries = nn.Parameter(torch.empty(1, global_queries, hidden_dim))
        for queries in (self.atom_queries, self.motif_queries, self.global_queries):
            nn.init.normal_(queries, mean=0.0, std=0.02)
        self.blocks = nn.ModuleList(
            [
                LevelAwareQFormerBlock(hidden_dim, num_heads, ffn_dim, dropout)
                for _ in range(num_layers)
            ]
        )
        self.output_norm = nn.LayerNorm(hidden_dim)
        self.bridge_trained = False
        self.bridge_checkpoint_provenance: dict[str, Any] = {}

    @property
    def level_ids(self) -> Tensor:
        atom_count, motif_count, global_count = self.query_counts
        return torch.tensor(
            [ATOM_LEVEL_ID] * atom_count
            + [MOTIF_LEVEL_ID] * motif_count
            + [GLOBAL_LEVEL_ID] * global_count,
            dtype=torch.long,
            device=self.atom_queries.device,
        )

    def forward(self, memory: HierarchicalMemory) -> HierarchicalTokenOutput:
        atom_memory, atom_valid = _pad_packed(memory.atom_memory, memory.atom_ptr)
        motif_memory, motif_valid = _pad_packed(memory.motif_memory, memory.motif_ptr)
        global_memory = memory.global_memory
        global_valid = torch.ones(
            global_memory.shape[:2], dtype=torch.bool, device=global_memory.device
        )
        batch_size = len(memory.molecule_ids)
        queries = torch.cat(
            (
                self.atom_queries.expand(batch_size, -1, -1),
                self.motif_queries.expand(batch_size, -1, -1),
                self.global_queries.expand(batch_size, -1, -1),
            ),
            dim=1,
        )
        for block in self.blocks:
            queries = block(
                queries,
                atom_memory=atom_memory,
                atom_valid=atom_valid,
                motif_memory=motif_memory,
                motif_valid=motif_valid,
                global_memory=global_memory,
                global_valid=global_valid,
                query_counts=self.query_counts,
            )
        tokens = self.output_norm(queries)
        return HierarchicalTokenOutput(
            tokens=tokens,
            token_mask=torch.ones(
                tokens.shape[:2], dtype=torch.bool, device=tokens.device
            ),
            level_ids=self.level_ids,
            molecule_ids=memory.molecule_ids,
            encoder_provenance=dict(memory.encoder_provenance),
            bridge_checkpoint_provenance=dict(self.bridge_checkpoint_provenance),
            encoder_frozen=memory.encoder_frozen,
            bridge_trained=self.bridge_trained,
        )


class HierarchicalGraphTokenModel(nn.Module):
    """Frozen MoleculeSTM encoder plus the trainable Stage 1B hierarchy bridge."""

    def __init__(
        self,
        encoder: MoleculeSTMGraphEncoder,
        fusion: LayerwiseHierarchicalFusion,
        qformer: LevelAwareQFormer,
    ):
        super().__init__()
        if not encoder.encoder_frozen:
            raise RuntimeError("HierarchicalGraphTokenModel requires a frozen graph encoder.")
        self.encoder = encoder
        self.fusion = fusion
        self.qformer = qformer
        self.encoder.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        self.encoder.eval()
        return self

    def forward(self, batch: HierarchicalGraphBatch) -> HierarchicalTokenOutput:
        self.encoder.eval()
        device_type = batch.graphs.x.device.type
        autocast_disabled = (
            torch.autocast(device_type=device_type, enabled=False)
            if device_type in {"cpu", "cuda"}
            else nullcontext()
        )
        # The checkpoint-compatible pure-PyTorch GINE uses index_add_ for message
        # aggregation. Keep this frozen provenance-critical component in its
        # parameter dtype even when the trainable bridge runs under autocast.
        with torch.no_grad(), autocast_disabled:
            encoded = self.encoder(batch.graphs)
        memory = self.fusion(encoded, batch)
        return self.qformer(memory)
