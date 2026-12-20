from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any, Mapping

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..graph_encoder import MoleculeSTMEncoderOutput, MoleculeSTMGraphEncoder
from ..hierarchy_schema import HierarchicalGraphBatch
from ..stage1b_v2_motif_relations import (
    PackedMotifRelations,
    build_packed_motif_relations,
)


ATOM_LEVEL_ID = 0
MOTIF_LEVEL_ID = 1
GLOBAL_LEVEL_ID = 2
LEVEL_NAMES = ("atom", "motif", "global")


@dataclass(frozen=True)
class Stage1BV2Memory:
    atom_memory: Tensor
    atom_ptr: Tensor
    motif_memory: Tensor
    motif_ptr: Tensor
    motif_teacher: Tensor
    global_memory: Tensor
    molecule_ids: tuple[str, ...]
    encoder_provenance: Mapping[str, Any]
    encoder_frozen: bool


@dataclass(frozen=True)
class Stage1BV2TokenOutput:
    tokens: Tensor
    local_tokens: Tensor
    token_mask: Tensor
    level_ids: Tensor
    explicit_motif_memory: Tensor
    explicit_motif_teacher: Tensor
    motif_ptr: Tensor
    motif_slot_attention: Tensor
    molecule_ids: tuple[str, ...]
    encoder_provenance: Mapping[str, Any]
    bridge_checkpoint_provenance: Mapping[str, Any]
    encoder_frozen: bool
    bridge_trained: bool


def _pad_packed(memory: Tensor, ptr: Tensor) -> tuple[Tensor, Tensor]:
    lengths = ptr[1:] - ptr[:-1]
    if lengths.numel() == 0 or torch.any(lengths <= 0):
        raise ValueError("packed memory requires at least one item per molecule")
    batch_size = int(lengths.shape[0])
    max_length = int(lengths.max().item())
    padded = memory.new_zeros((batch_size, max_length, memory.shape[-1]))
    valid = torch.zeros((batch_size, max_length), dtype=torch.bool, device=memory.device)
    for molecule_index in range(batch_size):
        start = int(ptr[molecule_index].item())
        stop = int(ptr[molecule_index + 1].item())
        length = stop - start
        padded[molecule_index, :length] = memory[start:stop]
        valid[molecule_index, :length] = True
    return padded, valid


def _mean_max_pool_members(
    atom_states: Tensor,
    member_index: Tensor,
    member_ptr: Tensor,
) -> Tensor:
    pooled = []
    for item_index in range(int(member_ptr.shape[0] - 1)):
        start = int(member_ptr[item_index].item())
        stop = int(member_ptr[item_index + 1].item())
        if stop <= start:
            raise ValueError("every motif must contain at least one atom")
        states = atom_states[member_index[start:stop]]
        pooled.append(torch.cat((states.mean(dim=0), states.max(dim=0).values), dim=-1))
    return torch.stack(pooled, dim=0)


class Stage1BV2HierarchicalFusion(nn.Module):
    """Independently mix h0...h5 for v2 atom, motif, and global streams."""

    def __init__(
        self,
        *,
        input_dim: int = 300,
        hidden_dim: int = 768,
        num_encoder_states: int = 6,
    ):
        super().__init__()
        if num_encoder_states != 6:
            raise ValueError("Stage 1B-v2 requires h0 through h5")
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_encoder_states = num_encoder_states
        self.layer_norms = nn.ModuleDict(
            {
                level: nn.ModuleList(
                    [nn.LayerNorm(input_dim) for _ in range(num_encoder_states)]
                )
                for level in LEVEL_NAMES
            }
        )
        self.layer_mix_logits = nn.ParameterDict(
            {
                level: nn.Parameter(torch.zeros(num_encoder_states))
                for level in LEVEL_NAMES
            }
        )
        self.atom_projection = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.LayerNorm(hidden_dim)
        )
        self.motif_projection = nn.Sequential(
            nn.Linear(2 * input_dim, hidden_dim), nn.LayerNorm(hidden_dim)
        )
        self.global_projection = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.LayerNorm(hidden_dim)
        )
        for module in (
            self.atom_projection,
            self.motif_projection,
            self.global_projection,
        ):
            nn.init.xavier_uniform_(module[0].weight)
            nn.init.zeros_(module[0].bias)

    def layer_weights(self, level: str) -> Tensor:
        if level not in LEVEL_NAMES:
            raise ValueError(f"unknown hierarchy level: {level!r}")
        return torch.softmax(self.layer_mix_logits[level], dim=0)

    def _mix(self, atom_layers: tuple[Tensor, ...], level: str) -> Tensor:
        if len(atom_layers) != self.num_encoder_states:
            raise ValueError(
                f"expected {self.num_encoder_states} encoder states, got {len(atom_layers)}"
            )
        normalized = torch.stack(
            [
                norm(layer)
                for norm, layer in zip(self.layer_norms[level], atom_layers)
            ],
            dim=0,
        )
        weights = self.layer_weights(level).to(normalized.dtype).view(-1, 1, 1)
        return (normalized * weights).sum(dim=0)

    def _pool_global(self, atom_states: Tensor, batch: HierarchicalGraphBatch) -> Tensor:
        pooled = []
        for molecule_index in range(len(batch.molecule_ids)):
            states = atom_states[batch.graphs.batch == molecule_index]
            if states.shape[0] == 0:
                raise ValueError("a molecule cannot contain zero atoms")
            pooled.append(torch.stack((states.mean(dim=0), states.max(dim=0).values)))
        return torch.stack(pooled)

    def forward(
        self,
        encoded: MoleculeSTMEncoderOutput,
        batch: HierarchicalGraphBatch,
    ) -> Stage1BV2Memory:
        if not encoded.encoder_frozen:
            raise RuntimeError("Stage 1B-v2 requires a frozen graph encoder")
        if not torch.equal(encoded.graph_ptr, batch.graphs.ptr):
            raise ValueError("encoder and hierarchy graph boundaries differ")

        atom_states = self._mix(encoded.atom_layers, "atom")
        motif_atom_states = self._mix(encoded.atom_layers, "motif")
        global_atom_states = self._mix(encoded.atom_layers, "global")
        motif_pooled = _mean_max_pool_members(
            motif_atom_states,
            batch.motif_atom_index,
            batch.motif_atom_ptr,
        )
        # This frozen h5 summary is the stop-gradient teacher for local matching.
        motif_teacher = _mean_max_pool_members(
            encoded.atom_layers[-1].detach(),
            batch.motif_atom_index,
            batch.motif_atom_ptr,
        )
        global_pooled = self._pool_global(global_atom_states, batch)
        return Stage1BV2Memory(
            atom_memory=self.atom_projection(atom_states),
            atom_ptr=batch.graphs.ptr,
            motif_memory=self.motif_projection(motif_pooled),
            motif_ptr=batch.motif_ptr,
            motif_teacher=motif_teacher,
            global_memory=self.global_projection(global_pooled),
            molecule_ids=batch.molecule_ids,
            encoder_provenance=dict(encoded.checkpoint_provenance),
            encoder_frozen=encoded.encoder_frozen,
        )


class MotifRelationBlock(nn.Module):
    """Sparse edge-feature-aware self-attention over explicit motifs."""

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        ffn_dim: int,
        dropout: float,
    ):
        super().__init__()
        if hidden_dim % num_heads:
            raise ValueError("hidden_dim must be divisible by num_heads")
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.dropout = dropout
        self.attention_norm = nn.LayerNorm(hidden_dim)
        self.query = nn.Linear(hidden_dim, hidden_dim)
        self.key = nn.Linear(hidden_dim, hidden_dim)
        self.value = nn.Linear(hidden_dim, hidden_dim)
        self.edge_bias = nn.Sequential(
            nn.Linear(4, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, num_heads),
        )
        self.output = nn.Linear(hidden_dim, hidden_dim)
        self.ffn_norm = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, hidden_dim),
            nn.Dropout(dropout),
        )

    def forward(self, motifs: Tensor, relations: PackedMotifRelations) -> Tensor:
        if motifs.shape[0] != int(relations.motif_ptr[-1].item()):
            raise ValueError("motif memory and relation graph sizes differ")
        normalized = self.attention_norm(motifs)
        shape = (motifs.shape[0], self.num_heads, self.head_dim)
        query = self.query(normalized).reshape(shape)
        key = self.key(normalized).reshape(shape)
        value = self.value(normalized).reshape(shape)
        left, right = relations.relation_index
        edge_bias = self.edge_bias(relations.relation_attr).to(query.dtype)
        scores = (query[left] * key[right]).sum(dim=-1) / self.head_dim**0.5
        scores = scores + edge_bias

        messages = []
        for motif_index in range(motifs.shape[0]):
            selected = left == motif_index
            if not torch.any(selected):
                raise ValueError("every explicit motif requires a self relation")
            weights = torch.softmax(scores[selected], dim=0)
            weights = F.dropout(weights, p=self.dropout, training=self.training)
            message = (weights.unsqueeze(-1) * value[right[selected]]).sum(dim=0)
            messages.append(message.reshape(-1))
        attended = self.output(torch.stack(messages, dim=0))
        motifs = motifs + F.dropout(attended, p=self.dropout, training=self.training)
        return motifs + self.ffn(self.ffn_norm(motifs))


class LocalLevelBlock(nn.Module):
    """Shared-capacity but level-isolated local query block."""

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        ffn_dim: int,
        dropout: float,
    ):
        super().__init__()
        self.self_norm = nn.LayerNorm(hidden_dim)
        self.self_attention = nn.MultiheadAttention(
            hidden_dim, num_heads, dropout=dropout, batch_first=True
        )
        self.cross_norms = nn.ModuleDict(
            {level: nn.LayerNorm(hidden_dim) for level in LEVEL_NAMES}
        )
        self.cross_attentions = nn.ModuleDict(
            {
                level: nn.MultiheadAttention(
                    hidden_dim, num_heads, dropout=dropout, batch_first=True
                )
                for level in LEVEL_NAMES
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

    def forward_group(
        self,
        level: str,
        queries: Tensor,
        memory: Tensor,
        valid: Tensor,
        *,
        return_attention: bool,
    ) -> tuple[Tensor, Tensor | None]:
        normalized = self.self_norm(queries)
        attended, _ = self.self_attention(
            normalized, normalized, normalized, need_weights=False
        )
        queries = queries + attended
        normalized = self.cross_norms[level](queries)
        crossed, weights = self.cross_attentions[level](
            normalized,
            memory,
            memory,
            key_padding_mask=~valid,
            need_weights=return_attention,
            average_attn_weights=True,
        )
        queries = queries + crossed
        return queries + self.ffn(self.ffn_norm(queries)), weights


class LocalHierarchyQueries(nn.Module):
    def __init__(
        self,
        *,
        hidden_dim: int,
        num_heads: int,
        ffn_dim: int,
        dropout: float,
        num_layers: int,
        atom_queries: int,
        motif_queries: int,
        global_queries: int,
    ):
        super().__init__()
        self.query_counts = (atom_queries, motif_queries, global_queries)
        self.queries = nn.ParameterDict(
            {
                "atom": nn.Parameter(torch.empty(1, atom_queries, hidden_dim)),
                "motif": nn.Parameter(torch.empty(1, motif_queries, hidden_dim)),
                "global": nn.Parameter(torch.empty(1, global_queries, hidden_dim)),
            }
        )
        for query in self.queries.values():
            nn.init.normal_(query, mean=0.0, std=0.02)
        self.blocks = nn.ModuleList(
            [
                LocalLevelBlock(hidden_dim, num_heads, ffn_dim, dropout)
                for _ in range(num_layers)
            ]
        )
        self.output_norms = nn.ModuleDict(
            {level: nn.LayerNorm(hidden_dim) for level in LEVEL_NAMES}
        )

    def forward(
        self,
        memory: Stage1BV2Memory,
        explicit_motifs: Tensor,
    ) -> tuple[Tensor, Tensor]:
        atom_memory, atom_valid = _pad_packed(memory.atom_memory, memory.atom_ptr)
        motif_memory, motif_valid = _pad_packed(explicit_motifs, memory.motif_ptr)
        global_memory = memory.global_memory
        global_valid = torch.ones(
            global_memory.shape[:2], dtype=torch.bool, device=global_memory.device
        )
        memories = {
            "atom": (atom_memory, atom_valid),
            "motif": (motif_memory, motif_valid),
            "global": (global_memory, global_valid),
        }
        batch_size = len(memory.molecule_ids)
        groups = {
            level: query.expand(batch_size, -1, -1)
            for level, query in self.queries.items()
        }
        motif_attention = None
        for block_index, block in enumerate(self.blocks):
            for level in LEVEL_NAMES:
                groups[level], weights = block.forward_group(
                    level,
                    groups[level],
                    *memories[level],
                    return_attention=(
                        level == "motif" and block_index == len(self.blocks) - 1
                    ),
                )
                if weights is not None:
                    motif_attention = weights
        if motif_attention is None:
            raise RuntimeError("the final motif cross-attention was not captured")
        local_tokens = torch.cat(
            [self.output_norms[level](groups[level]) for level in LEVEL_NAMES],
            dim=1,
        )
        return local_tokens, motif_attention


class CrossLevelFusion(nn.Module):
    """The single permitted v2 cross-level information exchange block."""

    def __init__(
        self,
        *,
        hidden_dim: int,
        num_heads: int,
        ffn_dim: int,
        dropout: float,
        gate_initial: float,
    ):
        super().__init__()
        self.gate = nn.Parameter(torch.tensor(float(gate_initial)))
        self.attention_norm = nn.LayerNorm(hidden_dim)
        self.attention = nn.MultiheadAttention(
            hidden_dim, num_heads, dropout=dropout, batch_first=True
        )
        self.ffn_norm = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, hidden_dim),
            nn.Dropout(dropout),
        )
        self.output_norm = nn.LayerNorm(hidden_dim)

    def forward(self, local_tokens: Tensor) -> Tensor:
        normalized = self.attention_norm(local_tokens)
        attended, _ = self.attention(
            normalized, normalized, normalized, need_weights=False
        )
        tokens = local_tokens + self.gate.to(attended.dtype) * attended
        tokens = tokens + self.ffn(self.ffn_norm(tokens))
        return self.output_norm(tokens)


class Stage1BV2HierarchicalBridge(nn.Module):
    def __init__(
        self,
        *,
        hidden_dim: int = 768,
        num_heads: int = 12,
        ffn_dim: int = 3072,
        local_layers: int = 3,
        relation_layers: int = 1,
        cross_level_layers: int = 1,
        dropout: float = 0.1,
        atom_queries: int = 8,
        motif_queries: int = 6,
        global_queries: int = 2,
        cross_level_gate_initial: float = 0.1,
    ):
        super().__init__()
        if cross_level_layers != 1:
            raise ValueError("Stage 1B-v2 requires exactly one final cross-level layer")
        if relation_layers != 1:
            raise ValueError("Stage 1B-v2 requires exactly one motif relation layer")
        if local_layers <= 0:
            raise ValueError("Stage 1B-v2 requires at least one local layer")
        if (atom_queries, motif_queries, global_queries) != (8, 6, 2):
            raise ValueError("Stage 1B-v2 requires 8 atom + 6 motif + 2 global queries")
        self.query_counts = (atom_queries, motif_queries, global_queries)
        self.relation_blocks = nn.ModuleList(
            [
                MotifRelationBlock(hidden_dim, num_heads, ffn_dim, dropout)
                for _ in range(relation_layers)
            ]
        )
        self.local_queries = LocalHierarchyQueries(
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            ffn_dim=ffn_dim,
            dropout=dropout,
            num_layers=local_layers,
            atom_queries=atom_queries,
            motif_queries=motif_queries,
            global_queries=global_queries,
        )
        self.cross_level = CrossLevelFusion(
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            ffn_dim=ffn_dim,
            dropout=dropout,
            gate_initial=cross_level_gate_initial,
        )
        self.bridge_trained = False
        self.bridge_checkpoint_provenance: dict[str, Any] = {}

    @property
    def level_ids(self) -> Tensor:
        atom_queries, motif_queries, global_queries = self.query_counts
        return torch.tensor(
            [ATOM_LEVEL_ID] * atom_queries
            + [MOTIF_LEVEL_ID] * motif_queries
            + [GLOBAL_LEVEL_ID] * global_queries,
            dtype=torch.long,
            device=self.local_queries.queries["atom"].device,
        )

    def forward(
        self,
        memory: Stage1BV2Memory,
        relations: PackedMotifRelations,
    ) -> Stage1BV2TokenOutput:
        explicit_motifs = memory.motif_memory
        for relation_block in self.relation_blocks:
            explicit_motifs = relation_block(explicit_motifs, relations)
        local_tokens, motif_attention = self.local_queries(memory, explicit_motifs)
        tokens = self.cross_level(local_tokens)
        return Stage1BV2TokenOutput(
            tokens=tokens,
            local_tokens=local_tokens,
            token_mask=torch.ones(
                tokens.shape[:2], dtype=torch.bool, device=tokens.device
            ),
            level_ids=self.level_ids,
            explicit_motif_memory=explicit_motifs,
            explicit_motif_teacher=memory.motif_teacher,
            motif_ptr=memory.motif_ptr,
            motif_slot_attention=motif_attention,
            molecule_ids=memory.molecule_ids,
            encoder_provenance=dict(memory.encoder_provenance),
            bridge_checkpoint_provenance=dict(self.bridge_checkpoint_provenance),
            encoder_frozen=memory.encoder_frozen,
            bridge_trained=self.bridge_trained,
        )


class Stage1BV2GraphTokenModel(nn.Module):
    """Frozen MoleculeSTM encoder plus the trainable Stage 1B-v2 bridge."""

    def __init__(
        self,
        encoder: MoleculeSTMGraphEncoder,
        fusion: Stage1BV2HierarchicalFusion,
        bridge: Stage1BV2HierarchicalBridge,
    ):
        super().__init__()
        if not encoder.encoder_frozen:
            raise RuntimeError("Stage 1B-v2 requires a frozen graph encoder")
        self.encoder = encoder
        self.fusion = fusion
        self.bridge = bridge
        self.encoder.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        self.encoder.eval()
        return self

    def encode_graph(self, batch: HierarchicalGraphBatch) -> MoleculeSTMEncoderOutput:
        self.encoder.eval()
        device_type = batch.graphs.x.device.type
        autocast_disabled = (
            torch.autocast(device_type=device_type, enabled=False)
            if device_type in {"cpu", "cuda"}
            else nullcontext()
        )
        with torch.no_grad(), autocast_disabled:
            return self.encoder(batch.graphs)

    def forward(
        self,
        batch: HierarchicalGraphBatch,
        relations: PackedMotifRelations,
    ) -> Stage1BV2TokenOutput:
        if relations.molecule_ids != tuple(batch.molecule_ids):
            raise ValueError("relation and hierarchy molecule order differs")
        encoded = self.encode_graph(batch)
        memory = self.fusion(encoded, batch)
        return self.bridge(memory, relations)

    def forward_reference(
        self, batch: HierarchicalGraphBatch
    ) -> Stage1BV2TokenOutput:
        """Audit-only online builder retained for equivalence fixtures."""

        return self.forward(batch, build_packed_motif_relations(batch))
