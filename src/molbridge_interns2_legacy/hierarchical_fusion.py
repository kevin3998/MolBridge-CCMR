from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Tuple

import torch
from torch import Tensor, nn

from .graph_encoder import MoleculeSTMEncoderOutput
from .hierarchy_schema import HierarchicalGraphBatch


HIERARCHY_LEVELS = ("atom", "motif", "global")


@dataclass(frozen=True)
class HierarchicalMemory:
    atom_memory: Tensor
    atom_ptr: Tensor
    motif_memory: Tensor
    motif_ptr: Tensor
    global_memory: Tensor
    molecule_ids: Tuple[str, ...]
    encoder_provenance: Mapping[str, Any]
    encoder_frozen: bool


class LayerwiseHierarchicalFusion(nn.Module):
    """Fuse h0...h5 independently for atom, motif, and global memories."""

    def __init__(
        self,
        *,
        input_dim: int = 300,
        output_dim: int = 768,
        num_encoder_layers: int = 6,
    ):
        super().__init__()
        if num_encoder_layers != 6:
            raise ValueError("Stage 1B requires exactly the six MoleculeSTM states h0...h5.")
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.num_encoder_layers = num_encoder_layers
        self.layer_norms = nn.ModuleList(
            [nn.LayerNorm(input_dim) for _ in range(num_encoder_layers)]
        )
        self.layer_mix_logits = nn.ParameterDict(
            {level: nn.Parameter(torch.zeros(num_encoder_layers)) for level in HIERARCHY_LEVELS}
        )
        self.projections = nn.ModuleDict(
            {
                level: nn.Sequential(
                    nn.Linear(input_dim, output_dim),
                    nn.LayerNorm(output_dim),
                )
                for level in HIERARCHY_LEVELS
            }
        )
        for projection in self.projections.values():
            nn.init.xavier_uniform_(projection[0].weight)
            nn.init.zeros_(projection[0].bias)

    def layer_weights(self, level: str) -> Tensor:
        if level not in HIERARCHY_LEVELS:
            raise ValueError(f"Unknown hierarchy level: {level!r}.")
        return torch.softmax(self.layer_mix_logits[level], dim=0)

    def _fuse(self, atom_layers: tuple[Tensor, ...], level: str) -> Tensor:
        if len(atom_layers) != self.num_encoder_layers:
            raise ValueError(
                f"Expected {self.num_encoder_layers} atom layers, got {len(atom_layers)}."
            )
        normalized = torch.stack(
            [norm(layer) for norm, layer in zip(self.layer_norms, atom_layers)],
            dim=0,
        )
        weights = self.layer_weights(level).to(normalized.dtype).view(-1, 1, 1)
        mixed = (normalized * weights).sum(dim=0)
        return self.projections[level](mixed)

    @staticmethod
    def _pool_motifs(atom_states: Tensor, batch: HierarchicalGraphBatch) -> Tensor:
        lengths = batch.motif_atom_ptr[1:] - batch.motif_atom_ptr[:-1]
        if torch.any(lengths <= 0):
            raise ValueError("Every hierarchical motif must contain at least one atom.")
        num_motifs = int(lengths.shape[0])
        motif_ids = torch.repeat_interleave(
            torch.arange(num_motifs, device=atom_states.device),
            lengths,
        )
        pooled = atom_states.new_zeros((num_motifs, atom_states.shape[-1]))
        pooled.index_add_(0, motif_ids, atom_states[batch.motif_atom_index])
        return pooled / lengths.to(atom_states.dtype).unsqueeze(-1)

    @staticmethod
    def _pool_global(atom_states: Tensor, batch: HierarchicalGraphBatch) -> Tensor:
        pooled = []
        for graph_index in range(len(batch.molecule_ids)):
            states = atom_states[batch.graphs.batch == graph_index]
            if states.shape[0] == 0:
                raise ValueError("A hierarchical graph cannot contain zero atoms.")
            pooled.append(torch.stack((states.mean(dim=0), states.max(dim=0).values), dim=0))
        return torch.stack(pooled, dim=0)

    def forward(
        self,
        encoded: MoleculeSTMEncoderOutput,
        batch: HierarchicalGraphBatch,
    ) -> HierarchicalMemory:
        if not encoded.encoder_frozen:
            raise RuntimeError("Stage 1B requires a frozen MoleculeSTM encoder.")
        if not torch.equal(encoded.graph_ptr, batch.graphs.ptr):
            raise ValueError("Encoder graph boundaries do not match the hierarchy batch.")

        atom_memory = self._fuse(encoded.atom_layers, "atom")
        motif_atom_states = self._fuse(encoded.atom_layers, "motif")
        global_atom_states = self._fuse(encoded.atom_layers, "global")
        return HierarchicalMemory(
            atom_memory=atom_memory,
            atom_ptr=batch.graphs.ptr,
            motif_memory=self._pool_motifs(motif_atom_states, batch),
            motif_ptr=batch.motif_ptr,
            global_memory=self._pool_global(global_atom_states, batch),
            molecule_ids=batch.molecule_ids,
            encoder_provenance=dict(encoded.checkpoint_provenance),
            encoder_frozen=encoded.encoder_frozen,
        )
