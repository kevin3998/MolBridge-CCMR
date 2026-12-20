from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Optional, Tuple

from torch import Tensor

from .data_schema import MolecularGraph, MolecularGraphBatch


class MotifBuildStatus(str, Enum):
    OK = "ok"
    RDKIT_UNAVAILABLE = "rdkit_unavailable"
    ATOM_MAPPING_MISMATCH = "atom_mapping_mismatch"
    UNSUPPORTED_OVERSIZED_MOTIF_SET = "unsupported_oversized_motif_set"
    MOTIF_ENCODING_FAILED = "motif_encoding_failed"


@dataclass(frozen=True)
class HierarchicalMotif:
    atom_indices: Tuple[int, ...]
    source_mask: int


@dataclass(frozen=True)
class MotifBuildResult:
    status: MotifBuildStatus
    molecule_id: str
    motifs: Tuple[HierarchicalMotif, ...] = ()
    graph: Optional[MolecularGraph] = None
    error: Optional[str] = None
    raw_motif_count: int = 0

    @property
    def ok(self) -> bool:
        return self.status is MotifBuildStatus.OK

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, MotifBuildResult):
            return NotImplemented
        return (
            self.status == other.status
            and self.molecule_id == other.molecule_id
            and self.motifs == other.motifs
            and self.error == other.error
            and self.raw_motif_count == other.raw_motif_count
        )


@dataclass
class HierarchicalGraphBatch:
    graphs: MolecularGraphBatch
    motif_atom_index: Tensor
    motif_atom_ptr: Tensor
    motif_batch: Tensor
    motif_ptr: Tensor
    motif_source_mask: Tensor

    @property
    def molecule_ids(self) -> Tuple[str, ...]:
        return self.graphs.molecule_ids

    def to(self, device: Any) -> "HierarchicalGraphBatch":
        self.graphs.to(device)
        self.motif_atom_index = self.motif_atom_index.to(device)
        self.motif_atom_ptr = self.motif_atom_ptr.to(device)
        self.motif_batch = self.motif_batch.to(device)
        self.motif_ptr = self.motif_ptr.to(device)
        self.motif_source_mask = self.motif_source_mask.to(device)
        return self
