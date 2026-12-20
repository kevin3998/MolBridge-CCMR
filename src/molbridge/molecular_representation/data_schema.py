from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Dict, Optional, Tuple

try:
    import torch
    from torch import Tensor
except Exception:  # pragma: no cover - torch is required for model execution
    Tensor = Any


FORBIDDEN_INPUT_FIELDS = {"name", "role_hypothesis", "notes", "filter_rejection_reason"}


@dataclass
class MoleculeRecord:
    molecule_id: str
    formula: Optional[str] = None
    smiles: Optional[str] = None
    canonical_smiles: Optional[str] = None
    isomeric_smiles: Optional[str] = None
    pubchem_smiles: Optional[str] = None
    primary_smiles: Optional[str] = None
    molecular_weight: Optional[float] = None
    xlogp: Optional[float] = None
    tpsa: Optional[float] = None
    charge: Optional[int] = None
    source: Optional[str] = None
    functional_groups: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, row: Dict[str, Any]) -> "MoleculeRecord":
        metadata = {k: v for k, v in row.items() if k not in cls.__dataclass_fields__}
        for key in FORBIDDEN_INPUT_FIELDS:
            if key in row:
                metadata[key] = row[key]
        kwargs = {k: row.get(k) for k in cls.__dataclass_fields__ if k != "metadata"}
        kwargs["metadata"] = metadata
        return cls(**kwargs)

    def model_input_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        metadata = dict(data.pop("metadata", {}) or {})
        for field_name in FORBIDDEN_INPUT_FIELDS:
            data.pop(field_name, None)
            metadata.pop(field_name, None)
        data["metadata"] = {
            k: v for k, v in metadata.items() if k not in FORBIDDEN_INPUT_FIELDS
        }
        return data


class GraphBuildStatus(str, Enum):
    OK = "ok"
    MISSING_SMILES = "missing_smiles"
    RDKIT_UNAVAILABLE = "rdkit_unavailable"
    RDKIT_PARSE_FAILED = "rdkit_parse_failed"
    UNSUPPORTED_MULTICOMPONENT = "unsupported_multicomponent"
    UNSUPPORTED_OVERSIZED_GRAPH = "unsupported_oversized_graph"
    FEATURE_ENCODING_FAILED = "feature_encoding_failed"


@dataclass
class MolecularGraph:
    x: Tensor
    edge_index: Tensor
    edge_attr: Tensor
    molecule_id: str
    canonical_smiles: str
    net_charge: int = 0


@dataclass
class MolecularGraphBatch:
    x: Tensor
    edge_index: Tensor
    edge_attr: Tensor
    batch: Tensor
    ptr: Tensor
    molecule_ids: Tuple[str, ...]
    canonical_smiles: Tuple[str, ...]
    net_charges: Tensor

    def to(self, device: Any) -> "MolecularGraphBatch":
        """Move every tensor field while preserving molecule trace metadata."""
        self.x = self.x.to(device)
        self.edge_index = self.edge_index.to(device)
        self.edge_attr = self.edge_attr.to(device)
        self.batch = self.batch.to(device)
        self.ptr = self.ptr.to(device)
        self.net_charges = self.net_charges.to(device)
        return self


@dataclass(frozen=True)
class GraphBuildResult:
    status: GraphBuildStatus
    molecule_id: str
    graph: Optional[MolecularGraph] = None
    error: Optional[str] = None
    num_atoms: Optional[int] = None

    @property
    def ok(self) -> bool:
        return self.status is GraphBuildStatus.OK
