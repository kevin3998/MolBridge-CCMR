from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Tuple

import torch
import torch.nn.functional as F
from ogb.graphproppred.mol_encoder import AtomEncoder, BondEncoder
from torch import Tensor, nn

from ..data_schema import MolecularGraphBatch
from ..encoder_base import BaseMolecularEncoder


MOLECULESTM_REPO_ID = "chao1224/MoleculeSTM"
MOLECULESTM_REVISION = "b87b4de"
MOLECULESTM_FILENAME = (
    "pretrained_MoleculeSTM/"
    "SciBERT-Graph-3e-5-1-1e-4-1-InfoNCE-0.1-32-32/"
    "molecule_model.pth"
)
EXPECTED_MOLECULESTM_SHA256 = (
    "c1603ca331c30e9448107fdf3a6d2ca92635e84443de4ae8e48e4d6fa90ac1a2"
)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class MoleculeSTMGINConv(nn.Module):
    """Pure-PyTorch equivalent of MoleculeSTM's edge-aware PyG GINConv."""

    def __init__(self, emb_dim: int):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(emb_dim, 2 * emb_dim),
            nn.BatchNorm1d(2 * emb_dim),
            nn.ReLU(),
            nn.Linear(2 * emb_dim, emb_dim),
        )
        self.eps = nn.Parameter(torch.tensor([0.0]))
        self.bond_encoder = BondEncoder(emb_dim=emb_dim)

    def forward(self, x: Tensor, edge_index: Tensor, edge_attr: Tensor) -> Tensor:
        aggregated = torch.zeros_like(x)
        if edge_index.numel():
            source, destination = edge_index
            encoded_edges = self.bond_encoder(edge_attr)
            messages = F.relu(x[source] + encoded_edges)
            aggregated.index_add_(0, destination, messages)
        return self.mlp((1 + self.eps) * x + aggregated)


class MoleculeSTMNodeGNN(nn.Module):
    def __init__(self, num_layer: int = 5, emb_dim: int = 300):
        super().__init__()
        if num_layer < 2:
            raise ValueError("MoleculeSTM requires at least two GNN layers.")
        self.num_layer = num_layer
        self.emb_dim = emb_dim
        self.atom_encoder = AtomEncoder(emb_dim=emb_dim)
        self.gnns = nn.ModuleList(
            [MoleculeSTMGINConv(emb_dim=emb_dim) for _ in range(num_layer)]
        )
        self.batch_norms = nn.ModuleList(
            [nn.BatchNorm1d(emb_dim) for _ in range(num_layer)]
        )

    def forward(self, x: Tensor, edge_index: Tensor, edge_attr: Tensor) -> Tuple[Tensor, ...]:
        layers: list[Tensor] = [self.atom_encoder(x)]
        for layer_index, (gnn, batch_norm) in enumerate(zip(self.gnns, self.batch_norms)):
            hidden = batch_norm(gnn(layers[-1], edge_index, edge_attr))
            if layer_index != self.num_layer - 1:
                hidden = F.relu(hidden)
            layers.append(hidden)
        return tuple(layers)


@dataclass(frozen=True)
class MoleculeSTMEncoderOutput:
    atom_layers: Tuple[Tensor, ...]
    graph_embedding: Tensor
    atom_batch: Tensor
    graph_ptr: Tensor
    checkpoint_provenance: Mapping[str, Any]
    encoder_frozen: bool
    loaded_from_pretrained: bool

    @property
    def pooled_embedding(self) -> Tensor:
        return self.graph_embedding


class MoleculeSTMGraphEncoder(BaseMolecularEncoder):
    """Checkpoint-compatible five-layer MoleculeSTM graph encoder."""

    def __init__(self, num_layer: int = 5, emb_dim: int = 300):
        super().__init__()
        if num_layer != 5 or emb_dim != 300:
            raise ValueError("The formal MoleculeSTM checkpoint requires 5 layers and emb_dim=300.")
        self.molecule_node_model = MoleculeSTMNodeGNN(num_layer=num_layer, emb_dim=emb_dim)
        # Present in the official state dict; retained solely for strict compatibility.
        self.graph_pred_linear = nn.Linear(emb_dim, 1)
        self.loaded_from_pretrained = False
        self.checkpoint_provenance: dict[str, Any] = {}

    @property
    def encoder_frozen(self) -> bool:
        parameters = tuple(self.parameters())
        return bool(parameters) and all(not parameter.requires_grad for parameter in parameters)

    @classmethod
    def from_pretrained(
        cls,
        checkpoint_path: str | Path,
        *,
        expected_sha256: str = EXPECTED_MOLECULESTM_SHA256,
    ) -> "MoleculeSTMGraphEncoder":
        path = Path(checkpoint_path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"MoleculeSTM checkpoint does not exist: {path}")
        actual_sha256 = sha256_file(path)
        if actual_sha256.lower() != expected_sha256.lower():
            raise ValueError(
                "MoleculeSTM checkpoint SHA256 mismatch: "
                f"expected {expected_sha256}, got {actual_sha256}."
            )
        state_dict = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(state_dict, Mapping):
            raise TypeError("MoleculeSTM checkpoint must contain a state-dict mapping.")

        encoder = cls()
        encoder.load_state_dict(state_dict, strict=True)
        encoder.loaded_from_pretrained = True
        encoder.checkpoint_provenance = {
            "repo_id": MOLECULESTM_REPO_ID,
            "revision": MOLECULESTM_REVISION,
            "filename": MOLECULESTM_FILENAME,
            "path": str(path),
            "sha256": actual_sha256,
        }
        for parameter in encoder.parameters():
            parameter.requires_grad = False
        encoder.eval()
        return encoder

    def forward(self, graph: MolecularGraphBatch | Mapping[str, Any]) -> MoleculeSTMEncoderOutput:
        if isinstance(graph, Mapping):
            graph = graph["graphs"]
        if not isinstance(graph, MolecularGraphBatch):
            raise TypeError("MoleculeSTMGraphEncoder requires a MolecularGraphBatch.")

        atom_layers = self.molecule_node_model(graph.x, graph.edge_index, graph.edge_attr)
        last_layer = atom_layers[-1]
        num_graphs = len(graph.molecule_ids)
        graph_embedding = last_layer.new_zeros((num_graphs, last_layer.shape[-1]))
        graph_embedding.index_add_(0, graph.batch, last_layer)
        counts = torch.bincount(graph.batch, minlength=num_graphs).clamp_min(1)
        graph_embedding = graph_embedding / counts.to(last_layer.dtype).unsqueeze(-1)
        return MoleculeSTMEncoderOutput(
            atom_layers=atom_layers,
            graph_embedding=graph_embedding,
            atom_batch=graph.batch,
            graph_ptr=graph.ptr,
            checkpoint_provenance=dict(self.checkpoint_provenance),
            encoder_frozen=self.encoder_frozen,
            loaded_from_pretrained=self.loaded_from_pretrained,
        )


class RandomGraphEncoderBaseline(MoleculeSTMGraphEncoder):
    """Explicit random-init ablation; never accepted as a formal encoder."""

    def __init__(self):
        super().__init__()
        self.loaded_from_pretrained = False
        self.checkpoint_provenance = {"baseline": "random_graph_ablation"}


def build_graph_encoder_from_config(config: Mapping[str, Any]) -> MoleculeSTMGraphEncoder:
    """Construct a graph encoder without allowing random weights to look formal."""
    encoder_type = config.get("type")
    if encoder_type == "graph":
        raise ValueError(
            "Legacy molecular_encoder.type='graph' is disabled; migrate to "
            "'moleculestm_graph_info_nce' or explicitly select 'random_graph_ablation'."
        )
    if encoder_type == "random_graph_ablation":
        return RandomGraphEncoderBaseline()
    if encoder_type != "moleculestm_graph_info_nce":
        raise ValueError(f"Unsupported graph encoder type: {encoder_type!r}.")

    required_settings = {
        "num_layers": 5,
        "hidden_dim": 300,
        "pooling": "mean",
        "freeze": True,
    }
    for field, expected in required_settings.items():
        actual = config.get(field)
        if actual != expected:
            raise ValueError(
                f"Formal MoleculeSTM config requires {field}={expected!r}; got {actual!r}."
            )
    checkpoint_path = config.get("checkpoint_path")
    if not checkpoint_path:
        raise ValueError("Formal MoleculeSTM config requires checkpoint_path.")
    expected_sha256 = config.get("expected_sha256", EXPECTED_MOLECULESTM_SHA256)
    encoder = MoleculeSTMGraphEncoder.from_pretrained(
        checkpoint_path,
        expected_sha256=str(expected_sha256),
    )
    if not encoder.loaded_from_pretrained or not encoder.encoder_frozen:
        raise RuntimeError("Formal MoleculeSTM encoder failed provenance/freeze validation.")
    return encoder
