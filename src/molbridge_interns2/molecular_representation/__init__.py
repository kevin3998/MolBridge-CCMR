"""Backend-neutral molecular graph and hierarchical packet representation."""

from .factory import FORMAL_V2_CONTRACT, build_stage1b_v2_model_from_config
from .graph_builder import build_molecular_graph, collate_graphs
from .graph_encoder import (
    MoleculeSTMEncoderOutput,
    MoleculeSTMGraphEncoder,
    RandomGraphEncoderBaseline,
    build_graph_encoder_from_config,
)
from .hierarchical_encoder import (
    Stage1BV2GraphTokenModel,
    Stage1BV2HierarchicalBridge,
    Stage1BV2HierarchicalFusion,
    Stage1BV2Memory,
    Stage1BV2TokenOutput,
)
from .motif_builder import build_hierarchical_motifs, collate_hierarchical_graphs
from .motif_relations import build_packed_motif_relations

IMPLEMENTATION_STATUS = "frozen_graph_to_hierarchical_packet"

__all__ = [
    "FORMAL_V2_CONTRACT",
    "IMPLEMENTATION_STATUS",
    "MoleculeSTMEncoderOutput",
    "MoleculeSTMGraphEncoder",
    "RandomGraphEncoderBaseline",
    "Stage1BV2GraphTokenModel",
    "Stage1BV2HierarchicalBridge",
    "Stage1BV2HierarchicalFusion",
    "Stage1BV2Memory",
    "Stage1BV2TokenOutput",
    "build_graph_encoder_from_config",
    "build_hierarchical_motifs",
    "build_molecular_graph",
    "build_packed_motif_relations",
    "build_stage1b_v2_model_from_config",
    "collate_graphs",
    "collate_hierarchical_graphs",
]
