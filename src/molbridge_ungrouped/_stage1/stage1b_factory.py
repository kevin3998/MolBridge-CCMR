from __future__ import annotations

from typing import Any, Mapping

from .graph_encoder import build_graph_encoder_from_config
from .hierarchical_fusion import LayerwiseHierarchicalFusion
from .level_qformer import HierarchicalGraphTokenModel, LevelAwareQFormer


FORMAL_ALPHA_BRIDGE_SETTINGS: Mapping[str, Any] = {
    "input_dim": 300,
    "output_dim": 768,
    "encoder_states": 6,
    "max_motifs": 512,
    "qformer_layers": 4,
    "attention_heads": 12,
    "ffn_dim": 3072,
    "dropout": 0.1,
    "atom_queries": 8,
    "motif_queries": 6,
    "global_queries": 2,
    "bridge_trained": False,
}


def _validate_formal_alpha_bridge_config(config: Mapping[str, Any]) -> None:
    for field, expected in FORMAL_ALPHA_BRIDGE_SETTINGS.items():
        actual = config.get(field)
        if actual != expected:
            raise ValueError(
                f"Formal Stage 1B-alpha config requires {field}={expected!r}; got {actual!r}."
            )


def build_stage1b_model_from_config(
    config: Mapping[str, Any],
) -> HierarchicalGraphTokenModel:
    encoder_config = config.get("molecular_encoder")
    bridge_config = config.get("hierarchical_bridge")
    if not isinstance(encoder_config, Mapping):
        raise ValueError("Stage 1B config requires molecular_encoder settings.")
    if not isinstance(bridge_config, Mapping):
        raise ValueError("Stage 1B config requires hierarchical_bridge settings.")
    _validate_formal_alpha_bridge_config(bridge_config)
    encoder = build_graph_encoder_from_config(encoder_config)
    fusion = LayerwiseHierarchicalFusion(
        input_dim=int(bridge_config["input_dim"]),
        output_dim=int(bridge_config["output_dim"]),
        num_encoder_layers=int(bridge_config["encoder_states"]),
    )
    qformer = LevelAwareQFormer(
        hidden_dim=int(bridge_config["output_dim"]),
        num_layers=int(bridge_config["qformer_layers"]),
        num_heads=int(bridge_config["attention_heads"]),
        ffn_dim=int(bridge_config["ffn_dim"]),
        dropout=float(bridge_config["dropout"]),
        atom_queries=int(bridge_config["atom_queries"]),
        motif_queries=int(bridge_config["motif_queries"]),
        global_queries=int(bridge_config["global_queries"]),
    )
    return HierarchicalGraphTokenModel(encoder, fusion, qformer)
