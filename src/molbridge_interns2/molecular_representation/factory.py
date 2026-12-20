from __future__ import annotations

from typing import Any, Mapping

from .graph_encoder import build_graph_encoder_from_config
from .hierarchical_encoder import (
    Stage1BV2GraphTokenModel,
    Stage1BV2HierarchicalBridge,
    Stage1BV2HierarchicalFusion,
)


FORMAL_V2_CONTRACT: Mapping[str, Mapping[str, Any]] = {
    "architecture": {
        "hidden_dim": 768,
        "attention_heads": 12,
        "ffn_dim": 3072,
        "dropout": 0.1,
        "local_layers": 3,
        "relation_layers": 1,
        "cross_level_layers": 1,
        "cross_level_gate_initial": 0.1,
    },
    "queries": {"atom": 8, "motif": 6, "global": 2},
    "fusion": {
        "input_dim": 300,
        "output_dim": 768,
        "encoder_states": 6,
        "motif_pooling": ["mean", "max"],
        "global_pooling": ["mean", "max"],
    },
    "motif": {
        "max_motifs": 512,
        "truncate": False,
        "relation_features": [
            "jaccard_overlap",
            "bond_adjacent",
            "left_contains_right",
            "right_contains_left",
        ],
        "source_mask_is_model_input": False,
        "target_window_size": 6,
        "target_window_schedule": "canonical_hash_epoch_rotation",
        "slot_contrastive_temperature": 0.1,
    },
    "output": {
        "token_count": 16,
        "hidden_dim": 768,
        "level_order": ["atom", "motif", "global"],
    },
}


def _validate_formal_contract(config: Mapping[str, Any]) -> None:
    for section_name, expected_fields in FORMAL_V2_CONTRACT.items():
        section = config.get(section_name)
        if not isinstance(section, Mapping):
            raise ValueError(f"Stage 1B-v2 config requires {section_name}")
        for field, expected in expected_fields.items():
            actual = section.get(field)
            if actual != expected:
                raise ValueError(
                    f"Formal Stage 1B-v2 requires "
                    f"{section_name}.{field}={expected!r}; got {actual!r}"
                )


def build_stage1b_v2_model_from_config(
    config: Mapping[str, Any],
) -> Stage1BV2GraphTokenModel:
    """Strictly build the preregistered Stage 1B-v2 model."""

    _validate_formal_contract(config)
    encoder_config = config.get("molecular_encoder")
    if not isinstance(encoder_config, Mapping):
        raise ValueError("Stage 1B-v2 config requires molecular_encoder")
    encoder = build_graph_encoder_from_config(encoder_config)
    architecture = config["architecture"]
    fusion_config = config["fusion"]
    queries = config["queries"]
    fusion = Stage1BV2HierarchicalFusion(
        input_dim=int(fusion_config["input_dim"]),
        hidden_dim=int(fusion_config["output_dim"]),
        num_encoder_states=int(fusion_config["encoder_states"]),
    )
    bridge = Stage1BV2HierarchicalBridge(
        hidden_dim=int(architecture["hidden_dim"]),
        num_heads=int(architecture["attention_heads"]),
        ffn_dim=int(architecture["ffn_dim"]),
        local_layers=int(architecture["local_layers"]),
        relation_layers=int(architecture["relation_layers"]),
        cross_level_layers=int(architecture["cross_level_layers"]),
        dropout=float(architecture["dropout"]),
        atom_queries=int(queries["atom"]),
        motif_queries=int(queries["motif"]),
        global_queries=int(queries["global"]),
        cross_level_gate_initial=float(
            architecture["cross_level_gate_initial"]
        ),
    )
    return Stage1BV2GraphTokenModel(encoder, fusion, bridge)
