"""Frozen Stage 1A/1B encoding for the Stage 4 candidate universe."""

from __future__ import annotations

import hashlib
from typing import Any, Mapping, Sequence

import torch
from torch import Tensor

from .motif_builder import build_hierarchical_motifs, collate_hierarchical_graphs
from .graph_builder import build_molecular_graph
from .motif_relations import build_packed_motif_relations
from ..artifact_hashing import is_sha256


EXECUTION_VERSION = "route_b_stage4_candidate_stage1ab_materialization_v1"
CHARTER_ARTIFACT = "stage4_candidate_stage1ab_graph_use_charter"
CACHE_ARTIFACT = "stage4_candidate_stage1ab_packet_cache"
PASS_STATE = "stage4_candidate_stage1ab_materialization_v1_pass"


@torch.inference_mode()
def encode_candidate_batch(
    selected_stage1b_encoder: Any,
    records: Sequence[Mapping[str, Any]],
    *,
    device: str | torch.device,
) -> tuple[Tensor, list[str]]:
    """Run the existing frozen Stage 1A -> Stage 1B path for one candidate batch."""

    if not records:
        raise ValueError("candidate packet batch must not be empty")
    graphs = []
    hashes = []
    for record in records:
        canonical = record.get("canonical_smiles")
        molecule_hash = record.get("molecule_hash")
        if (
            not isinstance(canonical, str)
            or not canonical
            or not is_sha256(molecule_hash)
            or hashlib.sha256(canonical.encode("utf-8")).hexdigest() != molecule_hash
        ):
            raise ValueError("candidate identity does not match its canonical structure")
        result = build_molecular_graph(canonical, molecule_id=molecule_hash, max_atoms=256)
        if not result.ok or result.graph is None:
            raise ValueError("candidate failed frozen Stage 1A graph construction")
        graphs.append(result.graph)
        hashes.append(molecule_hash)

    motifs = [build_hierarchical_motifs(graph) for graph in graphs]
    if any(not result.ok for result in motifs):
        raise ValueError("candidate failed frozen Stage 1B motif construction")
    hierarchy = collate_hierarchical_graphs(motifs).to(device)
    relations = build_packed_motif_relations(hierarchy).to(device)
    tokens = selected_stage1b_encoder.encode_tokens(hierarchy, relations)
    if tokens.shape != (len(records), 16, 768) or not torch.isfinite(tokens).all():
        raise FloatingPointError("candidate Stage 1B packet output is invalid")
    return tokens, hashes
