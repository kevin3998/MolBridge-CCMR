"""Offline-only target-system structure artifacts and Stage 1B encoding."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Mapping, Sequence

import torch
from torch import Tensor

from ..molecular_representation.motif_builder import build_hierarchical_motifs, collate_hierarchical_graphs
from ..molecular_representation.graph_builder import build_molecular_graph
from ..molecular_representation.motif_relations import build_packed_motif_relations
from ..artifact_hashing import canonical_json_sha256, is_sha256

try:
    from rdkit import Chem
except Exception:  # pragma: no cover
    Chem = None


@dataclass(frozen=True)
class ContextStructureSource:
    identity_id: str
    canonical_smiles: str
    source_inchi_key: str
    formal_charge: int
    authoritative_url: str
    source_component_selector: str = "whole_record"


def build_context_structure_artifacts(
    records: Sequence[ContextStructureSource],
) -> dict[str, object]:
    if {record.identity_id for record in records} != {"dme", "tte", "fsi_anion"}:
        raise ValueError("Stage 3 v1 requires exactly DME, TTE, and FSI structures")
    artifacts = []
    for record in sorted(records, key=lambda value: value.identity_id):
        if (
            not record.source_inchi_key
            or not record.authoritative_url.startswith("https://pubchem.ncbi.nlm.nih.gov/")
            or record.source_component_selector not in {"whole_record", "anion_component"}
            or (record.identity_id == "fsi_anion") != (record.source_component_selector == "anion_component")
        ):
            raise ValueError("context structure authoritative source binding is invalid")
        graph_result = build_molecular_graph(
            record.canonical_smiles, molecule_id=record.identity_id
        )
        if not graph_result.ok or graph_result.graph is None:
            raise ValueError(f"context structure failed graph construction: {record.identity_id}")
        graph = graph_result.graph
        if graph.net_charge != record.formal_charge:
            raise ValueError(f"context structure charge mismatch: {record.identity_id}")
        graph_identity = {
            "canonical_smiles": graph.canonical_smiles,
            "net_charge": graph.net_charge,
            "atom_features_sha256": canonical_json_sha256(graph.x.tolist()),
            "edge_index_sha256": canonical_json_sha256(graph.edge_index.tolist()),
            "edge_features_sha256": canonical_json_sha256(graph.edge_attr.tolist()),
        }
        artifacts.append(
            {
                **asdict(record),
                "graph_identity": graph_identity,
                "artifact_sha256": canonical_json_sha256(graph_identity),
            }
        )
    return {
        "schema_version": 1,
        "execution_version": "route_b_stage3_chemdfm_native_context_v1",
        "artifact_type": "stage3_v1_offline_context_structure_sources",
        "diagnostic_reference_payload": True,
        "formal_hybrid_payload": False,
        "records": artifacts,
        "records_sha256": canonical_json_sha256(artifacts),
    }


@torch.inference_mode()
def encode_context_structure_packets(
    selected_stage1b_encoder,
    structure_artifact: Mapping[str, object],
    *,
    device: str | torch.device,
) -> tuple[dict[str, Tensor], dict[str, object]]:
    records = structure_artifact.get("records")
    if not isinstance(records, list) or len(records) != 3:
        raise ValueError("context structure artifact is invalid")
    graphs = []
    identities = []
    artifact_hashes = []
    for record in records:
        if not isinstance(record, Mapping) or not is_sha256(record.get("artifact_sha256")):
            raise ValueError("context structure record identity is invalid")
        result = build_molecular_graph(
            str(record.get("canonical_smiles")), molecule_id=str(record.get("identity_id"))
        )
        if not result.ok or result.graph is None:
            raise ValueError("context structure graph reconstruction failed")
        expected_graph = record.get("graph_identity")
        actual_graph = {
            "canonical_smiles": result.graph.canonical_smiles,
            "net_charge": result.graph.net_charge,
            "atom_features_sha256": canonical_json_sha256(result.graph.x.tolist()),
            "edge_index_sha256": canonical_json_sha256(result.graph.edge_index.tolist()),
            "edge_features_sha256": canonical_json_sha256(result.graph.edge_attr.tolist()),
        }
        if actual_graph != expected_graph or canonical_json_sha256(actual_graph) != record["artifact_sha256"]:
            raise ValueError("context structure graph provenance mismatch")
        graphs.append(result.graph)
        identities.append(str(record["identity_id"]))
        artifact_hashes.append(str(record["artifact_sha256"]))
    motif_results = [build_hierarchical_motifs(graph) for graph in graphs]
    if any(not result.ok for result in motif_results):
        raise ValueError("context structure motif construction failed")
    hierarchy = collate_hierarchical_graphs(motif_results).to(device)
    relations = build_packed_motif_relations(hierarchy).to(device)
    tokens = selected_stage1b_encoder.encode_tokens(hierarchy, relations)
    if tokens.shape != (3, 16, 768) or not torch.isfinite(tokens).all():
        raise FloatingPointError("context Stage 1B packets are invalid")
    packet_map = {
        artifact: tokens[index].clone()
        for index, artifact in enumerate(artifact_hashes)
    }
    manifest = {
        "schema_version": 1,
        "execution_version": "route_b_stage3_chemdfm_native_context_v1",
        "artifact_type": "stage3_v1_context_packet_cache",
        "record_count": 3,
        "identities": identities,
        "artifact_sha256s": artifact_hashes,
        "tensor_shape": [3, 16, 768],
        "dtype": "float32",
        "finite": True,
        "descriptor_sidecar_loaded": False,
        "trainable_parameters": 0,
    }
    return packet_map, manifest


@torch.inference_mode()
def encode_reindexed_probe_packets(
    selected_stage1b_encoder,
    canonical_smiles: Sequence[str],
    molecule_hashes: Sequence[str],
    *,
    device: str | torch.device,
    batch_size: int = 16,
) -> Tensor:
    """Rebuild equivalent graphs from noncanonical atom roots and encode them."""

    if Chem is None or len(canonical_smiles) != len(molecule_hashes) or not canonical_smiles:
        raise ValueError("probe graph reindex inputs are invalid")
    if any(not is_sha256(value) for value in molecule_hashes) or batch_size <= 0:
        raise ValueError("probe graph reindex identities or batch size are invalid")
    outputs = []
    for start in range(0, len(canonical_smiles), batch_size):
        graphs = []
        for smiles, identity in zip(
            canonical_smiles[start : start + batch_size],
            molecule_hashes[start : start + batch_size],
        ):
            molecule = Chem.MolFromSmiles(smiles)
            if molecule is None:
                raise ValueError("probe graph reindex SMILES failed to parse")
            original = build_molecular_graph(smiles, molecule_id=identity)
            if not original.ok or original.graph is None:
                raise ValueError(f"probe source graph reconstruction failed: {identity}")
            root = int(identity[:8], 16) % molecule.GetNumAtoms()
            order = list(range(molecule.GetNumAtoms()))
            order = order[root:] + order[:root]
            renumbered = Chem.RenumberAtoms(molecule, order)
            reindexed = Chem.MolToSmiles(
                renumbered, canonical=True, isomericSmiles=True
            )
            result = build_molecular_graph(reindexed, molecule_id=identity)
            if (
                not result.ok
                or result.graph is None
                or result.graph.canonical_smiles != original.graph.canonical_smiles
                or result.graph.net_charge != original.graph.net_charge
                or not torch.equal(result.graph.x, original.graph.x)
                or not torch.equal(result.graph.edge_index, original.graph.edge_index)
                or not torch.equal(result.graph.edge_attr, original.graph.edge_attr)
            ):
                raise ValueError(f"probe graph reindex changed graph identity: {identity}")
            graphs.append(result.graph)
        motifs = [build_hierarchical_motifs(graph) for graph in graphs]
        if any(not result.ok for result in motifs):
            raise ValueError("probe graph reindex motif construction failed")
        hierarchy = collate_hierarchical_graphs(motifs).to(device)
        relations = build_packed_motif_relations(hierarchy).to(device)
        outputs.append(selected_stage1b_encoder.encode_tokens(hierarchy, relations))
    result = torch.cat(outputs)
    if result.shape != (len(canonical_smiles), 16, 768) or not torch.isfinite(result).all():
        raise FloatingPointError("reindexed probe Stage 1B packets are invalid")
    return result
