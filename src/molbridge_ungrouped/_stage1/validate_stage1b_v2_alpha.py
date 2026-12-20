from __future__ import annotations

import dataclasses
import json
import platform
from pathlib import Path

import torch

from .config import load_config
from .graph_builder import build_molecular_graph
from .graph_corruption import generate_valid_graph_corruption
from .graph_encoder import sha256_file
from .hierarchical_motif_builder import (
    build_hierarchical_motifs,
    collate_hierarchical_graphs,
)
from .stage1b_provenance import build_versions
from .stage1b_v2_counterfactuals import (
    apply_motif_family_deletion,
    build_motif_family_deletion,
)
from .stage1b_v2_factory import build_stage1b_v2_model_from_config
from .stage1b_v2_gates import (
    configure_formal_determinism,
    molecule_equivalence_metrics,
    tensor_content_sha256,
)
from .stage1b_v2_motif_relations import build_packed_motif_relations


PROJECT_ROOT = Path(__file__).resolve().parents[2]
STAGE1B_V2_ALPHA_FIXTURES = (
    ("ethanol", "CCO"),
    ("pyridine", "c1ccncc1"),
    ("carbamate", "CCOC(=O)N1CCN(C)CC1"),
    ("aromatic_amide", "CC(C)Oc1ccc(CCNC(=O)C)cc1"),
)


def _motif_result(molecule_id: str, smiles: str):
    graph = build_molecular_graph(smiles, molecule_id=molecule_id)
    if not graph.ok or graph.graph is None:
        raise RuntimeError(f"v2 alpha fixture graph failed: {molecule_id}")
    motifs = build_hierarchical_motifs(graph.graph)
    if not motifs.ok:
        raise RuntimeError(f"v2 alpha fixture motifs failed: {molecule_id}")
    return motifs


def _formal_config(checkpoint_path: Path, expected_sha256: str) -> dict:
    config = load_config(
        PROJECT_ROOT / "configs/molbridge/stage1b_v2_hierarchical.yaml"
    )
    config["molecular_encoder"]["checkpoint_path"] = str(checkpoint_path.resolve())
    config["molecular_encoder"]["expected_sha256"] = expected_sha256
    return config


def alpha_validation_status(
    *,
    local_pass: bool,
    cuda_status: str,
    cold_start_status: str,
) -> str:
    if not local_pass or cuda_status == "fail" or cold_start_status == "fail":
        return "fail"
    if cuda_status == "pass" and cold_start_status == "pass":
        return "pass"
    if cuda_status == "pass":
        return "server_cold_start_pending"
    return "local_pass_server_pending"


@torch.no_grad()
def run_stage1b_v2_alpha_validation(
    *,
    checkpoint_path: str | Path,
    expected_sha256: str,
    output_path: str | Path,
    seed: int = 17,
    expected_cold_start_hash: str | None = None,
) -> dict:
    checkpoint = Path(checkpoint_path).expanduser().resolve()
    if sha256_file(checkpoint) != expected_sha256:
        raise ValueError("v2 alpha checkpoint SHA256 mismatch")
    determinism = configure_formal_determinism()
    torch.manual_seed(seed)
    model = build_stage1b_v2_model_from_config(
        _formal_config(checkpoint, expected_sha256)
    ).float().eval()
    results = [_motif_result(*fixture) for fixture in STAGE1B_V2_ALPHA_FIXTURES]
    batch = collate_hierarchical_graphs(results)
    relations = build_packed_motif_relations(batch)
    first = model(batch, relations)
    repeated = model(batch, relations)
    same_process_bitwise = torch.equal(first.tokens, repeated.tokens)
    changed_sources = dataclasses.replace(
        batch,
        motif_source_mask=torch.full_like(batch.motif_source_mask, 127),
    )
    source_changed_output = model(
        changed_sources, build_packed_motif_relations(changed_sources)
    )
    source_mask_exclusion = torch.equal(first.tokens, source_changed_output.tokens)

    individual = torch.cat(
        [
            model(
                single := collate_hierarchical_graphs([result]),
                build_packed_motif_relations(single),
            ).tokens
            for result in results
        ],
        dim=0,
    )
    batch_metrics = molecule_equivalence_metrics(first.tokens, individual)
    torch.testing.assert_close(first.tokens, individual, rtol=1.3e-6, atol=1e-5)

    encoded = model.encode_graph(batch)
    memory = model.fusion(encoded, batch)
    deletion_distance = None
    deleted_target = None
    for motif_index in range(int(batch.motif_batch.shape[0])):
        plan = build_motif_family_deletion(
            batch, target_motif_index=motif_index
        )
        if not plan.eligible:
            continue
        deleted_memory, deleted_relations = apply_motif_family_deletion(
            memory, relations, plan
        )
        deleted = model.bridge(deleted_memory, deleted_relations)
        baseline_local = first.local_tokens[plan.molecule_index, 8:14]
        deleted_local = deleted.local_tokens[plan.molecule_index, 8:14]
        deletion_distance = float(
            torch.linalg.vector_norm(deleted_local - baseline_local).item()
        )
        deleted_target = motif_index
        break
    motif_deletion_sensitive = deletion_distance is not None and deletion_distance > 0

    original_graph = results[0].graph
    assert original_graph is not None
    corruption = generate_valid_graph_corruption(original_graph, max_attempts=32)
    if corruption.corrupted_graph is None:
        raise RuntimeError("v2 alpha bond perturbation fixture was not corruptible")
    corrupted_motifs = build_hierarchical_motifs(corruption.corrupted_graph)
    if not corrupted_motifs.ok:
        raise RuntimeError("v2 alpha corrupted motif construction failed")
    corrupted_batch = collate_hierarchical_graphs([corrupted_motifs])
    corrupted = model(
        corrupted_batch, build_packed_motif_relations(corrupted_batch)
    )
    bond_distance = float(
        torch.linalg.vector_norm(corrupted.tokens[0] - first.tokens[0]).item()
    )
    bond_sensitive = bond_distance > 0

    cuda_status = "not_available"
    cpu_cuda_metrics = None
    if torch.cuda.is_available():
        cuda_batch = collate_hierarchical_graphs(results).to("cuda")
        cuda_relations = build_packed_motif_relations(cuda_batch)
        cuda_model = model.to("cuda").eval()
        cuda_output = cuda_model(cuda_batch, cuda_relations).tokens.cpu()
        metrics = molecule_equivalence_metrics(first.tokens.cpu(), cuda_output)
        torch.testing.assert_close(first.tokens.cpu(), cuda_output, rtol=1.3e-6, atol=1e-5)
        cpu_cuda_metrics = {
            "relative_frobenius": metrics.relative_frobenius.tolist(),
            "global_absolute_max_diagnostic": metrics.global_absolute_max,
        }
        cuda_status = "pass"

    content_hash = tensor_content_sha256(first.tokens)
    cold_start_status = (
        "server_second_process_pending"
        if expected_cold_start_hash is None
        else "pass"
        if content_hash == expected_cold_start_hash
        else "fail"
    )
    gates = {
        "checkpoint_sha256": "pass",
        "encoder_frozen": "pass" if first.encoder_frozen else "fail",
        "bridge_untrained": "pass" if not first.bridge_trained else "fail",
        "same_process_bitwise": "pass" if same_process_bitwise else "fail",
        "source_mask_exclusion": "pass" if source_mask_exclusion else "fail",
        "batch_individual_equivalence": "pass",
        "motif_family_deletion_sensitivity": (
            "pass" if motif_deletion_sensitive else "fail"
        ),
        "bond_perturbation_sensitivity": "pass" if bond_sensitive else "fail",
        "cpu_cuda_equivalence": cuda_status,
        "cold_start_bitwise": cold_start_status,
    }
    local_required = [
        value
        for key, value in gates.items()
        if key not in {"cpu_cuda_equivalence", "cold_start_bitwise"}
    ]
    local_pass = all(value == "pass" for value in local_required)
    status = alpha_validation_status(
        local_pass=local_pass,
        cuda_status=cuda_status,
        cold_start_status=cold_start_status,
    )
    report = {
        "schema_version": 2,
        "stage": "route_b_stage1b_v2_alpha_explicit_motif_slots",
        "status": status,
        "seed": seed,
        "environment": {
            "python": platform.python_version(),
            **build_versions(),
            "determinism": determinism,
        },
        "checkpoint": {
            "path": str(checkpoint),
            "sha256": expected_sha256,
        },
        "fixtures": [name for name, _smiles in STAGE1B_V2_ALPHA_FIXTURES],
        "outputs": {
            "token_shape": list(first.tokens.shape),
            "local_token_shape": list(first.local_tokens.shape),
            "level_ids": first.level_ids.tolist(),
            "explicit_motif_count": int(first.explicit_motif_memory.shape[0]),
            "tensor_content_sha256": content_hash,
            "cold_start_reference_sha256": expected_cold_start_hash,
        },
        "diagnostics": {
            "batch_individual_relative_frobenius": (
                batch_metrics.relative_frobenius.tolist()
            ),
            "batch_individual_global_absolute_max": (
                batch_metrics.global_absolute_max
            ),
            "deleted_target_motif_index": deleted_target,
            "motif_family_deletion_l2": deletion_distance,
            "bond_perturbation_l2": bond_distance,
            "cpu_cuda": cpu_cuda_metrics,
        },
        "gates": gates,
        "data_boundary": {
            "candidate_library_read": False,
            "benchmark_registry_read": False,
            "historical_test_read": False,
            "sealed_data_read": False,
        },
    }
    destination = Path(output_path).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    temporary.replace(destination)
    return report
