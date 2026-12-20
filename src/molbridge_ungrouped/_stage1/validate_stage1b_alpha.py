from __future__ import annotations

import copy
import dataclasses
import json
import platform
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import torch

from .graph_builder import build_molecular_graph
from .graph_encoder import EXPECTED_MOLECULESTM_SHA256, sha256_file
from .hierarchical_motif_builder import (
    build_hierarchical_motifs,
    collate_hierarchical_graphs,
)
from .stage1b_factory import build_stage1b_model_from_config


STAGE1B_ALPHA_FIXTURES: tuple[dict[str, str], ...] = (
    {"molecule_id": "ethanol", "smiles": "CCO"},
    {"molecule_id": "pyridine", "smiles": "c1ccncc1"},
    {"molecule_id": "ethane", "smiles": "CC"},
    {"molecule_id": "ethene", "smiles": "C=C"},
)


def _package_version(package: str) -> str:
    try:
        return version(package)
    except PackageNotFoundError:
        return "unavailable"


def _build_results(rows=STAGE1B_ALPHA_FIXTURES):
    results = []
    for row in rows:
        graph_result = build_molecular_graph(
            row["smiles"], molecule_id=row["molecule_id"]
        )
        if not graph_result.ok or graph_result.graph is None:
            raise RuntimeError(
                f"Stage 1B-alpha graph fixture failed: {row['molecule_id']}."
            )
        motif_result = build_hierarchical_motifs(graph_result.graph)
        if not motif_result.ok:
            raise RuntimeError(
                f"Stage 1B-alpha motif fixture failed: {row['molecule_id']}."
            )
        results.append(motif_result)
    return results


def _config(checkpoint_path: Path, expected_sha256: str) -> dict[str, Any]:
    return {
        "molecular_encoder": {
            "type": "moleculestm_graph_info_nce",
            "checkpoint_path": str(checkpoint_path),
            "expected_sha256": expected_sha256,
            "num_layers": 5,
            "hidden_dim": 300,
            "pooling": "mean",
            "freeze": True,
        },
        "hierarchical_bridge": {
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
        },
    }


def _max_abs(first: torch.Tensor, second: torch.Tensor) -> float:
    return float((first.detach().cpu() - second.detach().cpu()).abs().max().item())


def _rotate_equal_segments(values: torch.Tensor, ptr: torch.Tensor) -> torch.Tensor:
    lengths = ptr[1:] - ptr[:-1]
    if not torch.all(lengths == lengths[0]):
        raise ValueError("Shuffle fixture requires equal packed segment lengths.")
    return values.reshape(len(lengths), int(lengths[0]), -1).flip(0).reshape_as(values)


def run_stage1b_alpha_validation(
    *,
    checkpoint_path: str | Path,
    expected_sha256: str = EXPECTED_MOLECULESTM_SHA256,
    output_path: str | Path,
    seed: int = 17,
) -> dict[str, Any]:
    checkpoint_path = Path(checkpoint_path).expanduser().resolve()
    torch.manual_seed(seed)
    model = build_stage1b_model_from_config(_config(checkpoint_path, expected_sha256))
    model.eval()
    results = _build_results()
    batch = collate_hierarchical_graphs(results)
    with torch.no_grad():
        output = model(batch)
        repeated = model(batch)
        encoded = model.encoder(batch.graphs)
        memory = model.fusion(encoded, batch)

        changed_sources = dataclasses.replace(
            batch,
            motif_source_mask=torch.full_like(batch.motif_source_mask, 127),
        )
        source_changed_output = model(changed_sources)

    # CPU float64 is the registered reference for strict set-equivalence checks.
    double_model = copy.deepcopy(model).double().eval()
    double_results = _build_results()
    with torch.no_grad():
        double_batch = collate_hierarchical_graphs(double_results)
        double_output = double_model(double_batch)
        individual = torch.cat(
            [
                double_model(collate_hierarchical_graphs([result])).tokens
                for result in double_results
            ],
            dim=0,
        )
        first_batch = collate_hierarchical_graphs([double_results[0]])
        first_encoded = double_model.encoder(first_batch.graphs)
        first_memory = double_model.fusion(first_encoded, first_batch)
        reordered_memory = dataclasses.replace(
            first_memory,
            atom_memory=first_memory.atom_memory.flip(0),
            motif_memory=first_memory.motif_memory.flip(0),
        )
        reordered_tokens = double_model.qformer(reordered_memory).tokens
        deleted_memory = dataclasses.replace(
            first_memory,
            motif_memory=first_memory.motif_memory[:-1],
            motif_ptr=torch.tensor([0, first_memory.motif_memory.shape[0] - 1]),
        )
        deleted_tokens = double_model.qformer(deleted_memory).tokens

    pair_results = results[2:4]
    pair_batch = collate_hierarchical_graphs(pair_results)
    with torch.no_grad():
        pair_encoded = model.encoder(pair_batch.graphs)
        pair_memory = model.fusion(pair_encoded, pair_batch)
        pair_tokens = model.qformer(pair_memory).tokens
        shuffled_memory = dataclasses.replace(
            pair_memory,
            atom_memory=_rotate_equal_segments(pair_memory.atom_memory, pair_memory.atom_ptr),
            motif_memory=_rotate_equal_segments(pair_memory.motif_memory, pair_memory.motif_ptr),
            global_memory=pair_memory.global_memory.flip(0),
        )
        shuffled_tokens = model.qformer(shuffled_memory).tokens

    batch_individual_error = _max_abs(double_output.tokens, individual)
    permutation_error = _max_abs(double_output.tokens[:1], reordered_tokens)
    motif_deletion_change = _max_abs(double_output.tokens[:1, 8:14], deleted_tokens[:, 8:14])
    shuffle_change = _max_abs(pair_tokens, shuffled_tokens)
    bond_change = _max_abs(pair_tokens[0], pair_tokens[1])

    gates: dict[str, str] = {
        "encoder_frozen": "pass" if output.encoder_frozen else "fail",
        "bridge_untrained": "pass" if not output.bridge_trained else "fail",
        "fixed_token_contract": (
            "pass" if tuple(output.tokens.shape) == (4, 16, 768) else "fail"
        ),
        "deterministic_eval": "pass" if torch.equal(output.tokens, repeated.tokens) else "fail",
        "source_label_isolation": (
            "pass" if torch.equal(output.tokens, source_changed_output.tokens) else "fail"
        ),
        "batch_individual_equivalence": (
            "pass" if batch_individual_error <= 1e-6 else "fail"
        ),
        "intra_molecule_permutation_invariance": (
            "pass" if permutation_error <= 1e-6 else "fail"
        ),
        "motif_deletion_sensitivity": (
            "pass" if motif_deletion_change > 1e-7 else "fail"
        ),
        "cross_molecule_shuffle_sensitivity": (
            "pass" if shuffle_change > 1e-7 else "fail"
        ),
        "bond_perturbation_sensitivity": "pass" if bond_change > 1e-7 else "fail",
        "cpu_cuda_consistency": "pending",
    }

    cuda_comparison: dict[str, Any] = {
        "status": "pending",
        "max_abs_error": None,
        "threshold": 1e-5,
        "reason": "CUDA is not available in this environment.",
    }
    if torch.cuda.is_available():
        cuda_model = copy.deepcopy(model).to("cuda").eval()
        cuda_batch = collate_hierarchical_graphs(_build_results()).to("cuda")
        with torch.no_grad():
            cuda_tokens = cuda_model(cuda_batch).tokens
        cuda_error = _max_abs(output.tokens, cuda_tokens)
        gates["cpu_cuda_consistency"] = "pass" if cuda_error <= 1e-5 else "fail"
        cuda_comparison = {
            "status": gates["cpu_cuda_consistency"],
            "max_abs_error": cuda_error,
            "threshold": 1e-5,
            "device_name": torch.cuda.get_device_name(0),
        }

    if any(value == "fail" for value in gates.values()):
        status = "fail"
    elif gates["cpu_cuda_consistency"] == "pass":
        status = "pass"
    else:
        status = "local_pass_server_pending"

    bridge_parameters = sum(
        parameter.numel()
        for module in (model.fusion, model.qformer)
        for parameter in module.parameters()
    )
    report = {
        "schema_version": 1,
        "stage": "route_b_stage1b_alpha_hierarchical_tokens",
        "status": status,
        "seed": seed,
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "torch": torch.__version__,
            "rdkit": _package_version("rdkit"),
            "ogb": _package_version("ogb"),
            "cuda_available": torch.cuda.is_available(),
        },
        "checkpoint": {
            "path": str(checkpoint_path),
            "sha256": sha256_file(checkpoint_path),
            "encoder_provenance": dict(output.encoder_provenance),
            "bridge_parameter_count": bridge_parameters,
            "bridge_trained": output.bridge_trained,
        },
        "fixtures": [
            {
                "molecule_id": result.molecule_id,
                "num_atoms": int(result.graph.x.shape[0]) if result.graph is not None else 0,
                "num_motifs": len(result.motifs),
            }
            for result in results
        ],
        "outputs": {
            "token_shape": list(output.tokens.shape),
            "level_ids": output.level_ids.cpu().tolist(),
        },
        "comparisons": {
            "batch_individual_max_abs_error_float64": batch_individual_error,
            "permutation_max_abs_error_float64": permutation_error,
            "motif_deletion_max_abs_change": motif_deletion_change,
            "cross_molecule_shuffle_max_abs_change": shuffle_change,
            "bond_perturbation_max_abs_change": bond_change,
            "cpu_cuda": cuda_comparison,
        },
        "gates": gates,
    }
    path = Path(output_path).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report
