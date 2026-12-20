from __future__ import annotations

import json
import platform
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

from .graph_builder import build_molecular_graph, collate_graphs
from .graph_encoder import MoleculeSTMGraphEncoder, sha256_file


STAGE1A_FIXTURES: tuple[dict[str, str], ...] = (
    {"molecule_id": "ethanol", "smiles": "CCO"},
    {"molecule_id": "ethanol_equivalent", "smiles": "C(C)O"},
    {"molecule_id": "dimethyl_ether", "smiles": "COC"},
    {"molecule_id": "ethane", "smiles": "CC"},
    {"molecule_id": "ethene", "smiles": "C=C"},
    {"molecule_id": "propane", "smiles": "CCC"},
    {"molecule_id": "cyclopropane", "smiles": "C1CC1"},
    {"molecule_id": "benzene", "smiles": "c1ccccc1"},
    {"molecule_id": "acetonitrile", "smiles": "CC#N"},
    {"molecule_id": "sodium_ion", "smiles": "[Na+]"},
)


def _package_version(package: str) -> str:
    try:
        return version(package)
    except PackageNotFoundError:
        return "unavailable"


def _build_fixture_batch(device: str | torch.device = "cpu"):
    results = [
        build_molecular_graph(row["smiles"], molecule_id=row["molecule_id"])
        for row in STAGE1A_FIXTURES
    ]
    failures = [result for result in results if not result.ok]
    if failures:
        details = "; ".join(
            f"{result.molecule_id}:{result.status.value}" for result in failures
        )
        raise RuntimeError(f"A registered Stage 1A fixture failed graph construction: {details}")
    return collate_graphs(results).to(device)


def _by_id(output, batch, molecule_id: str) -> torch.Tensor:
    index = batch.molecule_ids.index(molecule_id)
    return output.graph_embedding[index]


def _different(first: torch.Tensor, second: torch.Tensor) -> bool:
    return not torch.allclose(first, second, atol=1e-7, rtol=0)


def _encoder_output_max_abs_errors(reference, comparison) -> dict[str, float]:
    h5_error = float(
        (reference.atom_layers[-1].cpu() - comparison.atom_layers[-1].cpu())
        .abs()
        .max()
        .item()
    )
    graph_error = float(
        (reference.graph_embedding.cpu() - comparison.graph_embedding.cpu())
        .abs()
        .max()
        .item()
    )
    return {
        "h5_max_abs_error": h5_error,
        "graph_embedding_max_abs_error": graph_error,
        "max_abs_error": max(h5_error, graph_error),
    }


def _load_upstream_reference(path: str | Path) -> Mapping[str, Any]:
    payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    if not isinstance(payload, Mapping):
        raise TypeError("Upstream PyG reference must be a tensor mapping.")
    return payload


def run_stage1a_validation(
    *,
    checkpoint_path: str | Path,
    expected_sha256: str,
    output_path: str | Path,
    upstream_reference_path: str | Path | None = None,
) -> dict:
    checkpoint_path = Path(checkpoint_path).expanduser().resolve()
    encoder = MoleculeSTMGraphEncoder.from_pretrained(
        checkpoint_path,
        expected_sha256=expected_sha256,
    )
    batch = _build_fixture_batch("cpu")
    with torch.no_grad():
        first = encoder(batch)
        repeated = encoder(batch)

    gates: dict[str, str] = {
        "checkpoint_sha256": "pass",
        "strict_state_dict_load": "pass",
        "pretrained_provenance": (
            "pass" if first.loaded_from_pretrained and first.encoder_frozen else "fail"
        ),
        "six_atom_layers": "pass" if len(first.atom_layers) == 6 else "fail",
        "deterministic": (
            "pass"
            if all(torch.equal(a, b) for a, b in zip(first.atom_layers, repeated.atom_layers))
            and torch.equal(first.graph_embedding, repeated.graph_embedding)
            else "fail"
        ),
        "canonical_smiles_equivalence": (
            "pass"
            if batch.canonical_smiles[0] == batch.canonical_smiles[1]
            and torch.equal(_by_id(first, batch, "ethanol"), _by_id(first, batch, "ethanol_equivalent"))
            else "fail"
        ),
        "bond_perturbation_sensitivity": (
            "pass"
            if _different(_by_id(first, batch, "ethane"), _by_id(first, batch, "ethene"))
            else "fail"
        ),
        "topology_perturbation_sensitivity": (
            "pass"
            if _different(_by_id(first, batch, "propane"), _by_id(first, batch, "cyclopropane"))
            else "fail"
        ),
        "isomer_sensitivity": (
            "pass"
            if _different(_by_id(first, batch, "ethanol"), _by_id(first, batch, "dimethyl_ether"))
            else "fail"
        ),
        "upstream_pyg_parity": "pending",
        "cpu_cuda_consistency": "pending",
    }

    upstream_comparison: dict[str, Any] = {
        "status": "pending",
        "h5_max_abs_error": None,
        "graph_embedding_max_abs_error": None,
        "threshold": 1e-6,
    }
    if upstream_reference_path is not None:
        reference = _load_upstream_reference(upstream_reference_path)
        expected_ids = tuple(reference.get("molecule_ids", ()))
        if expected_ids != batch.molecule_ids:
            raise ValueError(
                "Upstream PyG reference molecule order does not match Stage 1A fixtures."
            )
        h5_error = float(
            (first.atom_layers[-1].cpu() - reference["h5"].cpu()).abs().max().item()
        )
        graph_error = float(
            (first.graph_embedding.cpu() - reference["graph_embedding"].cpu())
            .abs()
            .max()
            .item()
        )
        parity_pass = h5_error <= 1e-6 and graph_error <= 1e-6
        gates["upstream_pyg_parity"] = "pass" if parity_pass else "fail"
        upstream_comparison = {
            "status": gates["upstream_pyg_parity"],
            "h5_max_abs_error": h5_error,
            "graph_embedding_max_abs_error": graph_error,
            "threshold": 1e-6,
            "reference_path": str(Path(upstream_reference_path).resolve()),
        }

    cuda_comparison: dict[str, Any] = {
        "status": "pending",
        "h5_max_abs_error": None,
        "graph_embedding_max_abs_error": None,
        "max_abs_error": None,
        "threshold": 1e-5,
        "reason": "CUDA is not available in this environment.",
    }
    if torch.cuda.is_available():
        cuda_encoder = MoleculeSTMGraphEncoder.from_pretrained(
            checkpoint_path,
            expected_sha256=expected_sha256,
        ).to("cuda")
        cuda_batch = _build_fixture_batch("cuda")
        with torch.no_grad():
            cuda_output = cuda_encoder(cuda_batch)
        cuda_errors = _encoder_output_max_abs_errors(first, cuda_output)
        cuda_pass = cuda_errors["max_abs_error"] <= 1e-5
        gates["cpu_cuda_consistency"] = "pass" if cuda_pass else "fail"
        cuda_comparison = {
            "status": gates["cpu_cuda_consistency"],
            **cuda_errors,
            "threshold": 1e-5,
            "device_name": torch.cuda.get_device_name(0),
        }

    local_gate_names = (
        "checkpoint_sha256",
        "strict_state_dict_load",
        "pretrained_provenance",
        "six_atom_layers",
        "deterministic",
        "canonical_smiles_equivalence",
        "bond_perturbation_sensitivity",
        "topology_perturbation_sensitivity",
        "isomer_sensitivity",
    )
    if any(gates[name] == "fail" for name in gates):
        status = "fail"
    elif all(gates[name] == "pass" for name in local_gate_names) and all(
        gates[name] == "pass"
        for name in ("upstream_pyg_parity", "cpu_cuda_consistency")
    ):
        status = "pass"
    else:
        status = "local_pass_server_pending"

    total_parameters = sum(parameter.numel() for parameter in encoder.parameters())
    trainable_parameters = sum(
        parameter.numel() for parameter in encoder.parameters() if parameter.requires_grad
    )
    report = {
        "schema_version": 1,
        "stage": "route_b_stage1a_moleculestm_encoder",
        "status": status,
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "torch": torch.__version__,
            "rdkit": _package_version("rdkit"),
            "ogb": _package_version("ogb"),
            "cuda_available": torch.cuda.is_available(),
            "cuda_runtime": torch.version.cuda,
        },
        "checkpoint": {
            "path": str(checkpoint_path),
            "sha256": sha256_file(checkpoint_path),
            "provenance": dict(encoder.checkpoint_provenance),
            "strict_load": {"missing_keys": [], "unexpected_keys": []},
            "parameter_count": total_parameters,
            "trainable_parameter_count": trainable_parameters,
        },
        "fixtures": [
            {
                "molecule_id": row["molecule_id"],
                "canonical_smiles": batch.canonical_smiles[index],
                "num_atoms": int(batch.ptr[index + 1] - batch.ptr[index]),
            }
            for index, row in enumerate(STAGE1A_FIXTURES)
        ],
        "outputs": {
            "atom_layer_shapes": [list(layer.shape) for layer in first.atom_layers],
            "graph_embedding_shape": list(first.graph_embedding.shape),
            "graph_ptr": first.graph_ptr.cpu().tolist(),
        },
        "comparisons": {
            "upstream_pyg": upstream_comparison,
            "cpu_cuda": cuda_comparison,
        },
        "gates": gates,
    }
    output_path = Path(output_path).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def export_stage1a_reference_payload(
    encoder: MoleculeSTMGraphEncoder,
    *,
    output_path: str | Path,
) -> Path:
    """Persist only fixed-fixture tensors for independent upstream comparison."""
    batch = _build_fixture_batch("cpu")
    encoder.eval()
    with torch.no_grad():
        output = encoder(batch)
    path = Path(output_path).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "molecule_ids": batch.molecule_ids,
            "h5": output.atom_layers[-1].cpu(),
            "graph_embedding": output.graph_embedding.cpu(),
        },
        path,
    )
    return path
