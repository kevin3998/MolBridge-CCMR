from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import torch

from .graph_encoder import EXPECTED_MOLECULESTM_SHA256, sha256_file
from .validate_stage1a import _build_fixture_batch


def _load_official_module(moleculestm_repo: Path):
    source = moleculestm_repo / "MoleculeSTM" / "models" / "molecule_gnn_model.py"
    if not source.is_file():
        raise FileNotFoundError(f"Official MoleculeSTM GNN source was not found: {source}")
    spec = importlib.util.spec_from_file_location("official_moleculestm_gnn", source)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load the official MoleculeSTM module: {source}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(spec.name, None)
        raise
    return module


def export_upstream_pyg_reference(
    *,
    checkpoint_path: str | Path,
    moleculestm_repo: str | Path,
    output_path: str | Path,
    expected_sha256: str = EXPECTED_MOLECULESTM_SHA256,
) -> dict:
    checkpoint_path = Path(checkpoint_path).expanduser().resolve()
    repo_path = Path(moleculestm_repo).expanduser().resolve()
    actual_sha = sha256_file(checkpoint_path)
    if actual_sha.lower() != expected_sha256.lower():
        raise ValueError(
            f"Official reference checkpoint SHA256 mismatch: expected {expected_sha256}, got {actual_sha}."
        )
    official = _load_official_module(repo_path)
    node_model = official.GNN(
        num_layer=5,
        emb_dim=300,
        JK="last",
        drop_ratio=0.0,
        gnn_type="gin",
    )
    model = official.GNN_graphpred(
        num_layer=5,
        emb_dim=300,
        num_tasks=1,
        JK="last",
        graph_pooling="mean",
        molecule_node_model=node_model,
    )
    state_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    incompatible = model.load_state_dict(state_dict, strict=True)
    model.eval()
    batch = _build_fixture_batch("cpu")
    with torch.no_grad():
        h5 = model.molecule_node_model(batch.x, batch.edge_index, batch.edge_attr)
        graph_embedding, _ = model(
            batch.x,
            batch.edge_index,
            batch.edge_attr,
            batch.batch,
        )

    output_path = Path(output_path).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "molecule_ids": batch.molecule_ids,
            "h5": h5.cpu(),
            "graph_embedding": graph_embedding.cpu(),
        },
        output_path,
    )
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repo_path,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    report = {
        "source": "official MoleculeSTM PyG implementation",
        "moleculestm_repo": str(repo_path),
        "moleculestm_commit": commit,
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_sha256": actual_sha,
        "reference_path": str(output_path),
        "missing_keys": list(incompatible.missing_keys),
        "unexpected_keys": list(incompatible.unexpected_keys),
        "h5_shape": list(h5.shape),
        "graph_embedding_shape": list(graph_embedding.shape),
    }
    output_path.with_suffix(".json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return report
