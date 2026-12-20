from __future__ import annotations

import csv
import hashlib
import json
import subprocess
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import torch
from rdkit.Chem.Scaffolds import MurckoScaffold

from .graph_builder import build_molecular_graph
from .graph_corruption import generate_valid_graph_corruption
from .graph_encoder import sha256_file
from .hierarchical_motif_builder import build_hierarchical_motifs
from .moses_sealed_provision import MOSES_SOURCE_SHA256, MOSES_SOURCE_SIZE
from .stage1b_structure_targets import build_structure_targets
from .zinc250k_preprocess import PreparedZincRecord, serialize_prepared_record
from .stage1b_v2_optimized_data import (
    OPTIMIZED_EXECUTION_VERSION,
    attach_static_execution_fields,
    static_field_registry_hash,
)


@dataclass(frozen=True)
class HistoricalStructureExclusions:
    structure_hashes: set[str]
    scaffolds: set[str]


@dataclass(frozen=True)
class MosesSelectionRecord:
    source_row_index: int
    canonical_smiles: str
    structure_hash: str
    scaffold: str


@dataclass(frozen=True)
class MosesSelectionResult:
    records: tuple[MosesSelectionRecord, ...]
    counts: dict[str, int]
    selection_hash: str


def _canonical_json(payload: dict) -> bytes:
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def authorize_sealed_open(
    gate_artifact_path: str | Path,
    *,
    expected_artifact_sha256: str,
    require_clean_worktree: bool = True,
    repo_root: str | Path | None = None,
    opened_receipt_path: str | Path | None = None,
) -> dict:
    """Authorize, but do not itself parse, the one-time sealed evaluation pool."""

    path = Path(gate_artifact_path).expanduser().resolve()
    artifact = json.loads(path.read_text(encoding="utf-8"))
    recorded_digest = artifact.pop("artifact_sha256", None)
    actual_digest = hashlib.sha256(_canonical_json(artifact)).hexdigest()
    if recorded_digest != actual_digest or actual_digest != expected_artifact_sha256:
        raise ValueError("gate calibration artifact hash mismatch")
    if artifact.get("dataset_role") != "development_calibration_only":
        raise ValueError("sealed evaluation requires development-only calibration")
    if artifact.get("status") != "pass":
        raise ValueError("sealed evaluation gate calibration did not pass")
    if artifact.get("sealed_data_opened") is not False:
        raise ValueError("gate artifact indicates that sealed data was already opened")
    if opened_receipt_path is not None and Path(opened_receipt_path).exists():
        raise FileExistsError("a sealed-open receipt already exists")
    if require_clean_worktree:
        root = Path(repo_root or Path.cwd()).expanduser().resolve()
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        if status.strip():
            raise RuntimeError("formal sealed evaluation requires a clean worktree")
    return {
        "authorized": True,
        "gate_artifact_sha256": actual_digest,
        "sealed_data_previously_opened": False,
        "require_clean_worktree": require_clean_worktree,
    }


def load_historical_structure_exclusions(
    historical_root: str | Path,
) -> HistoricalStructureExclusions:
    """Load only processed v1 tensor shards for exact/scaffold exclusion."""

    root = Path(historical_root).expanduser().resolve()
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    shards = manifest.get("shards")
    if not isinstance(shards, dict):
        raise ValueError("historical manifest has no shard registry")
    hashes: set[str] = set()
    scaffolds: set[str] = set()
    for split_name in sorted(shards):
        for shard_name in shards[split_name]:
            records = torch.load(root / shard_name, map_location="cpu", weights_only=True)
            if not isinstance(records, list):
                raise TypeError("historical tensor shard must contain a record list")
            for record in records:
                canonical = str(record["canonical_smiles"])
                hashes.add(hashlib.sha256(canonical.encode("utf-8")).hexdigest())
                scaffolds.add(str(record["scaffold"]))
    return HistoricalStructureExclusions(hashes, scaffolds)


def _scaffold(canonical_smiles: str) -> str:
    return MurckoScaffold.MurckoScaffoldSmiles(
        smiles=canonical_smiles,
        includeChirality=True,
    )


def _smiles_field(fieldnames: list[str] | None) -> str:
    if not fieldnames:
        raise ValueError("MOSES CSV has no header")
    matches = [name for name in fieldnames if name.strip().lower() == "smiles"]
    if len(matches) != 1:
        raise ValueError("MOSES CSV requires exactly one SMILES column")
    return matches[0]


def deterministic_moses_selection(
    source_path: str | Path,
    *,
    excluded_structure_hashes: set[str],
    excluded_scaffolds: set[str],
    selection_size: int = 25_000,
    verify_source: bool = True,
) -> MosesSelectionResult:
    if selection_size <= 0:
        raise ValueError("sealed selection size must be positive")
    source = Path(source_path).expanduser().resolve()
    if verify_source:
        actual_hash = sha256_file(source)
        if actual_hash != MOSES_SOURCE_SHA256 or source.stat().st_size != MOSES_SOURCE_SIZE:
            raise ValueError("MOSES sealed source provenance mismatch")
    counts: Counter[str] = Counter()
    seen: set[str] = set()
    accepted: list[MosesSelectionRecord] = []
    with source.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        smiles_field = _smiles_field(reader.fieldnames)
        for row_index, row in enumerate(reader):
            counts["raw_rows"] += 1
            result = build_molecular_graph(
                row.get(smiles_field), molecule_id=f"moses_row_{row_index}"
            )
            if not result.ok or result.graph is None:
                counts["invalid_or_unsupported"] += 1
                continue
            canonical = result.graph.canonical_smiles
            if canonical in seen:
                counts["canonical_duplicates"] += 1
                continue
            seen.add(canonical)
            structure_hash = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
            if structure_hash in excluded_structure_hashes:
                counts["exact_exclusions"] += 1
                continue
            scaffold = _scaffold(canonical)
            if scaffold in excluded_scaffolds:
                counts["scaffold_exclusions"] += 1
                continue
            accepted.append(
                MosesSelectionRecord(row_index, canonical, structure_hash, scaffold)
            )
            counts["accepted_before_selection"] += 1
    accepted.sort(key=lambda record: (record.structure_hash, record.canonical_smiles))
    selected = tuple(accepted[:selection_size])
    counts["selected"] = len(selected)
    if len(selected) < selection_size:
        counts["selection_shortfall"] = selection_size - len(selected)
    selection_payload = [record.structure_hash for record in selected]
    selection_hash = hashlib.sha256(_canonical_json({"hashes": selection_payload})).hexdigest()
    return MosesSelectionResult(selected, dict(counts), selection_hash)


def _hash_string_set(values: set[str]) -> str:
    return hashlib.sha256(_canonical_json({"values": sorted(values)})).hexdigest()


def materialize_moses_sealed_dataset(
    *,
    source_path: str | Path,
    output_dir: str | Path,
    gate_artifact_path: str | Path,
    expected_gate_artifact_sha256: str,
    excluded_structure_hashes: set[str],
    excluded_scaffolds: set[str],
    selection_size: int = 25_000,
    shard_size: int = 2_048,
    require_clean_worktree: bool = True,
    repo_root: str | Path | None = None,
) -> dict:
    """Open once after calibration and materialize tensor-only sealed shards."""

    if shard_size <= 0:
        raise ValueError("sealed shard size must be positive")
    output = Path(output_dir).expanduser().resolve()
    receipt_path = output / "sealed_open_receipt.json"
    authorization = authorize_sealed_open(
        gate_artifact_path,
        expected_artifact_sha256=expected_gate_artifact_sha256,
        require_clean_worktree=require_clean_worktree,
        repo_root=repo_root,
        opened_receipt_path=receipt_path,
    )
    if output.exists():
        raise FileExistsError(f"sealed output path already exists: {output}")
    selection = deterministic_moses_selection(
        source_path,
        excluded_structure_hashes=excluded_structure_hashes,
        excluded_scaffolds=excluded_scaffolds,
        selection_size=selection_size,
        verify_source=True,
    )
    if len(selection.records) != selection_size:
        raise RuntimeError(
            f"sealed selection requested {selection_size} molecules but obtained "
            f"{len(selection.records)}"
        )

    prepared = []
    for record in selection.records:
        molecule_id = f"moses_{record.structure_hash[:20]}"
        graph_result = build_molecular_graph(
            record.canonical_smiles, molecule_id=molecule_id
        )
        if not graph_result.ok or graph_result.graph is None:
            raise RuntimeError("a selected sealed structure failed repeat graph construction")
        motifs = build_hierarchical_motifs(graph_result.graph)
        if not motifs.ok:
            raise RuntimeError("a selected sealed structure failed motif construction")
        prepared.append(
            PreparedZincRecord(
                molecule_id=molecule_id,
                canonical_smiles=graph_result.graph.canonical_smiles,
                scaffold=record.scaffold,
                graph=graph_result.graph,
                motifs=motifs,
                targets=build_structure_targets(graph_result.graph, motifs),
                corruption=generate_valid_graph_corruption(
                    graph_result.graph, max_attempts=32
                ),
            )
        )

    temporary_output = output.with_name(f".{output.name}.tmp")
    if temporary_output.exists():
        raise FileExistsError(f"stale sealed temporary path exists: {temporary_output}")
    temporary_output.mkdir(parents=True)
    shard_names = []
    shard_counts = []
    for shard_index, start in enumerate(range(0, len(prepared), shard_size)):
        shard_name = f"sealed-{shard_index:05d}.pt"
        shard_records = prepared[start : start + shard_size]
        torch.save(
            [
                attach_static_execution_fields(serialize_prepared_record(record))
                for record in shard_records
            ],
            temporary_output / shard_name,
        )
        shard_names.append(shard_name)
        shard_counts.append(len(shard_records))
    source = Path(source_path).expanduser().resolve()
    manifest = {
        "schema_version": 2,
        "execution_version": OPTIMIZED_EXECUTION_VERSION,
        "static_field_registry_hash": static_field_registry_hash(),
        "status": "materialized_unscored",
        "dataset_role": "sealed_confirmatory_only",
        "training_access_prohibited": True,
        "calibration_access_prohibited": True,
        "source_sha256": sha256_file(source),
        "source_size_bytes": source.stat().st_size,
        "gate_artifact_sha256": expected_gate_artifact_sha256,
        "exact_exclusion_set_sha256": _hash_string_set(
            excluded_structure_hashes
        ),
        "scaffold_exclusion_set_sha256": _hash_string_set(excluded_scaffolds),
        "selection_order": "canonical_smiles_sha256",
        "selection_hash": selection.selection_hash,
        "selected_count": len(prepared),
        "selection_counts": selection.counts,
        "shards": shard_names,
        "shard_record_counts": shard_counts,
    }
    (temporary_output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    receipt = {
        "schema_version": 1,
        "opened_at": datetime.now(timezone.utc).isoformat(),
        "authorization": authorization,
        "source_sha256": manifest["source_sha256"],
        "selection_hash": selection.selection_hash,
        "selected_count": len(prepared),
    }
    (temporary_output / "sealed_open_receipt.json").write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    temporary_output.replace(output)
    return manifest
