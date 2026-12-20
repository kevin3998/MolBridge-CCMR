from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import torch
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold

from .data_schema import MolecularGraph
from .graph_builder import build_molecular_graph
from .graph_corruption import GraphCorruptionResult, generate_valid_graph_corruption
from .graph_encoder import sha256_file
from .hierarchical_motif_builder import build_hierarchical_motifs
from .hierarchy_schema import MotifBuildResult
from .stage1b_structure_targets import StructureTargets, build_structure_targets
from .stage1b_provenance import build_versions, source_git_commit


@dataclass(frozen=True)
class PreparedZincRecord:
    molecule_id: str
    canonical_smiles: str
    scaffold: str
    graph: MolecularGraph
    motifs: MotifBuildResult
    targets: StructureTargets
    corruption: GraphCorruptionResult


@dataclass(frozen=True)
class ZincPreparationResult:
    records: tuple[PreparedZincRecord, ...]
    counts: dict[str, int]


def canonical_smiles_hash(smiles: str) -> str:
    mol = Chem.MolFromSmiles(str(smiles).strip())
    if mol is None:
        raise ValueError("Cannot hash an invalid SMILES structure.")
    canonical = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def load_benchmark_exclusion_hashes(path: str | Path) -> set[str]:
    values: set[str] = set()
    for raw_line in Path(path).read_text(encoding="utf-8").splitlines():
        value = raw_line.strip().lower()
        if not value:
            continue
        if len(value) != 64:
            raise ValueError("Benchmark exclusion entries must be SHA256 values only.")
        try:
            int(value, 16)
        except ValueError as exc:
            raise ValueError("Benchmark exclusion entries must be hexadecimal SHA256 values.") from exc
        values.add(value)
    return values


def _scaffold(smiles: str) -> str:
    return MurckoScaffold.MurckoScaffoldSmiles(
        smiles=smiles,
        includeChirality=True,
    )


def prepare_zinc250k_records(
    csv_path: str | Path,
    *,
    exclusion_hashes: set[str],
    limit: int | None = None,
) -> ZincPreparationResult:
    counts: Counter[str] = Counter()
    records: list[PreparedZincRecord] = []
    seen_canonical: set[str] = set()
    with Path(csv_path).open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or "smiles" not in reader.fieldnames:
            raise ValueError("ZINC250K CSV must contain a smiles column.")
        for row_index, row in enumerate(reader):
            if limit is not None and counts["raw_rows"] >= limit:
                break
            counts["raw_rows"] += 1
            molecule_id = f"zinc_row_{row_index}"
            graph_result = build_molecular_graph(row.get("smiles"), molecule_id=molecule_id)
            if not graph_result.ok or graph_result.graph is None:
                counts[graph_result.status.value] += 1
                continue
            graph = graph_result.graph
            if graph.canonical_smiles in seen_canonical:
                counts["canonical_duplicates"] += 1
                continue
            seen_canonical.add(graph.canonical_smiles)
            structure_hash = hashlib.sha256(
                graph.canonical_smiles.encode("utf-8")
            ).hexdigest()
            if structure_hash in exclusion_hashes:
                counts["benchmark_exact_exclusions"] += 1
                continue
            motif_result = build_hierarchical_motifs(graph)
            if not motif_result.ok:
                counts[f"motif_{motif_result.status.value}"] += 1
                continue
            targets = build_structure_targets(graph, motif_result)
            corruption = generate_valid_graph_corruption(graph, max_attempts=32)
            counts[f"corruption_{corruption.status.value}"] += 1
            records.append(
                PreparedZincRecord(
                    molecule_id=molecule_id,
                    canonical_smiles=graph.canonical_smiles,
                    scaffold=_scaffold(graph.canonical_smiles),
                    graph=graph,
                    motifs=motif_result,
                    targets=targets,
                    corruption=corruption,
                )
            )
            counts["accepted"] += 1
    return ZincPreparationResult(records=tuple(records), counts=dict(counts))


def deterministic_scaffold_split(
    records: Sequence[PreparedZincRecord],
    *,
    train_fraction: float = 0.8,
    validation_fraction: float = 0.1,
    test_fraction: float = 0.1,
) -> dict[str, tuple[PreparedZincRecord, ...]]:
    if not math.isclose(
        train_fraction + validation_fraction + test_fraction, 1.0, abs_tol=1e-9
    ):
        raise ValueError("Scaffold split fractions must sum to one.")
    groups: dict[str, list[PreparedZincRecord]] = defaultdict(list)
    for record in records:
        groups[record.scaffold].append(record)
    ordered_groups = [
        sorted(group, key=lambda record: record.molecule_id)
        for _scaffold_value, group in sorted(
            groups.items(),
            key=lambda item: (-len(item[1]), min(record.molecule_id for record in item[1])),
        )
    ]
    train_cutoff = train_fraction * len(records)
    validation_cutoff = (train_fraction + validation_fraction) * len(records)
    split: dict[str, list[PreparedZincRecord]] = {
        "train": [],
        "validation": [],
        "test": [],
    }
    for group in ordered_groups:
        if len(split["train"]) + len(group) <= train_cutoff:
            destination = "train"
        elif len(split["train"]) + len(split["validation"]) + len(group) <= validation_cutoff:
            destination = "validation"
        else:
            destination = "test"
        split[destination].extend(group)
    return {
        name: tuple(sorted(values, key=lambda record: record.molecule_id))
        for name, values in split.items()
    }


def _motif_tensors(record: PreparedZincRecord) -> dict[str, torch.Tensor]:
    membership: list[int] = []
    ptr = [0]
    masks = []
    for motif in record.motifs.motifs:
        membership.extend(motif.atom_indices)
        ptr.append(len(membership))
        masks.append(motif.source_mask)
    return {
        "motif_atom_index": torch.tensor(membership, dtype=torch.long),
        "motif_atom_ptr": torch.tensor(ptr, dtype=torch.long),
        "motif_source_mask": torch.tensor(masks, dtype=torch.long),
    }


def serialize_prepared_record(record: PreparedZincRecord) -> dict:
    graph = record.graph
    corruption_graph = record.corruption.corrupted_graph
    payload: dict = {
        "molecule_id": record.molecule_id,
        "canonical_smiles": record.canonical_smiles,
        "scaffold": record.scaffold,
        "x": graph.x.cpu(),
        "edge_index": graph.edge_index.cpu(),
        "edge_attr": graph.edge_attr.cpu(),
        "net_charge": int(graph.net_charge),
        "corruption_available": bool(corruption_graph is not None),
        "corruption_type": record.corruption.corruption_type or "",
        "corruption_attempts": int(record.corruption.attempts),
        "corrupted_canonical_smiles": (
            corruption_graph.canonical_smiles if corruption_graph is not None else ""
        ),
        "corrupted_x": (
            corruption_graph.x.cpu()
            if corruption_graph is not None
            else torch.empty((0, 9), dtype=torch.long)
        ),
        "corrupted_edge_index": (
            corruption_graph.edge_index.cpu()
            if corruption_graph is not None
            else torch.empty((2, 0), dtype=torch.long)
        ),
        "corrupted_edge_attr": (
            corruption_graph.edge_attr.cpu()
            if corruption_graph is not None
            else torch.empty((0, 3), dtype=torch.long)
        ),
    }
    payload.update(_motif_tensors(record))
    if corruption_graph is not None:
        corrupted_motifs = build_hierarchical_motifs(corruption_graph)
        if not corrupted_motifs.ok:
            raise ValueError("A sanitized corrupted graph failed hierarchical motif construction.")
        corrupted_membership: list[int] = []
        corrupted_ptr = [0]
        corrupted_masks = []
        for motif in corrupted_motifs.motifs:
            corrupted_membership.extend(motif.atom_indices)
            corrupted_ptr.append(len(corrupted_membership))
            corrupted_masks.append(motif.source_mask)
        payload.update(
            {
                "corrupted_motif_atom_index": torch.tensor(
                    corrupted_membership, dtype=torch.long
                ),
                "corrupted_motif_atom_ptr": torch.tensor(
                    corrupted_ptr, dtype=torch.long
                ),
                "corrupted_motif_source_mask": torch.tensor(
                    corrupted_masks, dtype=torch.long
                ),
            }
        )
    else:
        payload.update(
            {
                "corrupted_motif_atom_index": torch.empty(0, dtype=torch.long),
                "corrupted_motif_atom_ptr": torch.tensor([0], dtype=torch.long),
                "corrupted_motif_source_mask": torch.empty(0, dtype=torch.long),
            }
        )
    payload.update(
        {f"target_{key}": value.cpu() for key, value in record.targets.to_tensor_dict().items()}
    )
    return payload


def _write_shards(
    name: str,
    records: Sequence[PreparedZincRecord],
    output_dir: Path,
    shard_size: int,
) -> tuple[list[str], list[int]]:
    paths = []
    counts = []
    for shard_index, start in enumerate(range(0, len(records), shard_size)):
        path = output_dir / f"{name}-{shard_index:05d}.pt"
        shard_records = records[start : start + shard_size]
        torch.save(
            [serialize_prepared_record(record) for record in shard_records],
            path,
        )
        paths.append(path.name)
        counts.append(len(shard_records))
    return paths, counts


def load_stage1b_shard(path: str | Path) -> list[dict]:
    payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    if not isinstance(payload, list) or not all(isinstance(record, dict) for record in payload):
        raise TypeError("Stage 1B shard must be a list of tensor-only record dictionaries.")
    return payload


def _split_hash(split: dict[str, tuple[PreparedZincRecord, ...]]) -> str:
    payload = json.dumps(
        {
            name: [record.molecule_id for record in records]
            for name, records in split.items()
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _canonical_dataset_hash(split: dict[str, tuple[PreparedZincRecord, ...]]) -> str:
    payload = json.dumps(
        {
            name: [
                hashlib.sha256(record.canonical_smiles.encode("utf-8")).hexdigest()
                for record in records
            ]
            for name, records in split.items()
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def preprocess_zinc250k(
    *,
    csv_path: str | Path,
    output_dir: str | Path,
    exclusion_hash_path: str | Path,
    shard_size: int = 4096,
    required_corruption_coverage: float = 0.8,
    limit: int | None = None,
) -> dict:
    if shard_size <= 0:
        raise ValueError("shard_size must be positive.")
    csv_path = Path(csv_path).expanduser().resolve()
    exclusion_hash_path = Path(exclusion_hash_path).expanduser().resolve()
    exclusions = load_benchmark_exclusion_hashes(exclusion_hash_path)
    prepared = prepare_zinc250k_records(
        csv_path,
        exclusion_hashes=exclusions,
        limit=limit,
    )
    split = deterministic_scaffold_split(prepared.records)
    output = Path(output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    for old_shard in output.glob("*-*.pt"):
        old_shard.unlink()
    shard_outputs = {
        name: _write_shards(name, records, output, shard_size)
        for name, records in split.items()
    }
    shards = {name: values[0] for name, values in shard_outputs.items()}
    shard_record_counts = {name: values[1] for name, values in shard_outputs.items()}

    descriptor_records = split["train"] or prepared.records
    if not descriptor_records:
        raise ValueError("ZINC250K preprocessing produced no accepted records.")
    descriptor_matrix = torch.stack(
        [record.targets.descriptors for record in descriptor_records]
    )
    descriptor_mean = descriptor_matrix.mean(dim=0)
    descriptor_std = descriptor_matrix.std(dim=0, unbiased=False).clamp_min(1e-8)

    scaffold_sets = {
        name: {record.scaffold for record in records}
        for name, records in split.items()
    }
    overlap = (
        scaffold_sets["train"] & scaffold_sets["validation"]
        | scaffold_sets["train"] & scaffold_sets["test"]
        | scaffold_sets["validation"] & scaffold_sets["test"]
    )
    corruption_ok = prepared.counts.get("corruption_ok", 0)
    corruption_coverage = corruption_ok / max(prepared.counts.get("accepted", 0), 1)
    manifest = {
        "schema_version": 1,
        "status": "pass" if corruption_coverage >= required_corruption_coverage else "fail",
        "source_path": str(csv_path),
        "source_sha256": sha256_file(csv_path),
        "source_git_commit": source_git_commit(),
        "build_versions": build_versions(),
        "canonical_structure_count": len(prepared.records),
        "canonical_dataset_hash": _canonical_dataset_hash(split),
        "exclusion_manifest_sha256": sha256_file(exclusion_hash_path),
        "counts": prepared.counts,
        "split_counts": {name: len(records) for name, records in split.items()},
        "split_scaffold_counts": {
            name: len(scaffolds) for name, scaffolds in scaffold_sets.items()
        },
        "scaffold_overlap_count": len(overlap),
        "split_hash": _split_hash(split),
        "corruption_coverage": corruption_coverage,
        "required_corruption_coverage": required_corruption_coverage,
        "descriptor_names": [
            "molecular_weight",
            "tpsa",
            "mol_log_p",
            "h_bond_donors",
            "h_bond_acceptors",
            "rotatable_bonds",
            "ring_count",
            "fraction_csp3",
            "formal_charge",
            "heavy_atom_count",
        ],
        "descriptor_train_mean": descriptor_mean.tolist(),
        "descriptor_train_std": descriptor_std.tolist(),
        "shards": shards,
        "shard_record_counts": shard_record_counts,
    }
    temporary = output / ".manifest.json.tmp"
    temporary.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(output / "manifest.json")
    return manifest
