"""Structure-only selection contracts for the targeted-facts ChEMBL pool."""

from __future__ import annotations

import hashlib
import json
import shutil
import sqlite3
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path
from typing import Iterable, Mapping, Sequence

from .hashing import canonical_json_sha256, is_sha256
from .hashing import sha256_file
from .provenance import CANDIDATE_ISOLATION_FIELDS
from .schemas import TARGETED_FACTS_EXECUTION_VERSION, TARGETED_FACTS_SCHEMA_VERSION
from .targeted_facts import CHEMBL_EPOCH_COUNT, CHEMBL_TRAIN_POOL_COUNT


@dataclass(frozen=True)
class TargetedChemblPoolSelection:
    development: tuple[dict[str, str], ...]
    training: tuple[dict[str, str], ...]
    development_scaffold_hashes: frozenset[str]
    reserved_sealed_scaffold_hashes: frozenset[str]
    reserved_sealed_count: int
    reserved_sealed_identity_sha256: str
    zinc_scaffold_excluded_count: int
    discarded_partial_scaffold_count: int
    sealed_data_accessed: bool = False


def _validated_groups(
    records: Iterable[Mapping[str, str]],
    *,
    zinc_scaffold_hashes: set[str],
) -> tuple[list[list[dict[str, str]]], int]:
    if any(not is_sha256(value) for value in zinc_scaffold_hashes):
        raise ValueError("ZINC scaffold exclusions must be SHA256 values")
    groups: dict[str, list[dict[str, str]]] = defaultdict(list)
    seen: set[str] = set()
    excluded = 0
    for raw in records:
        record = {
            "molecule_hash": raw.get("molecule_hash", ""),
            "scaffold_hash": raw.get("scaffold_hash", ""),
            "canonical_smiles": raw.get("canonical_smiles", ""),
        }
        if (
            not is_sha256(record["molecule_hash"])
            or not is_sha256(record["scaffold_hash"])
            or not record["canonical_smiles"]
        ):
            raise ValueError("prepared ChEMBL training record is invalid")
        if record["molecule_hash"] in seen:
            raise ValueError("prepared ChEMBL records contain duplicate structures")
        seen.add(record["molecule_hash"])
        if record["scaffold_hash"] in zinc_scaffold_hashes:
            excluded += 1
        else:
            groups[record["scaffold_hash"]].append(record)
    return (
        [
            sorted(groups[scaffold], key=lambda item: item["molecule_hash"])
            for scaffold in sorted(groups)
        ],
        excluded,
    )


def select_targeted_chembl_training_pool(
    records: Iterable[Mapping[str, str]],
    *,
    zinc_scaffold_hashes: set[str],
    expected_development_hashes: Sequence[str],
    development_count: int = 20_000,
    sealed_count: int = 20_000,
    training_count: int = CHEMBL_TRAIN_POOL_COUNT,
) -> TargetedChemblPoolSelection:
    """Replay evaluation positions, reserve sealed positions, then select train.

    The function consumes only prepared public structure identities.  It never
    imports the sealed dataset loader or reads a sealed artifact.
    """

    if min(development_count, sealed_count, training_count) <= 0:
        raise ValueError("ChEMBL split counts must be positive")
    expected = tuple(expected_development_hashes)
    if len(expected) != development_count or any(not is_sha256(value) for value in expected):
        raise ValueError("expected development identities are invalid")
    groups, excluded = _validated_groups(
        records,
        zinc_scaffold_hashes=zinc_scaffold_hashes,
    )
    cursor = 0
    discarded = 0

    def consume(target: int) -> tuple[dict[str, str], ...]:
        nonlocal cursor, discarded
        selected: list[dict[str, str]] = []
        while len(selected) < target:
            if cursor >= len(groups):
                raise ValueError("insufficient ChEMBL structures for targeted-facts pool")
            group = groups[cursor]
            cursor += 1
            needed = target - len(selected)
            selected.extend(group[:needed])
            discarded += max(0, len(group) - needed)
        return tuple(selected)

    development = consume(development_count)
    if tuple(record["molecule_hash"] for record in development) != expected:
        raise ValueError("replayed development identities differ from the frozen evaluation set")
    reserved_sealed = consume(sealed_count)
    training = consume(training_count)

    development_scaffolds = frozenset(record["scaffold_hash"] for record in development)
    sealed_scaffolds = frozenset(record["scaffold_hash"] for record in reserved_sealed)
    training_scaffolds = frozenset(record["scaffold_hash"] for record in training)
    if (
        development_scaffolds & sealed_scaffolds
        or development_scaffolds & training_scaffolds
        or sealed_scaffolds & training_scaffolds
        or training_scaffolds & zinc_scaffold_hashes
    ):
        raise RuntimeError("ChEMBL targeted-facts scaffold isolation failed")
    return TargetedChemblPoolSelection(
        development=development,
        training=training,
        development_scaffold_hashes=development_scaffolds,
        reserved_sealed_scaffold_hashes=sealed_scaffolds,
        reserved_sealed_count=len(reserved_sealed),
        reserved_sealed_identity_sha256=canonical_json_sha256(
            [record["molecule_hash"] for record in reserved_sealed]
        ),
        zinc_scaffold_excluded_count=excluded,
        discarded_partial_scaffold_count=discarded,
    )


def chembl_epoch_window(
    ordered_identities: Sequence[str],
    *,
    epoch: int,
) -> tuple[str, ...]:
    if len(ordered_identities) != CHEMBL_TRAIN_POOL_COUNT:
        raise ValueError("ChEMBL training pool must contain exactly 160000 identities")
    if epoch not in {0, 1, 2}:
        raise ValueError("targeted-facts epoch must be 0, 1, or 2")
    start = epoch * CHEMBL_EPOCH_COUNT
    return tuple(
        ordered_identities[index % CHEMBL_TRAIN_POOL_COUNT]
        for index in range(start, start + CHEMBL_EPOCH_COUNT)
    )


def order_chembl_training_identities(identities: Sequence[str]) -> tuple[str, ...]:
    if len(identities) != CHEMBL_TRAIN_POOL_COUNT or len(set(identities)) != len(identities):
        raise ValueError("ChEMBL training identities must be 160000 unique records")
    if any(not is_sha256(value) for value in identities):
        raise ValueError("ChEMBL training identity is not SHA256")
    return tuple(
        sorted(
            identities,
            key=lambda value: hashlib.sha256(
                f"chembl-window\0{value}".encode()
            ).hexdigest(),
        )
    )


def materialize_targeted_chembl_training_pool(
    *,
    provision_manifest_path: str | Path,
    source_file: str | Path,
    zinc_index_manifest_path: str | Path,
    benchmark_exclusion_file: str | Path,
    evaluation_manifest_path: str | Path,
    output_dir: str | Path,
    development_count: int = 20_000,
    sealed_count: int = 20_000,
    training_count: int = CHEMBL_TRAIN_POOL_COUNT,
    shard_size: int = 2_048,
) -> dict:
    """Stream ChEMBL structures and publish only the post-evaluation train pool."""

    from rdkit import Chem

    from ..graph_builder import build_molecular_graph
    from .formal_data import (
        _load_chembl37_provision,
        _load_sorted_hash_file,
        _scaffold,
        _serialize_graph_record,
        _write_graph_shards,
        load_chembl_development_records,
        load_zinc_train_index,
        stream_chembl_structures,
    )

    if min(development_count, sealed_count, training_count, shard_size) <= 0:
        raise ValueError("targeted ChEMBL pool counts must be positive")
    provision_path = Path(provision_manifest_path).expanduser().resolve()
    source = Path(source_file).expanduser().resolve()
    provision = _load_chembl37_provision(provision_path, source)
    if provision.get("formal") and (
        development_count != 20_000
        or sealed_count != 20_000
        or training_count != CHEMBL_TRAIN_POOL_COUNT
    ):
        raise ValueError("formal targeted ChEMBL pool requires exact 20k/20k/160k counts")
    zinc_path = Path(zinc_index_manifest_path).expanduser().resolve()
    zinc = load_zinc_train_index(zinc_path)
    benchmark_path = Path(benchmark_exclusion_file).expanduser().resolve()
    benchmark = frozenset(
        _load_sorted_hash_file(benchmark_path, label="benchmark exclusions")
    )
    evaluation_path = Path(evaluation_manifest_path).expanduser().resolve()
    development = load_chembl_development_records(evaluation_path)
    if len(development) != development_count:
        raise ValueError("frozen development count differs from targeted replay")
    expected_development = tuple(record["molecule_hash"] for record in development)
    zinc_molecules = {record.molecule_hash for record in zinc.records}
    zinc_scaffolds = {record.scaffold_hash for record in zinc.records}

    output = Path(output_dir).expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"immutable targeted ChEMBL pool exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}.", dir=output.parent))
    database = staging / ".structures.sqlite3"
    report: Counter[str] = Counter()
    try:
        connection = sqlite3.connect(database)
        try:
            connection.execute(
                "CREATE TABLE structures (molecule_hash TEXT PRIMARY KEY, "
                "scaffold_hash TEXT NOT NULL, canonical_smiles TEXT NOT NULL, "
                "scaffold TEXT NOT NULL)"
            )
            for molecule in stream_chembl_structures(source):
                report["parsed_structure_records"] += 1
                if len(Chem.GetMolFrags(molecule)) != 1:
                    report["rejected_multicomponent"] += 1
                    continue
                if molecule.GetNumAtoms() > 256:
                    report["rejected_oversized"] += 1
                    continue
                canonical = Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=True)
                graph = build_molecular_graph(
                    canonical, molecule_id="chembl_structure", max_atoms=256
                )
                if not graph.ok or graph.graph is None:
                    report[f"rejected_{graph.status.value}"] += 1
                    continue
                canonical = graph.graph.canonical_smiles
                molecule_hash = hashlib.sha256(canonical.encode()).hexdigest()
                if molecule_hash in benchmark:
                    report["benchmark_exact_exclusion_count"] += 1
                    continue
                if molecule_hash in zinc_molecules:
                    report["zinc_exact_exclusion_count"] += 1
                    continue
                scaffold = _scaffold(canonical)
                scaffold_hash = hashlib.sha256(scaffold.encode()).hexdigest()
                if scaffold_hash in zinc_scaffolds:
                    report["zinc_scaffold_exclusion_count"] += 1
                    continue
                cursor = connection.execute(
                    "INSERT OR IGNORE INTO structures VALUES (?, ?, ?, ?)",
                    (molecule_hash, scaffold_hash, canonical, scaffold),
                )
                report[
                    "eligible_unique_count" if cursor.rowcount else "deduplicated_count"
                ] += 1
            connection.commit()
            rows = connection.execute(
                "SELECT scaffold_hash, molecule_hash, canonical_smiles, scaffold "
                "FROM structures ORDER BY scaffold_hash, molecule_hash"
            )
            groups = iter(groupby(rows, key=lambda row: row[0]))
            partial_discarded = 0

            def consume(target: int) -> list[tuple[str, str, str, str]]:
                nonlocal partial_discarded
                selected: list[tuple[str, str, str, str]] = []
                while len(selected) < target:
                    try:
                        _scaffold_hash, group_rows = next(groups)
                    except StopIteration as error:
                        raise ValueError(
                            "insufficient structures for targeted ChEMBL training pool"
                        ) from error
                    group = list(group_rows)
                    needed = target - len(selected)
                    selected.extend(group[:needed])
                    partial_discarded += max(0, len(group) - needed)
                return selected

            replayed = consume(development_count)
            if tuple(row[1] for row in replayed) != expected_development:
                raise ValueError(
                    "replayed development identities differ from frozen evaluation"
                )
            reserved = consume(sealed_count)
            training = consume(training_count)
        finally:
            connection.close()

        training_records = [
            _serialize_graph_record(row[2], row[3]) for row in training
        ]
        shards = _write_graph_shards(
            staging,
            split="training",
            records=training_records,
            shard_size=shard_size,
        )
        database.unlink(missing_ok=True)
        manifest = {
            "schema_version": TARGETED_FACTS_SCHEMA_VERSION,
            "execution_version": TARGETED_FACTS_EXECUTION_VERSION,
            "artifact_type": "chembl37_targeted_facts_training_pool",
            "status": "pass",
            "formal": bool(provision.get("formal")),
            "training_count": len(training),
            "development_replay_count": len(replayed),
            "reserved_sealed_count": len(reserved),
            "training_scaffold_count": len({row[0] for row in training}),
            "development_identity_sha256": canonical_json_sha256(expected_development),
            "reserved_sealed_identity_sha256": canonical_json_sha256(
                [row[1] for row in reserved]
            ),
            "discarded_after_partial_scaffold_count": partial_discarded,
            **dict(sorted(report.items())),
            "provision_manifest_sha256": sha256_file(provision_path),
            "source_sha256": provision["source_sha256"],
            "zinc_index_manifest_sha256": sha256_file(zinc_path),
            "benchmark_exclusion_file_sha256": sha256_file(benchmark_path),
            "evaluation_manifest_sha256": sha256_file(evaluation_path),
            "shards": shards,
            "canonicalization": {
                "algorithm": "canonical_isomeric_smiles_sha256",
                "rdkit_version": "2024.09.6",
            },
            **CANDIDATE_ISOLATION_FIELDS,
            "sealed_data_accessed": False,
        }
        (staging / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        staging.replace(output)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return manifest


def load_targeted_chembl_training_records(
    manifest_path: str | Path,
) -> tuple[dict, ...]:
    import torch

    path = Path(manifest_path).expanduser().resolve()
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError("targeted ChEMBL training manifest is unreadable") from error
    if (
        not isinstance(manifest, dict)
        or manifest.get("schema_version") != TARGETED_FACTS_SCHEMA_VERSION
        or manifest.get("execution_version") != TARGETED_FACTS_EXECUTION_VERSION
        or manifest.get("artifact_type") != "chembl37_targeted_facts_training_pool"
        or manifest.get("status") != "pass"
        or manifest.get("sealed_data_accessed") is not False
        or any(manifest.get(key) is not value for key, value in CANDIDATE_ISOLATION_FIELDS.items())
    ):
        raise ValueError("targeted ChEMBL training manifest is invalid")
    expected = {
        "canonical_smiles", "molecule_hash", "scaffold", "scaffold_hash",
        "graph_x", "graph_edge_index", "graph_edge_attr", "net_charge",
    }
    records = []
    for shard in manifest.get("shards", []):
        shard_path = (path.parent / shard.get("path", "")).resolve()
        if (
            not shard_path.is_relative_to(path.parent)
            or not shard_path.is_file()
            or shard_path.stat().st_size != shard.get("size_bytes")
            or sha256_file(shard_path) != shard.get("sha256")
        ):
            raise ValueError("targeted ChEMBL training shard hash mismatch")
        payload = torch.load(shard_path, map_location="cpu", weights_only=True)
        if not isinstance(payload, list) or len(payload) != shard.get("record_count"):
            raise ValueError("targeted ChEMBL training shard count mismatch")
        for record in payload:
            if not isinstance(record, dict) or set(record) != expected:
                raise ValueError("targeted ChEMBL training record fields differ")
            records.append(record)
    if len(records) != manifest.get("training_count"):
        raise ValueError("targeted ChEMBL training aggregate count mismatch")
    return tuple(records)
