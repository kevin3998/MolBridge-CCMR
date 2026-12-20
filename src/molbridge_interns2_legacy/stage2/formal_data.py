"""Formal structure-only data contracts for the seed-42 Stage 2 run."""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import shutil
import sqlite3
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path
from typing import Iterable, Iterator, Mapping, Sequence

import torch
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold

from ..graph_builder import build_molecular_graph
from .conditional_entry import EXECUTION_VERSION, SCHEMA_VERSION
from .hashing import is_sha256, sha256_file
from .provenance import CANDIDATE_ISOLATION_FIELDS, has_candidate_isolation_fields


CHEMBL37_SHA256 = "2cdf4d33c5f426130c610b8627c3702804e6f10d149d76b8a1bea674fa605a77"
CHEMBL37_SIZE_BYTES = 931_156_420
CHEMBL37_RELEASE = "chembl_37"
CHEMBL37_SOURCE_URL = (
    "https://ftp.ebi.ac.uk/pub/databases/chembl/ChEMBLdb/releases/"
    "chembl_37/chembl_37.sdf.gz"
)


@dataclass(frozen=True)
class ZincIndexRecord:
    molecule_hash: str
    scaffold_hash: str
    source_shard: int
    source_row: int
    corruption_available: bool


@dataclass(frozen=True)
class LoadedZincTrainIndex:
    manifest: Mapping
    records: tuple[ZincIndexRecord, ...]


@dataclass(frozen=True)
class ChemblEvaluationSplits:
    development: tuple[dict[str, str], ...]
    sealed: tuple[dict[str, str], ...]
    discarded_molecule_hashes: tuple[str, ...]
    zinc_scaffold_excluded_molecule_hashes: tuple[str, ...]


def _read_json(path: Path, *, label: str) -> dict:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"{label} is unreadable: {error}") from error
    if not isinstance(payload, dict):
        raise ValueError(f"{label} must contain one JSON object")
    return payload


def _load_sorted_hash_file(path: Path, *, label: str) -> tuple[str, ...]:
    try:
        values = [
            line.strip().lower()
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    except (OSError, UnicodeError) as error:
        raise ValueError(f"{label} is unreadable: {error}") from error
    if any(not is_sha256(value) for value in values):
        raise ValueError(f"{label} must contain SHA256 values only")
    if values != sorted(set(values)):
        raise ValueError(f"{label} must be sorted and unique")
    return tuple(values)


def _canonical_hash(smiles: str) -> str:
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise ValueError("Stage 1B shard contains an invalid canonical structure")
    canonical = Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=True)
    if canonical != smiles:
        raise ValueError("Stage 1B shard structure is not canonical isomeric SMILES")
    return hashlib.sha256(smiles.encode("utf-8")).hexdigest()


def _hash_tensor(values: list[str]) -> torch.Tensor:
    if not values:
        return torch.empty((0, 32), dtype=torch.uint8)
    return torch.tensor([list(bytes.fromhex(value)) for value in values], dtype=torch.uint8)


def _tensor_hash_rows(value: torch.Tensor) -> tuple[str, ...]:
    if value.dtype != torch.uint8 or value.ndim != 2 or value.shape[1] != 32:
        raise ValueError("index hash tensor must have uint8 shape [N,32]")
    return tuple(bytes(row.tolist()).hex() for row in value)


def _validate_stage1b_train_source(root: Path) -> tuple[dict, list[tuple[Path, int]]]:
    manifest_path = root / "manifest.json"
    manifest = _read_json(manifest_path, label="Stage 1B optimized data manifest")
    names = manifest.get("shards", {}).get("train")
    hashes = manifest.get("shard_sha256", {}).get("train")
    counts = manifest.get("shard_record_counts", {}).get("train")
    if (
        manifest.get("schema_version") != 3
        or manifest.get("status") != "pass"
        or manifest.get("split_roles", {}).get("train") != "optimization"
        or manifest.get("candidate_library_accessed") is not False
        or manifest.get("sealed_data_accessed") is not False
        or not isinstance(names, list)
        or not isinstance(hashes, list)
        or not isinstance(counts, list)
        or not names
        or len(names) != len(hashes)
        or len(names) != len(counts)
        or manifest.get("split_counts", {}).get("train") != sum(counts)
        or not is_sha256(manifest.get("canonical_dataset_hash"))
        or not is_sha256(manifest.get("split_hash"))
    ):
        raise ValueError("Stage 1B optimized train manifest contract is invalid")
    validated = []
    for name, expected_hash, count in zip(names, hashes, counts):
        relative = Path(name)
        path = (root / relative).resolve()
        if (
            relative.is_absolute()
            or ".." in relative.parts
            or not path.is_relative_to(root)
            or not path.is_file()
            or not is_sha256(expected_hash)
            or sha256_file(path) != expected_hash
        ):
            raise ValueError(f"Stage 1B train shard hash mismatch: {name}")
        if not isinstance(count, int) or count <= 0:
            raise ValueError("Stage 1B shard record count is invalid")
        validated.append((path, count))
    return manifest, validated


def _write_index_shard(path: Path, records: list[ZincIndexRecord]) -> dict:
    payload = {
        "molecule_hash": _hash_tensor([record.molecule_hash for record in records]),
        "scaffold_hash": _hash_tensor([record.scaffold_hash for record in records]),
        "source_shard": torch.tensor(
            [record.source_shard for record in records], dtype=torch.int16
        ),
        "source_row": torch.tensor(
            [record.source_row for record in records], dtype=torch.int32
        ),
        "corruption_available": torch.tensor(
            [record.corruption_available for record in records], dtype=torch.bool
        ),
    }
    temporary = path / ".index-shard.tmp"
    torch.save(payload, temporary)
    digest = sha256_file(temporary)
    destination = path / f"sha256-{digest}.pt"
    temporary.replace(destination)
    return {
        "path": destination.name,
        "sha256": digest,
        "size_bytes": destination.stat().st_size,
        "record_count": len(records),
    }


def build_zinc_train_index(
    *,
    stage1b_root: str | Path,
    benchmark_exclusion_file: str | Path,
    output_dir: str | Path,
    index_shard_size: int = 4096,
) -> dict:
    if index_shard_size <= 0:
        raise ValueError("index_shard_size must be positive")
    source_root = Path(stage1b_root).expanduser().resolve()
    source_manifest, shards = _validate_stage1b_train_source(source_root)
    benchmark_path = Path(benchmark_exclusion_file).expanduser().resolve()
    benchmark = frozenset(
        _load_sorted_hash_file(benchmark_path, label="benchmark exclusions")
    )
    records: list[ZincIndexRecord] = []
    benchmark_count = 0
    for shard_index, (shard_path, expected_count) in enumerate(shards):
        payload = torch.load(shard_path, map_location="cpu", weights_only=True)
        if not isinstance(payload, list) or len(payload) != expected_count:
            raise ValueError("Stage 1B train shard record count mismatch")
        for row_index, row in enumerate(payload):
            if not isinstance(row, Mapping):
                raise ValueError("Stage 1B train shard record is invalid")
            smiles = row.get("canonical_smiles")
            scaffold = row.get("scaffold")
            corruption = row.get("corruption_available")
            if (
                not isinstance(smiles, str)
                or not isinstance(scaffold, str)
                or not isinstance(corruption, bool)
            ):
                raise ValueError("Stage 1B train shard is missing structure index fields")
            molecule_hash = _canonical_hash(smiles)
            if molecule_hash in benchmark:
                benchmark_count += 1
                continue
            records.append(
                ZincIndexRecord(
                    molecule_hash=molecule_hash,
                    scaffold_hash=hashlib.sha256(scaffold.encode("utf-8")).hexdigest(),
                    source_shard=shard_index,
                    source_row=row_index,
                    corruption_available=corruption,
                )
            )
    output = Path(output_dir).expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"immutable ZINC index already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}.", dir=output.parent))
    try:
        index_shards = [
            _write_index_shard(staging, records[start : start + index_shard_size])
            for start in range(0, len(records), index_shard_size)
        ]
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "execution_version": EXECUTION_VERSION,
            "artifact_type": "zinc_stage1b_train_index",
            "status": "pass",
            "source_manifest_sha256": sha256_file(source_root / "manifest.json"),
            "source_canonical_dataset_hash": source_manifest["canonical_dataset_hash"],
            "source_split_hash": source_manifest["split_hash"],
            "source_record_count": source_manifest["split_counts"]["train"],
            "record_count": len(records),
            "benchmark_exact_exclusion_count": benchmark_count,
            "benchmark_exclusion_file_sha256": sha256_file(benchmark_path),
            "source_shards": [
                {
                    "path": path.name,
                    "sha256": sha256_file(path),
                    "record_count": count,
                }
                for path, count in shards
            ],
            "index_shards": index_shards,
            "descriptor_train_mean": source_manifest.get("descriptor_train_mean"),
            "descriptor_train_std": source_manifest.get("descriptor_train_std"),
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


def load_zinc_train_index(manifest_path: str | Path) -> LoadedZincTrainIndex:
    path = Path(manifest_path).expanduser().resolve()
    manifest = _read_json(path, label="ZINC Stage 2 train index manifest")
    if (
        manifest.get("schema_version") != SCHEMA_VERSION
        or manifest.get("execution_version") != EXECUTION_VERSION
        or manifest.get("artifact_type") != "zinc_stage1b_train_index"
        or manifest.get("status") != "pass"
        or not has_candidate_isolation_fields(manifest)
        or manifest.get("sealed_data_accessed") is not False
    ):
        raise ValueError("ZINC Stage 2 train index identity is invalid")
    records = []
    for shard in manifest.get("index_shards", []):
        shard_path = (path.parent / shard.get("path", "")).resolve()
        if (
            not shard_path.is_relative_to(path.parent)
            or not shard_path.is_file()
            or sha256_file(shard_path) != shard.get("sha256")
            or shard_path.stat().st_size != shard.get("size_bytes")
        ):
            raise ValueError("ZINC index shard hash or size mismatch")
        payload = torch.load(shard_path, map_location="cpu", weights_only=True)
        if not isinstance(payload, dict) or set(payload) != {
            "molecule_hash",
            "scaffold_hash",
            "source_shard",
            "source_row",
            "corruption_available",
        }:
            raise ValueError("ZINC index shard tensor registry is invalid")
        molecule_hashes = _tensor_hash_rows(payload["molecule_hash"])
        scaffold_hashes = _tensor_hash_rows(payload["scaffold_hash"])
        count = len(molecule_hashes)
        if (
            len(scaffold_hashes) != count
            or payload["source_shard"].shape != (count,)
            or payload["source_shard"].dtype != torch.int16
            or payload["source_row"].shape != (count,)
            or payload["source_row"].dtype != torch.int32
            or payload["corruption_available"].shape != (count,)
            or payload["corruption_available"].dtype != torch.bool
            or shard.get("record_count") != count
        ):
            raise ValueError("ZINC index shard shapes or dtypes are invalid")
        records.extend(
            ZincIndexRecord(
                molecule_hash=molecule_hashes[index],
                scaffold_hash=scaffold_hashes[index],
                source_shard=int(payload["source_shard"][index].item()),
                source_row=int(payload["source_row"][index].item()),
                corruption_available=bool(
                    payload["corruption_available"][index].item()
                ),
            )
            for index in range(count)
        )
    if len(records) != manifest.get("record_count"):
        raise ValueError("ZINC train index total record count mismatch")
    return LoadedZincTrainIndex(manifest=manifest, records=tuple(records))


class _StructureOnlySdfStream(io.RawIOBase):
    """Expose only anonymous mol blocks from an SDF byte stream."""

    def __init__(self, source) -> None:
        super().__init__()
        self._source = source
        self._buffer = bytearray()
        self._source_exhausted = False

    def readable(self) -> bool:
        return True

    def _read_record(self) -> bytes:
        mol_block: list[bytes] = []
        mol_block_ended = False
        for line_index, line in enumerate(self._source):
            if line.rstrip(b"\r\n") == b"$$$$":
                break
            if mol_block_ended:
                continue
            if line_index == 0:
                line = b"\n"
            mol_block.append(line)
            if line.rstrip(b"\r\n") == b"M  END":
                mol_block_ended = True
        else:
            self._source_exhausted = True
        if not mol_block:
            return b""
        if not mol_block_ended:
            return b""
        return b"".join(mol_block) + b"$$$$\n"

    def readinto(self, target) -> int:
        target_size = len(target)
        while len(self._buffer) < target_size and not self._source_exhausted:
            record = self._read_record()
            if record:
                self._buffer.extend(record)
        copied = min(target_size, len(self._buffer))
        target[:copied] = self._buffer[:copied]
        del self._buffer[:copied]
        return copied


def stream_chembl_structures(source_file: str | Path) -> Iterator[Chem.Mol]:
    source = Path(source_file).expanduser().resolve()
    if not source.is_file():
        raise ValueError("ChEMBL SDF source does not exist")
    with gzip.open(source, "rb") as handle, io.BufferedReader(
        _StructureOnlySdfStream(handle)
    ) as structure_stream:
        supplier = Chem.ForwardSDMolSupplier(
            structure_stream,
            sanitize=True,
            removeHs=True,
            strictParsing=True,
        )
        supplier.SetProcessPropertyLists(False)
        for molecule in supplier:
            if molecule is not None:
                yield molecule


def provision_chembl37(
    *,
    source_file: str | Path,
    expected_sha256: str | None = None,
    expected_size_bytes: int | None = None,
    license_file: str | Path | None = None,
    resolved_release: str | None = None,
) -> dict:
    """Verify the pinned formal source or describe a non-formal fixture."""

    source = Path(source_file).expanduser().resolve()
    if not source.is_file():
        raise ValueError("ChEMBL source file does not exist")
    actual_sha256 = sha256_file(source)
    actual_size = source.stat().st_size
    formal_values = (
        expected_sha256,
        expected_size_bytes,
        license_file,
        resolved_release,
    )
    if all(value is None for value in formal_values):
        return {
            "schema_version": SCHEMA_VERSION,
            "execution_version": EXECUTION_VERSION,
            "artifact_type": "chembl37_structure_provision",
            "status": "pass",
            "formal": False,
            "source": "development_fixture",
            "source_sha256": actual_sha256,
            "source_size_bytes": actual_size,
            **CANDIDATE_ISOLATION_FIELDS,
            "sealed_data_accessed": False,
        }
    if any(value is None for value in formal_values):
        raise ValueError("formal ChEMBL 37 provision fields are incomplete")
    if (
        str(expected_sha256).lower() != CHEMBL37_SHA256
        or expected_size_bytes != CHEMBL37_SIZE_BYTES
        or resolved_release != CHEMBL37_RELEASE
    ):
        raise ValueError("formal provision must use the pinned ChEMBL 37 identity")
    if actual_sha256 != CHEMBL37_SHA256 or actual_size != CHEMBL37_SIZE_BYTES:
        raise ValueError("pinned ChEMBL 37 source hash or size mismatch")
    license_path = Path(str(license_file)).expanduser().resolve()
    if not license_path.is_file():
        raise ValueError("ChEMBL 37 license file does not exist")
    return {
        "schema_version": SCHEMA_VERSION,
        "execution_version": EXECUTION_VERSION,
        "artifact_type": "chembl37_structure_provision",
        "status": "pass",
        "formal": True,
        "source": CHEMBL37_SOURCE_URL,
        "resolved_release": CHEMBL37_RELEASE,
        "source_sha256": actual_sha256,
        "source_size_bytes": actual_size,
        "license_sha256": sha256_file(license_path),
        **CANDIDATE_ISOLATION_FIELDS,
        "sealed_data_accessed": False,
    }


def _load_chembl37_provision(path: Path, source: Path) -> dict:
    manifest = _read_json(path, label="ChEMBL 37 provision manifest")
    if (
        manifest.get("schema_version") != SCHEMA_VERSION
        or manifest.get("execution_version") != EXECUTION_VERSION
        or manifest.get("artifact_type") != "chembl37_structure_provision"
        or manifest.get("status") != "pass"
        or not isinstance(manifest.get("formal"), bool)
        or not has_candidate_isolation_fields(manifest)
        or manifest.get("sealed_data_accessed") is not False
        or manifest.get("source_sha256") != sha256_file(source)
        or manifest.get("source_size_bytes") != source.stat().st_size
    ):
        raise ValueError("ChEMBL 37 provision manifest is invalid or stale")
    if manifest["formal"] and (
        manifest.get("resolved_release") != CHEMBL37_RELEASE
        or manifest.get("source_sha256") != CHEMBL37_SHA256
        or manifest.get("source_size_bytes") != CHEMBL37_SIZE_BYTES
        or not is_sha256(manifest.get("license_sha256"))
    ):
        raise ValueError("formal ChEMBL 37 provision is not pinned")
    return manifest


def _scaffold(canonical_smiles: str) -> str:
    return MurckoScaffold.MurckoScaffoldSmiles(
        smiles=canonical_smiles,
        includeChirality=True,
    )


def _serialize_graph_record(canonical_smiles: str, scaffold: str) -> dict:
    graph_result = build_molecular_graph(canonical_smiles, molecule_id="structure")
    if not graph_result.ok or graph_result.graph is None:
        raise ValueError("selected ChEMBL structure no longer builds a reliable graph")
    graph = graph_result.graph
    return {
        "canonical_smiles": canonical_smiles,
        "molecule_hash": hashlib.sha256(canonical_smiles.encode("utf-8")).hexdigest(),
        "scaffold": scaffold,
        "scaffold_hash": hashlib.sha256(scaffold.encode("utf-8")).hexdigest(),
        "graph_x": graph.x.cpu(),
        "graph_edge_index": graph.edge_index.cpu(),
        "graph_edge_attr": graph.edge_attr.cpu(),
        "net_charge": torch.tensor(graph.net_charge, dtype=torch.int32),
    }


def _write_graph_shards(
    root: Path,
    *,
    split: str,
    records: Sequence[dict],
    shard_size: int,
) -> list[dict]:
    shards = []
    for shard_index, start in enumerate(range(0, len(records), shard_size)):
        payload = list(records[start : start + shard_size])
        temporary = root / f".{split}-{shard_index:05d}.tmp"
        torch.save(payload, temporary)
        digest = sha256_file(temporary)
        destination = root / f"{split}-sha256-{digest}.pt"
        temporary.replace(destination)
        shards.append(
            {
                "path": destination.name,
                "sha256": digest,
                "size_bytes": destination.stat().st_size,
                "record_count": len(payload),
            }
        )
    return shards


def _select_sqlite_splits(
    connection: sqlite3.Connection,
    *,
    development_count: int,
    sealed_count: int,
) -> tuple[dict[str, list[tuple[str, str, str, str]]], int]:
    rows = connection.execute(
        "SELECT scaffold_hash, molecule_hash, canonical_smiles, scaffold "
        "FROM structures ORDER BY scaffold_hash, molecule_hash"
    )
    groups = groupby(rows, key=lambda row: row[0])
    selected = {"development": [], "sealed": []}
    discarded = 0
    for split, target in (
        ("development", development_count),
        ("sealed", sealed_count),
    ):
        while len(selected[split]) < target:
            try:
                _, group_rows = next(groups)
            except StopIteration as error:
                raise ValueError(
                    "insufficient ChEMBL structures for exact evaluation splits"
                ) from error
            group = list(group_rows)
            needed = target - len(selected[split])
            selected[split].extend(group[:needed])
            discarded += max(0, len(group) - needed)
    discarded += sum(1 for _row in (row for _, values in groups for row in values))
    return selected, discarded


def materialize_chembl_evaluation_data(
    *,
    provision_manifest_path: str | Path,
    source_file: str | Path,
    zinc_index_manifest_path: str | Path,
    benchmark_exclusion_file: str | Path,
    output_dir: str | Path,
    development_count: int = 20_000,
    sealed_count: int = 20_000,
    shard_size: int = 2_048,
) -> dict:
    if development_count <= 0 or sealed_count <= 0 or shard_size <= 0:
        raise ValueError("evaluation counts and shard_size must be positive")
    source = Path(source_file).expanduser().resolve()
    if not source.is_file():
        raise ValueError("ChEMBL source file does not exist")
    provision_path = Path(provision_manifest_path).expanduser().resolve()
    provision = _load_chembl37_provision(provision_path, source)
    if provision["formal"] and (
        development_count != 20_000 or sealed_count != 20_000
    ):
        raise ValueError("formal ChEMBL evaluation splits must be exactly 20k/20k")
    benchmark_path = Path(benchmark_exclusion_file).expanduser().resolve()
    benchmark = frozenset(
        _load_sorted_hash_file(benchmark_path, label="benchmark exclusions")
    )
    zinc_path = Path(zinc_index_manifest_path).expanduser().resolve()
    zinc = load_zinc_train_index(zinc_path)
    zinc_molecule_hashes = {record.molecule_hash for record in zinc.records}
    zinc_scaffold_hashes = {record.scaffold_hash for record in zinc.records}

    output = Path(output_dir).expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"immutable ChEMBL evaluation data exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}.", dir=output.parent))
    database_path = staging / ".structures.sqlite3"
    report: Counter[str] = Counter()
    try:
        connection = sqlite3.connect(database_path)
        try:
            connection.execute(
                "CREATE TABLE structures ("
                "molecule_hash TEXT PRIMARY KEY, scaffold_hash TEXT NOT NULL, "
                "canonical_smiles TEXT NOT NULL, scaffold TEXT NOT NULL)"
            )
            for molecule in stream_chembl_structures(source):
                report["parsed_structure_records"] += 1
                if len(Chem.GetMolFrags(molecule)) != 1:
                    report["rejected_multicomponent"] += 1
                    continue
                if molecule.GetNumAtoms() > 256:
                    report["rejected_oversized"] += 1
                    continue
                canonical = Chem.MolToSmiles(
                    molecule, canonical=True, isomericSmiles=True
                )
                graph_result = build_molecular_graph(
                    canonical, molecule_id="chembl_structure", max_atoms=256
                )
                if not graph_result.ok or graph_result.graph is None:
                    report[f"rejected_{graph_result.status.value}"] += 1
                    continue
                canonical = graph_result.graph.canonical_smiles
                molecule_hash = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
                if molecule_hash in benchmark:
                    report["benchmark_exact_exclusion_count"] += 1
                    continue
                if molecule_hash in zinc_molecule_hashes:
                    report["zinc_exact_exclusion_count"] += 1
                    continue
                scaffold = _scaffold(canonical)
                scaffold_hash = hashlib.sha256(scaffold.encode("utf-8")).hexdigest()
                if scaffold_hash in zinc_scaffold_hashes:
                    report["zinc_scaffold_exclusion_count"] += 1
                    continue
                cursor = connection.execute(
                    "INSERT OR IGNORE INTO structures VALUES (?, ?, ?, ?)",
                    (molecule_hash, scaffold_hash, canonical, scaffold),
                )
                if cursor.rowcount == 0:
                    report["deduplicated_count"] += 1
                else:
                    report["eligible_unique_count"] += 1
            connection.commit()
            selected, discarded = _select_sqlite_splits(
                connection,
                development_count=development_count,
                sealed_count=sealed_count,
            )
        finally:
            connection.close()

        split_records = {
            split: [_serialize_graph_record(row[2], row[3]) for row in rows]
            for split, rows in selected.items()
        }
        shards = {
            split: _write_graph_shards(
                staging, split=split, records=records, shard_size=shard_size
            )
            for split, records in split_records.items()
        }
        database_path.unlink(missing_ok=True)
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "execution_version": EXECUTION_VERSION,
            "artifact_type": "chembl37_stage2_evaluation_data",
            "status": "pass",
            "formal": provision["formal"],
            "chembl_train_count": 0,
            "split_counts": {
                "development": development_count,
                "sealed": sealed_count,
            },
            "split_scaffold_counts": {
                split: len({record[0] for record in rows})
                for split, rows in selected.items()
            },
            "discarded_after_partial_scaffold_count": discarded,
            **dict(sorted(report.items())),
            "provision_manifest_sha256": sha256_file(provision_path),
            "source_sha256": provision["source_sha256"],
            "zinc_index_manifest_sha256": sha256_file(zinc_path),
            "benchmark_exclusion_file_sha256": sha256_file(benchmark_path),
            "canonicalization": {
                "algorithm": "canonical_isomeric_smiles_sha256",
                "rdkit_version": "2024.09.6",
            },
            "shards": shards,
            "sealed_loader_module": "src.molbridge.stage2.chembl_sealed",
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


def load_chembl_development_records(manifest_path: str | Path) -> tuple[dict, ...]:
    path = Path(manifest_path).expanduser().resolve()
    manifest = _read_json(path, label="ChEMBL Stage 2 evaluation manifest")
    if (
        manifest.get("schema_version") != SCHEMA_VERSION
        or manifest.get("execution_version") != EXECUTION_VERSION
        or manifest.get("artifact_type") != "chembl37_stage2_evaluation_data"
        or manifest.get("status") != "pass"
        or manifest.get("chembl_train_count") != 0
        or not has_candidate_isolation_fields(manifest)
        or manifest.get("sealed_data_accessed") is not False
    ):
        raise ValueError("ChEMBL Stage 2 evaluation manifest is invalid")
    expected_keys = {
        "canonical_smiles",
        "molecule_hash",
        "scaffold",
        "scaffold_hash",
        "graph_x",
        "graph_edge_index",
        "graph_edge_attr",
        "net_charge",
    }
    records = []
    for shard in manifest.get("shards", {}).get("development", []):
        shard_path = (path.parent / shard.get("path", "")).resolve()
        if (
            not shard_path.is_relative_to(path.parent)
            or not shard_path.is_file()
            or sha256_file(shard_path) != shard.get("sha256")
            or shard_path.stat().st_size != shard.get("size_bytes")
        ):
            raise ValueError("ChEMBL development shard hash or size mismatch")
        payload = torch.load(shard_path, map_location="cpu", weights_only=True)
        if not isinstance(payload, list) or len(payload) != shard.get("record_count"):
            raise ValueError("ChEMBL development shard registry is invalid")
        for record in payload:
            if not isinstance(record, dict) or set(record) != expected_keys:
                raise ValueError("ChEMBL development record fields are invalid")
            if (
                not is_sha256(record["molecule_hash"])
                or not is_sha256(record["scaffold_hash"])
                or not all(
                    isinstance(record[key], torch.Tensor)
                    for key in (
                        "graph_x",
                        "graph_edge_index",
                        "graph_edge_attr",
                        "net_charge",
                    )
                )
            ):
                raise ValueError("ChEMBL development record types are invalid")
            records.append(record)
    if len(records) != manifest.get("split_counts", {}).get("development"):
        raise ValueError("ChEMBL development record count mismatch")
    return tuple(records)


def select_chembl_evaluation_splits(
    records: Iterable[Mapping[str, str]],
    *,
    zinc_scaffold_hashes: set[str],
    development_count: int = 20_000,
    sealed_count: int = 20_000,
) -> ChemblEvaluationSplits:
    if development_count <= 0 or sealed_count <= 0:
        raise ValueError("ChEMBL evaluation split counts must be positive")
    if any(not is_sha256(value) for value in zinc_scaffold_hashes):
        raise ValueError("ZINC scaffold exclusions must be SHA256 values")
    groups: dict[str, list[dict[str, str]]] = defaultdict(list)
    excluded = []
    seen = set()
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
            raise ValueError("prepared ChEMBL records are invalid")
        if record["molecule_hash"] in seen:
            raise ValueError("prepared ChEMBL records contain duplicate structures")
        seen.add(record["molecule_hash"])
        if record["scaffold_hash"] in zinc_scaffold_hashes:
            excluded.append(record["molecule_hash"])
            continue
        groups[record["scaffold_hash"]].append(record)
    ordered = [
        sorted(groups[scaffold], key=lambda item: item["molecule_hash"])
        for scaffold in sorted(groups)
    ]
    group_index = 0
    discarded = []
    selected_splits = []
    for target in (development_count, sealed_count):
        selected = []
        while len(selected) < target and group_index < len(ordered):
            group = ordered[group_index]
            group_index += 1
            needed = target - len(selected)
            selected.extend(group[:needed])
            discarded.extend(item["molecule_hash"] for item in group[needed:])
        if len(selected) != target:
            raise ValueError("insufficient ChEMBL structures for exact evaluation splits")
        selected_splits.append(tuple(selected))
    for group in ordered[group_index:]:
        discarded.extend(item["molecule_hash"] for item in group)
    return ChemblEvaluationSplits(
        development=selected_splits[0],
        sealed=selected_splits[1],
        discarded_molecule_hashes=tuple(discarded),
        zinc_scaffold_excluded_molecule_hashes=tuple(excluded),
    )
