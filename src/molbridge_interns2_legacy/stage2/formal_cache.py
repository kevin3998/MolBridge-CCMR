"""Seed-42 formal molecular cache execution and motif-set variant artifacts."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
from torch import Tensor
from rdkit import Chem

from .count_contract import COUNT_CONTRACT_SHA256, COUNT_CONTRACT_VERSION
from ..graph_builder import build_molecular_graph
from ..graph_corruption import generate_valid_graph_corruption
from ..hierarchical_motif_builder import (
    build_hierarchical_motifs,
    collate_hierarchical_graphs,
)
from ..hierarchy_schema import MotifBuildResult
from ..stage1b_v2_optimized_batch import Stage1BV2OptimizedCollator
from ..stage1b_v2_motif_relations import build_packed_motif_relations
from .conditional_entry import EXECUTION_VERSION, SCHEMA_VERSION
from .formal_data import load_chembl_development_records, load_zinc_train_index
from .formal_tasks import (
    build_fact_supervision,
    load_development_task_plan,
    load_formal_task_plan,
)
from .facts import FactRegistry, build_structure_fact_registry
from .hashing import canonical_json_sha256, is_sha256, sha256_file
from .parsing import PARSER_CONTRACT_SHA256
from .provenance import CANDIDATE_ISOLATION_FIELDS, has_candidate_isolation_fields
from .stage1b_selected import load_conditional_stage1b_encoder
from .schemas import PARSER_VERSION
from .token_cache import load_token_cache_shard, write_token_cache_shard


def _read_json(path: Path, *, label: str) -> dict:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"{label} is unreadable") from error
    if not isinstance(payload, dict):
        raise ValueError(f"{label} must contain one JSON object")
    return payload


def _load_indexed_records(
    *,
    stage1b_root: Path,
    zinc_manifest_path: Path,
) -> tuple[dict, dict, list[dict]]:
    zinc = load_zinc_train_index(zinc_manifest_path)
    stage1b_manifest_path = stage1b_root / "manifest.json"
    if (
        not stage1b_manifest_path.is_file()
        or sha256_file(stage1b_manifest_path)
        != zinc.manifest.get("source_manifest_sha256")
    ):
        raise ValueError("ZINC index is not bound to the supplied Stage 1B data")
    stage1b_manifest = _read_json(
        stage1b_manifest_path, label="Stage 1B optimized data manifest"
    )
    source_shards = zinc.manifest.get("source_shards")
    if not isinstance(source_shards, list) or not source_shards:
        raise ValueError("ZINC index source-shard registry is invalid")
    loaded_shards: dict[int, list] = {}
    records = []
    for indexed in zinc.records:
        shard_index = indexed.source_shard
        if shard_index < 0 or shard_index >= len(source_shards):
            raise ValueError("ZINC source-shard reference is out of range")
        if shard_index not in loaded_shards:
            shard = source_shards[shard_index]
            shard_path = (stage1b_root / shard.get("path", "")).resolve()
            if (
                not shard_path.is_relative_to(stage1b_root)
                or not shard_path.is_file()
                or sha256_file(shard_path) != shard.get("sha256")
            ):
                raise ValueError("Stage 1B source shard changed after indexing")
            payload = torch.load(shard_path, map_location="cpu", weights_only=True)
            if not isinstance(payload, list) or len(payload) != shard.get(
                "record_count"
            ):
                raise ValueError("Stage 1B source shard registry is invalid")
            loaded_shards[shard_index] = payload
        payload = loaded_shards[shard_index]
        if indexed.source_row < 0 or indexed.source_row >= len(payload):
            raise ValueError("ZINC source-row reference is out of range")
        record = payload[indexed.source_row]
        canonical = record.get("canonical_smiles")
        if (
            not isinstance(record, dict)
            or not isinstance(canonical, str)
            or hashlib.sha256(canonical.encode("utf-8")).hexdigest()
            != indexed.molecule_hash
        ):
            raise ValueError("Stage 1B source record changed after indexing")
        normalized = dict(record)
        if bool(record.get("corruption_available")):
            supervision = build_fact_supervision(
                correct_canonical_smiles=canonical,
                corrupted_canonical_smiles=record.get("corrupted_canonical_smiles"),
            )
            if not supervision.preference_available:
                normalized["corruption_available"] = False
        records.append(normalized)
    if len(records) != zinc.manifest.get("record_count"):
        raise ValueError("Stage 1B cache records do not match the ZINC index")
    return stage1b_manifest, zinc.manifest, records


def _validate_task_plan(path: Path) -> dict:
    manifest = _read_json(path, label="ZINC formal task-plan manifest")
    for epoch in range(3):
        load_formal_task_plan(path, epoch=epoch)
    return manifest


def build_seed42_zinc_token_cache(
    *,
    config: Mapping[str, Any],
    entry_manifest_path: str | Path,
    checkpoint_root: str | Path,
    stage1b_root: str | Path,
    zinc_index_manifest_path: str | Path,
    task_plan_manifest_path: str | Path,
    output_dir: str | Path,
    batch_size: int = 64,
    device: str | torch.device = "cpu",
    formal: bool = True,
) -> dict:
    if batch_size <= 0:
        raise ValueError("cache batch_size must be positive")
    selected = load_conditional_stage1b_encoder(
        config,
        entry_manifest_path=entry_manifest_path,
        checkpoint_root=checkpoint_root,
        device=device,
    )
    if selected.status != "pass":
        return {"status": "blocked", "reason": selected.reason}
    if (
        selected.attestation is None
        or selected.attestation.strict_loaded is not True
        or selected.selected_manifest is None
    ):
        raise ValueError("formal cache requires a strict-loaded conditional encoder")
    entry = dict(selected.selected_manifest)
    if entry.get("selected_seed") != 42:
        raise ValueError("formal cache conditional entry did not select seed 42")

    entry_path = Path(entry_manifest_path).expanduser().resolve()
    source_root = Path(stage1b_root).expanduser().resolve()
    zinc_path = Path(zinc_index_manifest_path).expanduser().resolve()
    task_path = Path(task_plan_manifest_path).expanduser().resolve()
    stage1b_manifest, zinc_manifest, records = _load_indexed_records(
        stage1b_root=source_root,
        zinc_manifest_path=zinc_path,
    )
    task_manifest = _validate_task_plan(task_path)
    common = entry.get("common_checkpoint_provenance", {})
    if (
        common.get("dataset_manifest_sha256")
        != sha256_file(source_root / "manifest.json")
        or common.get("canonical_dataset_hash")
        != stage1b_manifest.get("canonical_dataset_hash")
        or common.get("split_hash") != stage1b_manifest.get("split_hash")
        or task_manifest.get("stage1b_data_manifest_sha256")
        != common.get("dataset_manifest_sha256")
        or task_manifest.get("zinc_index_manifest_sha256") != sha256_file(zinc_path)
    ):
        raise ValueError("formal cache data/task provenance differs from conditional entry")
    descriptor_mean = torch.tensor(
        stage1b_manifest.get("descriptor_train_mean"), dtype=torch.float32
    )
    descriptor_std = torch.tensor(
        stage1b_manifest.get("descriptor_train_std"), dtype=torch.float32
    )
    collator = Stage1BV2OptimizedCollator(descriptor_mean, descriptor_std)

    output = Path(output_dir).expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"immutable seed-42 token cache exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}.", dir=output.parent))
    shards = []
    total_records = 0
    variant_counts: Counter[str] = Counter()
    try:
        for start in range(0, len(records), batch_size):
            batch_records = records[start : start + batch_size]
            batch = collator(batch_records).to(device)
            correct = selected.encode_tokens(batch.hierarchy, batch.relations)
            hashes = [
                hashlib.sha256(record["canonical_smiles"].encode("utf-8")).hexdigest()
                for record in batch_records
            ]
            token_parts = [correct]
            variants = [torch.zeros(len(batch_records), dtype=torch.int8)]
            output_hashes = list(hashes)
            if batch.corrupted_hierarchy is not None:
                if batch.corrupted_relations is None:
                    raise RuntimeError("corrupted cache hierarchy has no relations")
                corrupted = selected.encode_tokens(
                    batch.corrupted_hierarchy,
                    batch.corrupted_relations,
                )
                corruption_indices = batch.corruption_indices.detach().cpu().tolist()
                if corrupted.shape[0] != len(corruption_indices):
                    raise ValueError("corrupted cache token count is inconsistent")
                token_parts.append(corrupted)
                variants.append(torch.ones(len(corruption_indices), dtype=torch.int8))
                output_hashes.extend(hashes[index] for index in corruption_indices)
            tokens = torch.cat(token_parts, dim=0).to(dtype=torch.float32)
            variant_ids = torch.cat(variants, dim=0)
            shard = write_token_cache_shard(
                staging,
                tokens=tokens,
                molecule_hashes=output_hashes,
                variant_ids=variant_ids,
            )
            shards.append(
                {
                    "path": shard.path.name,
                    "sha256": shard.sha256,
                    "size_bytes": shard.path.stat().st_size,
                    "record_count": shard.record_count,
                    "variant_counts": shard.variant_counts,
                }
            )
            total_records += shard.record_count
            variant_counts.update(shard.variant_counts)
        candidate = entry["checkpoint_candidates"]["42"]
        runtime_versions = {
            "torch": torch.__version__,
            "rdkit": "2024.09.6",
            "ogb": "1.2.0",
        }
        provenance = {
            "conditional_entry_manifest_sha256": sha256_file(entry_path),
            "selected_checkpoint_manifest_sha256": candidate[
                "checkpoint_manifest_sha256"
            ],
            "stage1a_encoder_sha256": common["encoder_sha256"],
            "stage1b_bridge_sha256": candidate["bridge_sha256"],
            "stage1b_heads_sha256": candidate["heads_sha256"],
            "stage1b_data_manifest_sha256": sha256_file(
                source_root / "manifest.json"
            ),
            "zinc_index_manifest_sha256": sha256_file(zinc_path),
            "task_plan_manifest_sha256": sha256_file(task_path),
            "fact_registry_sha256": task_manifest["fact_registry_sha256"],
            "template_registry_sha256": task_manifest[
                "train_template_registry_sha256"
            ],
            "cache_code_sha256": sha256_file(Path(__file__)),
            "environment_sha256": canonical_json_sha256(runtime_versions),
            "count_contract_sha256": COUNT_CONTRACT_SHA256,
            "parser_contract_sha256": PARSER_CONTRACT_SHA256,
        }
        if any(not is_sha256(value) for value in provenance.values()):
            raise ValueError("formal cache provenance contains a non-SHA256 value")
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "execution_version": EXECUTION_VERSION,
            "artifact_type": "stage2_seed42_molecular_token_cache",
            "status": "pass",
            "formal": formal,
            "source": (
                "conditional_seed42_stage1b"
                if formal
                else "synthetic_nonbenchmark"
            ),
            "selected_seed": 42,
            "split_role": "zinc_train",
            "parser_version": PARSER_VERSION,
            "count_contract_version": COUNT_CONTRACT_VERSION,
            "count_contract_sha256": COUNT_CONTRACT_SHA256,
            "parser_contract_sha256": PARSER_CONTRACT_SHA256,
            "record_count": total_records,
            "molecule_count": len(records),
            "variant_counts": dict(sorted(variant_counts.items())),
            "nonfinite_count": 0,
            "shards": shards,
            "provenance": provenance,
            "runtime_versions": runtime_versions,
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


def _encode_graphs(selected, graphs: Sequence, *, device: str | torch.device) -> Tensor:
    motif_results = [build_hierarchical_motifs(graph) for graph in graphs]
    if any(not result.ok for result in motif_results):
        raise ValueError("development cache graph failed motif construction")
    hierarchy = collate_hierarchical_graphs(motif_results).to(device)
    relations = build_packed_motif_relations(hierarchy).to(device)
    return selected.encode_tokens(hierarchy, relations)


def build_seed42_development_token_cache(
    *,
    config: Mapping[str, Any],
    entry_manifest_path: str | Path,
    checkpoint_root: str | Path,
    chembl_manifest_path: str | Path,
    task_plan_manifest_path: str | Path,
    output_dir: str | Path,
    batch_size: int = 64,
    device: str | torch.device = "cpu",
    formal: bool = True,
) -> dict:
    if batch_size <= 0:
        raise ValueError("cache batch_size must be positive")
    selected = load_conditional_stage1b_encoder(
        config,
        entry_manifest_path=entry_manifest_path,
        checkpoint_root=checkpoint_root,
        device=device,
    )
    if selected.status != "pass":
        return {"status": "blocked", "reason": selected.reason}
    if (
        selected.attestation is None
        or selected.attestation.strict_loaded is not True
        or selected.selected_manifest is None
    ):
        raise ValueError("development cache requires a strict-loaded encoder")
    entry = dict(selected.selected_manifest)
    if entry.get("selected_seed") != 42:
        raise ValueError("development cache entry did not select seed 42")

    chembl_path = Path(chembl_manifest_path).expanduser().resolve()
    task_path = Path(task_plan_manifest_path).expanduser().resolve()
    records = load_chembl_development_records(chembl_path)
    load_development_task_plan(task_path)
    task_manifest = _read_json(task_path, label="development task-plan manifest")
    if task_manifest.get("chembl_data_manifest_sha256") != sha256_file(chembl_path):
        raise ValueError("development cache task/data provenance differs")

    prepared = []
    for record in records:
        graph_result = build_molecular_graph(
            record["canonical_smiles"],
            molecule_id="chembl_development",
            max_atoms=256,
        )
        if not graph_result.ok or graph_result.graph is None:
            raise ValueError("materialized development graph cannot be rebuilt")
        graph = graph_result.graph
        if (
            not torch.equal(graph.x, record["graph_x"])
            or not torch.equal(graph.edge_index, record["graph_edge_index"])
            or not torch.equal(graph.edge_attr, record["graph_edge_attr"])
            or graph.net_charge != int(record["net_charge"].item())
        ):
            raise ValueError("materialized development graph tensors changed")
        corruption = generate_valid_graph_corruption(graph)
        corrupted_graph = (
            corruption.corrupted_graph
            if corruption.ok and corruption.corrupted_graph is not None
            else None
        )
        supervision = build_fact_supervision(
            correct_canonical_smiles=graph.canonical_smiles,
            corrupted_canonical_smiles=(
                corrupted_graph.canonical_smiles if corrupted_graph is not None else None
            ),
        )
        if not supervision.preference_available:
            corrupted_graph = None
        prepared.append((record["molecule_hash"], graph, corrupted_graph))

    output = Path(output_dir).expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"immutable development token cache exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}.", dir=output.parent))
    shards = []
    total_records = 0
    variant_counts: Counter[str] = Counter()
    try:
        for start in range(0, len(prepared), batch_size):
            batch = prepared[start : start + batch_size]
            correct = _encode_graphs(
                selected,
                [item[1] for item in batch],
                device=device,
            )
            hashes = [item[0] for item in batch]
            token_parts = [correct]
            output_hashes = list(hashes)
            variant_parts = [torch.zeros(len(batch), dtype=torch.int8)]
            corrupted_items = [item for item in batch if item[2] is not None]
            if corrupted_items:
                corrupted = _encode_graphs(
                    selected,
                    [item[2] for item in corrupted_items],
                    device=device,
                )
                token_parts.append(corrupted)
                output_hashes.extend(item[0] for item in corrupted_items)
                variant_parts.append(
                    torch.ones(len(corrupted_items), dtype=torch.int8)
                )
            tokens = torch.cat(token_parts, dim=0).to(dtype=torch.float32)
            variants = torch.cat(variant_parts, dim=0)
            shard = write_token_cache_shard(
                staging,
                tokens=tokens,
                molecule_hashes=output_hashes,
                variant_ids=variants,
            )
            shards.append(
                {
                    "path": shard.path.name,
                    "sha256": shard.sha256,
                    "size_bytes": shard.path.stat().st_size,
                    "record_count": shard.record_count,
                    "variant_counts": shard.variant_counts,
                }
            )
            total_records += shard.record_count
            variant_counts.update(shard.variant_counts)
        candidate = entry["checkpoint_candidates"]["42"]
        common = entry["common_checkpoint_provenance"]
        runtime_versions = {
            "torch": torch.__version__,
            "rdkit": "2024.09.6",
            "ogb": "1.2.0",
        }
        provenance = {
            "conditional_entry_manifest_sha256": sha256_file(
                Path(entry_manifest_path).expanduser().resolve()
            ),
            "selected_checkpoint_manifest_sha256": candidate[
                "checkpoint_manifest_sha256"
            ],
            "stage1a_encoder_sha256": common["encoder_sha256"],
            "stage1b_bridge_sha256": candidate["bridge_sha256"],
            "stage1b_heads_sha256": candidate["heads_sha256"],
            "chembl_data_manifest_sha256": sha256_file(chembl_path),
            "task_plan_manifest_sha256": sha256_file(task_path),
            "fact_registry_sha256": task_manifest["fact_registry_sha256"],
            "template_registry_sha256": task_manifest[
                "evaluation_template_registry_sha256"
            ],
            "corruption_algorithm_sha256": task_manifest[
                "corruption_algorithm_sha256"
            ],
            "cache_code_sha256": sha256_file(Path(__file__)),
            "environment_sha256": canonical_json_sha256(runtime_versions),
            "count_contract_sha256": COUNT_CONTRACT_SHA256,
            "parser_contract_sha256": PARSER_CONTRACT_SHA256,
        }
        if any(not is_sha256(value) for value in provenance.values()):
            raise ValueError("development cache provenance is invalid")
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "execution_version": EXECUTION_VERSION,
            "artifact_type": "stage2_seed42_molecular_token_cache",
            "status": "pass",
            "formal": formal,
            "source": (
                "conditional_seed42_stage1b"
                if formal
                else "synthetic_nonbenchmark"
            ),
            "selected_seed": 42,
            "split_role": "chembl_development",
            "parser_version": PARSER_VERSION,
            "count_contract_version": COUNT_CONTRACT_VERSION,
            "count_contract_sha256": COUNT_CONTRACT_SHA256,
            "parser_contract_sha256": PARSER_CONTRACT_SHA256,
            "record_count": total_records,
            "molecule_count": len(prepared),
            "variant_counts": dict(sorted(variant_counts.items())),
            "nonfinite_count": 0,
            "shards": shards,
            "provenance": provenance,
            "runtime_versions": runtime_versions,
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


def _load_seed42_token_cache_manifest(
    manifest_path: str | Path,
    *,
    allow_legacy_count_contract: bool,
) -> dict:
    path = Path(manifest_path).expanduser().resolve()
    manifest = _read_json(path, label="seed-42 token-cache manifest")
    provenance = manifest.get("provenance")
    contract_fields = (
        manifest.get("parser_version"),
        manifest.get("count_contract_version"),
        manifest.get("count_contract_sha256"),
        manifest.get("parser_contract_sha256"),
    )
    expected_contract_fields = (
        PARSER_VERSION,
        COUNT_CONTRACT_VERSION,
        COUNT_CONTRACT_SHA256,
        PARSER_CONTRACT_SHA256,
    )
    contract_valid = contract_fields == expected_contract_fields or (
        allow_legacy_count_contract and contract_fields == (None, None, None, None)
    )
    provenance_contract_fields = (
        provenance.get("count_contract_sha256") if isinstance(provenance, dict) else None,
        provenance.get("parser_contract_sha256") if isinstance(provenance, dict) else None,
    )
    expected_provenance_contract = (
        COUNT_CONTRACT_SHA256,
        PARSER_CONTRACT_SHA256,
    )
    provenance_contract_valid = (
        provenance_contract_fields == expected_provenance_contract
        or (
            allow_legacy_count_contract
            and provenance_contract_fields == (None, None)
        )
    )
    if (
        manifest.get("schema_version") != SCHEMA_VERSION
        or manifest.get("execution_version") != EXECUTION_VERSION
        or manifest.get("artifact_type") != "stage2_seed42_molecular_token_cache"
        or manifest.get("status") != "pass"
        or not isinstance(manifest.get("formal"), bool)
        or (
            manifest.get("source")
            != (
                "conditional_seed42_stage1b"
                if manifest.get("formal")
                else "synthetic_nonbenchmark"
            )
        )
        or manifest.get("selected_seed") != 42
        or manifest.get("split_role") not in {"zinc_train", "chembl_development"}
        or manifest.get("nonfinite_count") != 0
        or not contract_valid
        or not provenance_contract_valid
        or not has_candidate_isolation_fields(manifest)
        or manifest.get("sealed_data_accessed") is not False
        or not isinstance(provenance, dict)
        or not provenance
        or any(not is_sha256(value) for value in provenance.values())
    ):
        raise ValueError("seed-42 token-cache manifest identity is invalid")
    record_count = 0
    counts: Counter[str] = Counter()
    for shard in manifest.get("shards", []):
        shard_path = (path.parent / shard.get("path", "")).resolve()
        if (
            not shard_path.is_relative_to(path.parent)
            or not shard_path.is_file()
            or shard_path.stat().st_size != shard.get("size_bytes")
            or sha256_file(shard_path) != shard.get("sha256")
        ):
            raise ValueError("seed-42 cache shard hash or size mismatch")
        payload = load_token_cache_shard(shard_path)
        if payload["tokens"].shape[0] != shard.get("record_count"):
            raise ValueError("seed-42 cache shard record count mismatch")
        record_count += int(payload["tokens"].shape[0])
        counts.update(str(int(value)) for value in payload["variant_id"].tolist())
    if (
        record_count != manifest.get("record_count")
        or dict(sorted(counts.items())) != manifest.get("variant_counts")
    ):
        raise ValueError("seed-42 cache total counts are invalid")
    return manifest


def load_seed42_token_cache_manifest(manifest_path: str | Path) -> dict:
    return _load_seed42_token_cache_manifest(
        manifest_path,
        allow_legacy_count_contract=False,
    )


def reattest_seed42_zinc_token_cache(
    *,
    source_manifest_path: str | Path,
    task_plan_manifest_path: str | Path,
    output_dir: str | Path,
) -> dict:
    """Publish a new task-bound manifest over verified immutable ZINC tensors."""

    source_path = Path(source_manifest_path).expanduser().resolve()
    task_path = Path(task_plan_manifest_path).expanduser().resolve()
    source_manifest_sha256 = sha256_file(source_path)
    source = _load_seed42_token_cache_manifest(
        source_path,
        allow_legacy_count_contract=True,
    )
    task_manifest = _validate_task_plan(task_path)
    epoch_zero = load_formal_task_plan(task_path, epoch=0)
    source_provenance = source.get("provenance", {})
    if (
        source.get("split_role") != "zinc_train"
        or source.get("molecule_count") != len(epoch_zero)
        or task_manifest.get("record_count_per_epoch") != len(epoch_zero)
        or source_provenance.get("zinc_index_manifest_sha256")
        != task_manifest.get("zinc_index_manifest_sha256")
        or source_provenance.get("fact_registry_sha256")
        != task_manifest.get("fact_registry_sha256")
        or source_provenance.get("template_registry_sha256")
        != task_manifest.get("train_template_registry_sha256")
    ):
        raise ValueError("source ZINC cache and corrected task plan are incompatible")

    output = Path(output_dir).expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"immutable reattested cache exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}.", dir=output.parent))
    try:
        for shard in source["shards"]:
            relative = Path(shard["path"])
            source_shard = (source_path.parent / relative).resolve()
            destination = (staging / relative).resolve()
            if (
                not source_shard.is_relative_to(source_path.parent)
                or not destination.is_relative_to(staging)
                or sha256_file(source_shard) != shard["sha256"]
            ):
                raise ValueError("source ZINC cache shard hash changed")
            destination.parent.mkdir(parents=True, exist_ok=True)
            os.link(source_shard, destination)

        if sha256_file(source_path) != source_manifest_sha256:
            raise ValueError("source ZINC cache manifest changed during reattestation")
        manifest = json.loads(json.dumps(source))
        manifest.update(
            {
                "parser_version": PARSER_VERSION,
                "count_contract_version": COUNT_CONTRACT_VERSION,
                "count_contract_sha256": COUNT_CONTRACT_SHA256,
                "parser_contract_sha256": PARSER_CONTRACT_SHA256,
            }
        )
        manifest["provenance"].update(
            {
                "source_cache_manifest_sha256": source_manifest_sha256,
                "task_plan_manifest_sha256": sha256_file(task_path),
                "count_contract_sha256": COUNT_CONTRACT_SHA256,
                "parser_contract_sha256": PARSER_CONTRACT_SHA256,
                "cache_code_sha256": sha256_file(Path(__file__)),
            }
        )
        (staging / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        load_seed42_token_cache_manifest(staging / "manifest.json")
        staging.replace(output)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return manifest


def _hash_tensor(values: Sequence[str]) -> Tensor:
    if any(not is_sha256(value) for value in values):
        raise ValueError("motif cache molecule hashes must be SHA256 values")
    return torch.tensor(
        [list(bytes.fromhex(value)) for value in values], dtype=torch.uint8
    )


@dataclass(frozen=True)
class AssignmentIndependentMotifDeletionPair:
    target_fact_id: str
    baseline: MotifBuildResult
    real_deletion: MotifBuildResult
    sham_deletion: MotifBuildResult
    real_removed_atom_indices: tuple[int, ...]
    sham_removed_atom_indices: tuple[int, ...]
    matched_atom_count: int


def _motif_family(
    result: MotifBuildResult,
    target_index: int,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    target_atoms = set(result.motifs[target_index].atom_indices)
    family = tuple(
        index
        for index, motif in enumerate(result.motifs)
        if target_atoms.intersection(motif.atom_indices)
    )
    atoms = tuple(
        sorted(
            {
                atom
                for index in family
                for atom in result.motifs[index].atom_indices
            }
        )
    )
    return family, atoms


def _delete_motif_family(
    result: MotifBuildResult,
    family: Sequence[int],
) -> MotifBuildResult:
    removed = frozenset(family)
    motifs = tuple(
        motif for index, motif in enumerate(result.motifs) if index not in removed
    )
    if not motifs:
        raise ValueError("motif family deletion cannot remove every explicit motif")
    return replace(result, motifs=motifs)


def build_assignment_independent_motif_deletion_pair(
    result: MotifBuildResult,
    *,
    fact_ids: Sequence[str],
    fact_registry: FactRegistry | None = None,
) -> AssignmentIndependentMotifDeletionPair | None:
    if not result.ok or result.graph is None or len(result.motifs) < 2:
        return None
    registry = fact_registry or build_structure_fact_registry()
    molecule = Chem.MolFromSmiles(result.graph.canonical_smiles)
    if molecule is None:
        raise ValueError("motif deletion graph cannot be reparsed")
    candidates = []
    for fact_id in sorted(set(fact_ids)):
        fact = registry.get(fact_id)
        if fact.smarts is None:
            continue
        query = Chem.MolFromSmarts(fact.smarts)
        if query is None:
            raise ValueError(f"motif deletion fact SMARTS is invalid: {fact_id}")
        for match in sorted(molecule.GetSubstructMatches(query, uniquify=True)):
            match_atoms = frozenset(int(index) for index in match)
            for real_index, motif in enumerate(result.motifs):
                if not match_atoms.intersection(motif.atom_indices):
                    continue
                real_family, real_atoms = _motif_family(result, real_index)
                real_atom_set = frozenset(real_atoms)
                if (
                    len(real_family) == len(result.motifs)
                    or not match_atoms.issubset(real_atom_set)
                ):
                    continue
                for sham_index in range(len(result.motifs)):
                    sham_family, sham_atoms = _motif_family(result, sham_index)
                    sham_atom_set = frozenset(sham_atoms)
                    if (
                        len(sham_family) == len(result.motifs)
                        or real_atom_set.intersection(sham_atom_set)
                        or len(real_atom_set) != len(sham_atom_set)
                    ):
                        continue
                    identity = "\0".join(
                        (
                            result.graph.canonical_smiles,
                            fact_id,
                            ",".join(str(index) for index in match),
                            str(real_index),
                            str(sham_index),
                        )
                    )
                    candidates.append(
                        (
                            hashlib.sha256(identity.encode("utf-8")).hexdigest(),
                            fact_id,
                            real_family,
                            real_atoms,
                            sham_family,
                            sham_atoms,
                        )
                    )
    if not candidates:
        return None
    (
        _selection_key,
        fact_id,
        real_family,
        real_atoms,
        sham_family,
        sham_atoms,
    ) = min(candidates)
    return AssignmentIndependentMotifDeletionPair(
        target_fact_id=fact_id,
        baseline=result,
        real_deletion=_delete_motif_family(result, real_family),
        sham_deletion=_delete_motif_family(result, sham_family),
        real_removed_atom_indices=real_atoms,
        sham_removed_atom_indices=sham_atoms,
        matched_atom_count=len(real_atoms),
    )


def _validate_motif_variant_tensors(
    molecule_hashes: Sequence[str],
    baseline_tokens: Tensor,
    real_deletion_tokens: Tensor,
    sham_tokens: Tensor,
) -> None:
    expected_shape = (len(molecule_hashes), 16, 768)
    if (
        baseline_tokens.dtype != torch.float32
        or tuple(baseline_tokens.shape) != expected_shape
        or real_deletion_tokens.dtype != torch.float32
        or tuple(real_deletion_tokens.shape) != expected_shape
        or sham_tokens.dtype != torch.float32
        or tuple(sham_tokens.shape) != expected_shape
        or not all(
            bool(torch.isfinite(value).all())
            for value in (baseline_tokens, real_deletion_tokens, sham_tokens)
        )
    ):
        raise ValueError("motif cache requires paired FP32 [N,16,768] token sets")


def _write_motif_variant_shard(
    output_dir: Path,
    *,
    molecule_hashes: Sequence[str],
    baseline_tokens: Tensor,
    real_deletion_tokens: Tensor,
    sham_tokens: Tensor,
) -> dict:
    _validate_motif_variant_tensors(
        molecule_hashes,
        baseline_tokens,
        real_deletion_tokens,
        sham_tokens,
    )
    payload = {
        "molecule_hash": _hash_tensor(molecule_hashes),
        "baseline_tokens": baseline_tokens.detach().cpu(),
        "real_deletion_tokens": real_deletion_tokens.detach().cpu(),
        "sham_tokens": sham_tokens.detach().cpu(),
    }
    temporary = output_dir / ".motif-set.pt.tmp"
    torch.save(payload, temporary)
    digest = sha256_file(temporary)
    shard_path = output_dir / f"sha256-{digest}.pt"
    temporary.replace(shard_path)
    return {
        "path": shard_path.name,
        "sha256": digest,
        "size_bytes": shard_path.stat().st_size,
        "record_count": len(molecule_hashes),
    }


def _encode_motif_results(
    selected,
    results: Sequence[MotifBuildResult],
    *,
    device: str | torch.device,
) -> Tensor:
    hierarchy = collate_hierarchical_graphs(results).to(device)
    relations = build_packed_motif_relations(hierarchy).to(device)
    return selected.encode_tokens(hierarchy, relations)


def build_seed42_development_motif_set_cache(
    *,
    config: Mapping[str, Any],
    entry_manifest_path: str | Path,
    checkpoint_root: str | Path,
    chembl_manifest_path: str | Path,
    task_plan_manifest_path: str | Path,
    output_dir: str | Path,
    batch_size: int = 64,
    device: str | torch.device = "cpu",
    formal: bool = True,
) -> dict:
    if batch_size <= 0:
        raise ValueError("motif cache batch_size must be positive")
    selected = load_conditional_stage1b_encoder(
        config,
        entry_manifest_path=entry_manifest_path,
        checkpoint_root=checkpoint_root,
        device=device,
    )
    if selected.status != "pass":
        return {"status": "blocked", "reason": selected.reason}
    if (
        selected.attestation is None
        or selected.attestation.strict_loaded is not True
        or selected.selected_manifest is None
        or selected.selected_manifest.get("selected_seed") != 42
    ):
        raise ValueError("motif cache requires a strict-loaded seed-42 encoder")

    entry = dict(selected.selected_manifest)
    chembl_path = Path(chembl_manifest_path).expanduser().resolve()
    task_path = Path(task_plan_manifest_path).expanduser().resolve()
    records = load_chembl_development_records(chembl_path)
    task_records = load_development_task_plan(task_path)
    task_manifest = _read_json(task_path, label="development task-plan manifest")
    if task_manifest.get("chembl_data_manifest_sha256") != sha256_file(chembl_path):
        raise ValueError("motif cache task/data provenance differs")
    task_by_hash = {}
    for task in task_records:
        identity = task.get("molecule_hash")
        fact_ids = task.get("fact_ids")
        if (
            not is_sha256(identity)
            or identity in task_by_hash
            or not isinstance(fact_ids, list)
            or not all(isinstance(value, str) for value in fact_ids)
        ):
            raise ValueError("motif cache development task registry is invalid")
        task_by_hash[identity] = task

    registry = build_structure_fact_registry()
    eligible = []
    for record in records:
        identity = record["molecule_hash"]
        task = task_by_hash.get(identity)
        if task is None:
            raise ValueError("motif cache development task is missing")
        graph_result = build_molecular_graph(
            record["canonical_smiles"],
            molecule_id="chembl_development_motif_set",
            max_atoms=256,
        )
        if not graph_result.ok or graph_result.graph is None:
            raise ValueError("motif cache development graph cannot be rebuilt")
        graph = graph_result.graph
        if (
            not torch.equal(graph.x, record["graph_x"])
            or not torch.equal(graph.edge_index, record["graph_edge_index"])
            or not torch.equal(graph.edge_attr, record["graph_edge_attr"])
            or graph.net_charge != int(record["net_charge"].item())
        ):
            raise ValueError("motif cache development graph tensors changed")
        motifs = build_hierarchical_motifs(graph)
        pair = build_assignment_independent_motif_deletion_pair(
            motifs,
            fact_ids=task["fact_ids"],
            fact_registry=registry,
        )
        if pair is not None:
            eligible.append((identity, pair))
    if not eligible:
        raise ValueError("no assignment-independent motif deletion pairs are eligible")

    output = Path(output_dir).expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"immutable motif-set cache exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}.", dir=output.parent))
    shards = []
    try:
        for start in range(0, len(eligible), batch_size):
            batch = eligible[start : start + batch_size]
            baseline = _encode_motif_results(
                selected,
                [pair.baseline for _identity, pair in batch],
                device=device,
            )
            real = _encode_motif_results(
                selected,
                [pair.real_deletion for _identity, pair in batch],
                device=device,
            )
            sham = _encode_motif_results(
                selected,
                [pair.sham_deletion for _identity, pair in batch],
                device=device,
            )
            shards.append(
                _write_motif_variant_shard(
                    staging,
                    molecule_hashes=[identity for identity, _pair in batch],
                    baseline_tokens=baseline,
                    real_deletion_tokens=real,
                    sham_tokens=sham,
                )
            )
        candidate = entry["checkpoint_candidates"]["42"]
        common = entry["common_checkpoint_provenance"]
        runtime_versions = {
            "torch": torch.__version__,
            "rdkit": "2024.09.6",
            "ogb": "1.2.0",
        }
        provenance = {
            "conditional_entry_manifest_sha256": sha256_file(
                Path(entry_manifest_path).expanduser().resolve()
            ),
            "selected_checkpoint_manifest_sha256": candidate[
                "checkpoint_manifest_sha256"
            ],
            "stage1a_encoder_sha256": common["encoder_sha256"],
            "stage1b_bridge_sha256": candidate["bridge_sha256"],
            "stage1b_heads_sha256": candidate["heads_sha256"],
            "chembl_data_manifest_sha256": sha256_file(chembl_path),
            "task_plan_manifest_sha256": sha256_file(task_path),
            "fact_registry_sha256": registry.registry_sha256,
            "cache_code_sha256": sha256_file(Path(__file__)),
            "environment_sha256": canonical_json_sha256(runtime_versions),
            "count_contract_sha256": COUNT_CONTRACT_SHA256,
            "parser_contract_sha256": PARSER_CONTRACT_SHA256,
        }
        if any(not is_sha256(value) for value in provenance.values()):
            raise ValueError("motif cache provenance is invalid")
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "execution_version": EXECUTION_VERSION,
            "artifact_type": "stage2_motif_set_variant_cache",
            "status": "pass",
            "formal": formal,
            "source": (
                "conditional_seed42_stage1b"
                if formal
                else "synthetic_nonbenchmark"
            ),
            "selected_seed": 42,
            "split_role": "chembl_development",
            "parser_version": PARSER_VERSION,
            "count_contract_version": COUNT_CONTRACT_VERSION,
            "count_contract_sha256": COUNT_CONTRACT_SHA256,
            "parser_contract_sha256": PARSER_CONTRACT_SHA256,
            "input_record_count": len(records),
            "record_count": len(eligible),
            "ineligible_record_count": len(records) - len(eligible),
            "comparison_unit": "complete_six_motif_token_set",
            "selection_algorithm": (
                "positive_smarts_family_vs_disjoint_exact_atom_count_family_v1"
            ),
            "fixed_slot_interpretability_claimed": False,
            "shards": shards,
            "provenance": provenance,
            "runtime_versions": runtime_versions,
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


def _load_motif_variant_shard(path: Path, expected: Mapping) -> dict[str, Tensor]:
    if (
        not path.is_file()
        or path.stat().st_size != expected.get("size_bytes")
        or sha256_file(path) != expected.get("sha256")
    ):
        raise ValueError("motif-set cache shard hash or size mismatch")
    payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if not isinstance(payload, dict) or set(payload) != {
        "molecule_hash",
        "baseline_tokens",
        "real_deletion_tokens",
        "sham_tokens",
    } or not all(isinstance(value, Tensor) for value in payload.values()):
        raise ValueError("motif-set cache shard is not tensor-only")
    count = expected.get("record_count")
    if (
        not isinstance(count, int)
        or count <= 0
        or payload["molecule_hash"].dtype != torch.uint8
        or tuple(payload["molecule_hash"].shape) != (count, 32)
    ):
        raise ValueError("motif-set cache shard molecule hashes are invalid")
    _validate_motif_variant_tensors(
        [bytes(row.tolist()).hex() for row in payload["molecule_hash"]],
        payload["baseline_tokens"],
        payload["real_deletion_tokens"],
        payload["sham_tokens"],
    )
    return payload


def load_motif_set_variant_cache_manifest(manifest_path: str | Path) -> dict:
    path = Path(manifest_path).expanduser().resolve()
    manifest = _read_json(path, label="motif-set cache manifest")
    provenance = manifest.get("provenance", manifest.get("provenance_hashes"))
    if (
        manifest.get("schema_version") != SCHEMA_VERSION
        or manifest.get("execution_version") != EXECUTION_VERSION
        or manifest.get("artifact_type") != "stage2_motif_set_variant_cache"
        or manifest.get("status") != "pass"
        or not isinstance(manifest.get("formal"), bool)
        or manifest.get("source")
        != (
            "conditional_seed42_stage1b"
            if manifest.get("formal")
            else "synthetic_nonbenchmark"
        )
        or manifest.get("comparison_unit") != "complete_six_motif_token_set"
        or manifest.get("fixed_slot_interpretability_claimed") is not False
        or manifest.get("parser_version") != PARSER_VERSION
        or manifest.get("count_contract_version") != COUNT_CONTRACT_VERSION
        or manifest.get("count_contract_sha256") != COUNT_CONTRACT_SHA256
        or manifest.get("parser_contract_sha256") != PARSER_CONTRACT_SHA256
        or not has_candidate_isolation_fields(manifest)
        or manifest.get("sealed_data_accessed") is not False
        or not isinstance(provenance, dict)
        or not provenance
        or any(not is_sha256(value) for value in provenance.values())
    ):
        raise ValueError("motif-set cache manifest identity is invalid")
    shards = manifest.get("shards")
    if shards is None and isinstance(manifest.get("shard"), dict):
        shard = dict(manifest["shard"])
        shard["record_count"] = manifest.get("record_count")
        shards = [shard]
    if not isinstance(shards, list) or not shards:
        raise ValueError("motif-set cache shard registry is invalid")
    count = 0
    for shard in shards:
        if not isinstance(shard, dict):
            raise ValueError("motif-set cache shard registry is invalid")
        relative = shard.get("path")
        shard_path = (
            (path.parent / relative).resolve() if isinstance(relative, str) else None
        )
        if shard_path is None or not shard_path.is_relative_to(path.parent):
            raise ValueError("motif-set cache shard path is invalid")
        _load_motif_variant_shard(shard_path, shard)
        count += int(shard["record_count"])
    if count != manifest.get("record_count"):
        raise ValueError("motif-set cache total record count is invalid")
    return manifest


def load_motif_set_variant_token_index(
    manifest_path: str | Path,
    *,
    require_formal: bool = True,
) -> tuple[dict, dict[str, tuple[Tensor, Tensor, Tensor]]]:
    path = Path(manifest_path).expanduser().resolve()
    manifest = load_motif_set_variant_cache_manifest(path)
    if (
        require_formal
        and (
            manifest.get("formal") is not True
            or manifest.get("split_role") != "chembl_development"
            or manifest.get("selected_seed") != 42
        )
    ):
        raise ValueError("graph-use motif cache is not a formal development artifact")
    shards = manifest.get("shards")
    if not isinstance(shards, list) or not shards:
        raise ValueError("graph-use motif cache requires a sharded formal artifact")
    index: dict[str, tuple[Tensor, Tensor, Tensor]] = {}
    for shard in shards:
        shard_path = (path.parent / shard["path"]).resolve()
        payload = _load_motif_variant_shard(shard_path, shard)
        for row, hash_row in enumerate(payload["molecule_hash"]):
            identity = bytes(hash_row.tolist()).hex()
            if identity in index:
                raise ValueError("graph-use motif cache contains duplicate molecules")
            index[identity] = (
                payload["baseline_tokens"][row],
                payload["real_deletion_tokens"][row],
                payload["sham_tokens"][row],
            )
    if len(index) != manifest.get("record_count"):
        raise ValueError("graph-use motif cache index count is invalid")
    return manifest, index


def write_motif_set_variant_cache(
    *,
    output_dir: str | Path,
    molecule_hashes: Sequence[str],
    baseline_tokens: Tensor,
    real_deletion_tokens: Tensor,
    sham_tokens: Tensor,
    provenance_hashes: Mapping[str, str],
) -> dict:
    expected_shape = tuple(baseline_tokens.shape)
    if (
        baseline_tokens.dtype != torch.float32
        or expected_shape != (len(molecule_hashes), 16, 768)
        or tuple(real_deletion_tokens.shape) != expected_shape
        or tuple(sham_tokens.shape) != expected_shape
        or real_deletion_tokens.dtype != torch.float32
        or sham_tokens.dtype != torch.float32
        or not all(
            bool(torch.isfinite(value).all())
            for value in (baseline_tokens, real_deletion_tokens, sham_tokens)
        )
    ):
        raise ValueError("motif cache requires paired FP32 [N,16,768] token sets")
    if (
        not provenance_hashes
        or any(not is_sha256(value) for value in provenance_hashes.values())
    ):
        raise ValueError("motif cache provenance must contain SHA256 values")
    payload = {
        "molecule_hash": _hash_tensor(molecule_hashes),
        "baseline_tokens": baseline_tokens.detach().cpu(),
        "real_deletion_tokens": real_deletion_tokens.detach().cpu(),
        "sham_tokens": sham_tokens.detach().cpu(),
    }
    output = Path(output_dir).expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"immutable motif-set cache exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}.", dir=output.parent))
    try:
        temporary = staging / ".motif-set.pt.tmp"
        torch.save(payload, temporary)
        digest = sha256_file(temporary)
        shard_path = staging / f"sha256-{digest}.pt"
        temporary.replace(shard_path)
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "execution_version": EXECUTION_VERSION,
            "artifact_type": "stage2_motif_set_variant_cache",
            "status": "pass",
            "formal": False,
            "source": "synthetic_nonbenchmark",
            "parser_version": PARSER_VERSION,
            "count_contract_version": COUNT_CONTRACT_VERSION,
            "count_contract_sha256": COUNT_CONTRACT_SHA256,
            "parser_contract_sha256": PARSER_CONTRACT_SHA256,
            "record_count": len(molecule_hashes),
            "comparison_unit": "complete_six_motif_token_set",
            "fixed_slot_interpretability_claimed": False,
            "shard": {
                "path": shard_path.name,
                "sha256": digest,
                "size_bytes": shard_path.stat().st_size,
            },
            "provenance_hashes": dict(provenance_hashes),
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
