from __future__ import annotations

import hashlib
import json
import shutil
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
from torch import Tensor

from .graph_encoder import sha256_file
from .stage1b_pretraining import Stage1BCollator
from .stage1b_v2_data import Stage1BV2ShardDataset
from .stage1b_v2_static_supervision import build_static_motif_supervision
from .zinc250k_preprocess import load_stage1b_shard


OPTIMIZED_EXECUTION_VERSION = "stage1b_v2_static_batched_v1"
OPTIMIZED_SCHEMA_VERSION = 3

STATIC_FIELD_REGISTRY = {
    "static_motif_atom_counts": "int32[M,sum(atom_cardinalities)]",
    "static_motif_bond_counts": "int32[M,sum(bond_cardinalities)]",
    "static_motif_bond_mask": "bool[M]",
    "static_motif_structural_counts": "int32[M,3]",
    "static_relation_index": "int64[2,R]",
    "static_relation_attr": "float32[R,4]",
    "static_diversity_order": "int64[M]",
    "static_target_base_window": "int64[]",
    "corrupted_static_relation_index": "int64[2,Rc]",
    "corrupted_static_relation_attr": "float32[Rc,4]",
    "corrupted_static_diversity_order": "int64[Mc]",
}


def static_field_registry_hash() -> str:
    payload = json.dumps(
        STATIC_FIELD_REGISTRY, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _static_relation_fields(prefix: str, static) -> dict[str, torch.Tensor]:
    return {
        f"{prefix}static_relation_index": static.relations.relation_index.cpu(),
        f"{prefix}static_relation_attr": static.relations.relation_attr.cpu(),
        f"{prefix}static_diversity_order": static.relations.diversity_order.cpu(),
    }


def attach_static_execution_fields(record: Mapping[str, Any]) -> dict[str, Any]:
    """Mechanically enrich one tensor-only schema-v2 record."""

    collator = Stage1BCollator(torch.zeros(10), torch.ones(10))
    batch = collator([record])
    correct = build_static_motif_supervision(batch.hierarchy)
    optimized = dict(record)
    optimized.update(
        {
            "static_motif_atom_counts": correct.counts.atom_counts.cpu(),
            "static_motif_bond_counts": correct.counts.bond_counts.cpu(),
            "static_motif_bond_mask": correct.counts.bond_mask.cpu(),
            "static_motif_structural_counts": correct.counts.structural_counts.cpu(),
            "static_target_base_window": correct.target_base_window[0].cpu(),
        }
    )
    optimized.update(_static_relation_fields("", correct))
    if batch.corrupted_hierarchy is not None:
        corrupted = build_static_motif_supervision(batch.corrupted_hierarchy)
        optimized.update(_static_relation_fields("corrupted_", corrupted))
    else:
        optimized.update(
            {
                "corrupted_static_relation_index": torch.empty(
                    (2, 0), dtype=torch.long
                ),
                "corrupted_static_relation_attr": torch.empty(
                    (0, 4), dtype=torch.float32
                ),
                "corrupted_static_diversity_order": torch.empty(
                    0, dtype=torch.long
                ),
            }
        )
    missing = set(STATIC_FIELD_REGISTRY) - optimized.keys()
    if missing:
        raise RuntimeError(f"static execution record is incomplete: {sorted(missing)}")
    return optimized


def _slice_static_fields(static, molecule_index: int, *, prefix: str) -> dict[str, Tensor]:
    motif_start = int(static.relations.motif_ptr[molecule_index])
    motif_stop = int(static.relations.motif_ptr[molecule_index + 1])
    left, right = static.relations.relation_index
    relation_mask = (
        (left >= motif_start)
        & (left < motif_stop)
        & (right >= motif_start)
        & (right < motif_stop)
    )
    diversity_start = int(static.relations.diversity_ptr[molecule_index])
    diversity_stop = int(static.relations.diversity_ptr[molecule_index + 1])
    return {
        f"{prefix}static_relation_index": (
            static.relations.relation_index[:, relation_mask] - motif_start
        ).cpu(),
        f"{prefix}static_relation_attr": static.relations.relation_attr[
            relation_mask
        ].cpu(),
        f"{prefix}static_diversity_order": (
            static.relations.diversity_order[diversity_start:diversity_stop]
            - motif_start
        ).cpu(),
    }


def attach_static_execution_fields_batch(
    records: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Vectorized migration helper with scalar-path-identical record fields."""

    if not records:
        return []
    collator = Stage1BCollator(torch.zeros(10), torch.ones(10))
    batch = collator(records)
    correct = build_static_motif_supervision(batch.hierarchy)
    optimized = []
    for molecule_index, record in enumerate(records):
        motif_start = int(correct.counts.motif_ptr[molecule_index])
        motif_stop = int(correct.counts.motif_ptr[molecule_index + 1])
        item = dict(record)
        item.update(
            {
                "static_motif_atom_counts": correct.counts.atom_counts[
                    motif_start:motif_stop
                ].cpu(),
                "static_motif_bond_counts": correct.counts.bond_counts[
                    motif_start:motif_stop
                ].cpu(),
                "static_motif_bond_mask": correct.counts.bond_mask[
                    motif_start:motif_stop
                ].cpu(),
                "static_motif_structural_counts": correct.counts.structural_counts[
                    motif_start:motif_stop
                ].cpu(),
                "static_target_base_window": correct.target_base_window[
                    molecule_index
                ].cpu(),
            }
        )
        item.update(_slice_static_fields(correct, molecule_index, prefix=""))
        optimized.append(item)

    corrupted = None
    if batch.corrupted_hierarchy is not None:
        corrupted = build_static_motif_supervision(batch.corrupted_hierarchy)
    corrupted_index = 0
    for item, record in zip(optimized, records, strict=True):
        if bool(record["corruption_available"]):
            assert corrupted is not None
            item.update(
                _slice_static_fields(
                    corrupted, corrupted_index, prefix="corrupted_"
                )
            )
            corrupted_index += 1
        else:
            item.update(
                {
                    "corrupted_static_relation_index": torch.empty(
                        (2, 0), dtype=torch.long
                    ),
                    "corrupted_static_relation_attr": torch.empty(
                        (0, 4), dtype=torch.float32
                    ),
                    "corrupted_static_diversity_order": torch.empty(
                        0, dtype=torch.long
                    ),
                }
            )
        missing = set(STATIC_FIELD_REGISTRY) - item.keys()
        if missing:
            raise RuntimeError(
                f"static execution record is incomplete: {sorted(missing)}"
            )
    return optimized


def _benchmark_exclusion_hash(parent: Mapping[str, Any]) -> str:
    direct = parent.get("benchmark_exclusion_hash")
    if direct:
        return str(direct)
    historical_root = Path(str(parent.get("historical_root", ""))).expanduser()
    historical_path = historical_root / "manifest.json"
    if not historical_path.is_file():
        raise RuntimeError("parent manifest cannot prove benchmark exclusion provenance")
    expected = str(parent.get("historical_manifest_sha256", ""))
    actual = sha256_file(historical_path)
    if expected and actual != expected:
        raise RuntimeError("historical manifest hash differs from the parent manifest")
    historical = json.loads(historical_path.read_text(encoding="utf-8"))
    value = historical.get("exclusion_manifest_sha256")
    if not value:
        raise RuntimeError("historical manifest lacks benchmark exclusion hash")
    return str(value)


def _migrate_one_shard(
    *,
    split: str,
    shard_index: int,
    shard_name: str,
    expected_count: int,
    parent_root: str,
    temporary_root: str,
    static_batch_size: int,
) -> tuple[str, int, str, int, str]:
    source = Path(parent_root) / shard_name
    destination = Path(temporary_root) / shard_name
    records = load_stage1b_shard(source)
    if len(records) != expected_count:
        raise RuntimeError(f"parent shard count mismatch: {shard_name}")
    optimized_records = []
    for start in range(0, len(records), static_batch_size):
        optimized_records.extend(
            attach_static_execution_fields_batch(
                records[start : start + static_batch_size]
            )
        )
    torch.save(optimized_records, destination)
    reloaded = load_stage1b_shard(destination)
    if len(reloaded) != len(records):
        raise RuntimeError(f"optimized shard validation failed: {shard_name}")
    if [item["molecule_id"] for item in reloaded] != [
        item["molecule_id"] for item in records
    ]:
        raise RuntimeError(f"optimized shard changed sample order: {shard_name}")
    return split, shard_index, shard_name, len(reloaded), sha256_file(destination)


def migrate_stage1b_v2_optimized_data(
    *,
    parent_root: str | Path,
    output_dir: str | Path,
    static_batch_size: int = 64,
    migration_workers: int = 4,
) -> dict[str, Any]:
    if static_batch_size <= 0:
        raise ValueError("static migration batch size must be positive")
    if migration_workers <= 0:
        raise ValueError("migration worker count must be positive")
    parent_root = Path(parent_root).expanduser().resolve()
    parent_manifest_path = parent_root / "manifest.json"
    parent = json.loads(parent_manifest_path.read_text(encoding="utf-8"))
    if parent.get("status") != "pass" or parent.get("schema_version") != 2:
        raise RuntimeError("optimized migration requires a passing schema-v2 parent")
    output = Path(output_dir).expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"optimized Stage 1B-v2 data already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.tmp")
    if temporary.exists():
        raise FileExistsError(f"stale optimized migration path exists: {temporary}")
    temporary.mkdir()

    output_shards: dict[str, list[str]] = {}
    output_counts: dict[str, list[int]] = {}
    output_hashes: dict[str, list[str]] = {}
    try:
        tasks = []
        for split, shard_names in parent["shards"].items():
            output_shards[split] = list(shard_names)
            output_counts[split] = [0] * len(shard_names)
            output_hashes[split] = [""] * len(shard_names)
            for shard_index, (shard_name, expected_count) in enumerate(
                zip(
                    shard_names,
                    parent["shard_record_counts"][split],
                    strict=True,
                )
            ):
                tasks.append(
                    {
                        "split": split,
                        "shard_index": shard_index,
                        "shard_name": shard_name,
                        "expected_count": int(expected_count),
                        "parent_root": str(parent_root),
                        "temporary_root": str(temporary),
                        "static_batch_size": static_batch_size,
                    }
                )
        if migration_workers == 1:
            results = [_migrate_one_shard(**task) for task in tasks]
        else:
            results = []
            with ProcessPoolExecutor(max_workers=migration_workers) as executor:
                futures = [executor.submit(_migrate_one_shard, **task) for task in tasks]
                for future in as_completed(futures):
                    results.append(future.result())
        for split, shard_index, shard_name, count, digest in results:
            if output_shards[split][shard_index] != shard_name:
                raise RuntimeError("parallel migration changed shard ordering")
            output_counts[split][shard_index] = count
            output_hashes[split][shard_index] = digest

        split_counts = {
            split: sum(values) for split, values in output_counts.items()
        }
        if split_counts != {
            key: int(value) for key, value in parent["split_counts"].items()
        }:
            raise RuntimeError("optimized split counts differ from schema-v2 parent")
        manifest = {
            "schema_version": OPTIMIZED_SCHEMA_VERSION,
            "execution_version": OPTIMIZED_EXECUTION_VERSION,
            "status": "pass",
            "dataset_role": "stage1b_v2_optimized_execution",
            "parent_root": str(parent_root),
            "parent_dataset_manifest_sha256": sha256_file(parent_manifest_path),
            "canonical_dataset_hash": parent["canonical_dataset_hash"],
            "split_hash": parent["split_hash"],
            "source_sha256": parent.get("source_sha256"),
            "split_roles": parent["split_roles"],
            "split_counts": split_counts,
            "split_scaffold_counts": parent.get("split_scaffold_counts", {}),
            "descriptor_train_mean": parent["descriptor_train_mean"],
            "descriptor_train_std": parent["descriptor_train_std"],
            "benchmark_exclusion_hash": _benchmark_exclusion_hash(parent),
            "candidate_library_accessed": False,
            "sealed_data_accessed": False,
            "static_migration_batch_size": static_batch_size,
            "migration_workers": migration_workers,
            "static_field_registry": STATIC_FIELD_REGISTRY,
            "static_field_registry_hash": static_field_registry_hash(),
            "shards": output_shards,
            "shard_record_counts": output_counts,
            "shard_sha256": output_hashes,
        }
        (temporary / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        temporary.replace(output)
        return manifest
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise


class Stage1BV2OptimizedShardDataset(Stage1BV2ShardDataset):
    def __init__(self, root: str | Path, **kwargs: Any):
        manifest = json.loads(
            (Path(root).expanduser().resolve() / "manifest.json").read_text(
                encoding="utf-8"
            )
        )
        if manifest.get("schema_version") != OPTIMIZED_SCHEMA_VERSION:
            raise RuntimeError("optimized execution requires schema version 3")
        if manifest.get("execution_version") != OPTIMIZED_EXECUTION_VERSION:
            raise RuntimeError("optimized execution version is missing or unsupported")
        if manifest.get("static_field_registry_hash") != static_field_registry_hash():
            raise RuntimeError("optimized static-field registry hash mismatch")
        super().__init__(root, **kwargs)
