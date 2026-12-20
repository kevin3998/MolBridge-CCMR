from __future__ import annotations

import bisect
import hashlib
import json
from collections import Counter, OrderedDict
from pathlib import Path
from typing import Iterator

import torch
from torch.utils.data import Dataset

from .graph_encoder import sha256_file
from .zinc250k_preprocess import load_stage1b_shard


V2_SPLIT_ROLES = {
    "train": "optimization",
    "calibration": "gate_calibration_only",
    "validation": "checkpoint_selection_only",
    "historical_test": "post_hoc_only",
}


def _iter_records(root: Path, manifest: dict, split: str) -> Iterator[dict]:
    for shard_name in manifest["shards"][split]:
        yield from load_stage1b_shard(root / shard_name)


def _assign_train_scaffolds(
    scaffold_counts: Counter[str],
    *,
    train_fraction: float,
) -> dict[str, str]:
    if not 0.0 < train_fraction < 1.0:
        raise ValueError("v2 train fraction must lie strictly between zero and one")
    total = sum(scaffold_counts.values())
    train_target = train_fraction * total
    calibration_target = (1.0 - train_fraction) * total
    assigned: dict[str, str] = {}
    train_count = 0
    calibration_count = 0
    for scaffold, count in sorted(
        scaffold_counts.items(), key=lambda item: (-item[1], item[0])
    ):
        train_fill = train_count / max(train_target, 1e-12)
        calibration_fill = calibration_count / max(calibration_target, 1e-12)
        destination = "train" if train_fill <= calibration_fill else "calibration"
        assigned[scaffold] = destination
        if destination == "train":
            train_count += count
        else:
            calibration_count += count
    if train_count == 0 or calibration_count == 0:
        raise ValueError("whole-scaffold v2 split produced an empty partition")
    return assigned


class _StreamingShardWriter:
    def __init__(self, output: Path, shard_size: int):
        self.output = output
        self.shard_size = shard_size
        self.buffers = {name: [] for name in V2_SPLIT_ROLES}
        self.shards = {name: [] for name in V2_SPLIT_ROLES}
        self.shard_counts = {name: [] for name in V2_SPLIT_ROLES}
        self.split_ids = {name: [] for name in V2_SPLIT_ROLES}
        self.split_hashes = {name: [] for name in V2_SPLIT_ROLES}

    def add(self, split: str, record: dict) -> None:
        self.buffers[split].append(record)
        self.split_ids[split].append(str(record["molecule_id"]))
        canonical = str(record["canonical_smiles"])
        self.split_hashes[split].append(
            hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        )
        if len(self.buffers[split]) >= self.shard_size:
            self._flush(split)

    def _flush(self, split: str) -> None:
        if not self.buffers[split]:
            return
        shard_index = len(self.shards[split])
        name = f"{split}-{shard_index:05d}.pt"
        torch.save(self.buffers[split], self.output / name)
        self.shards[split].append(name)
        self.shard_counts[split].append(len(self.buffers[split]))
        self.buffers[split] = []

    def finish(self) -> None:
        for split in V2_SPLIT_ROLES:
            self._flush(split)


def migrate_stage1b_v2_splits(
    *,
    historical_root: str | Path,
    output_dir: str | Path,
    train_fraction: float = 0.9,
    shard_size: int = 4_096,
) -> dict:
    """Create v2 train/calibration while preserving validation and old-test roles."""

    if shard_size <= 0:
        raise ValueError("v2 shard size must be positive")
    historical = Path(historical_root).expanduser().resolve()
    historical_manifest_path = historical / "manifest.json"
    historical_manifest = json.loads(
        historical_manifest_path.read_text(encoding="utf-8")
    )
    if historical_manifest.get("status") != "pass":
        raise RuntimeError("historical Stage 1B manifest is not pass")
    required_splits = {"train", "validation", "test"}
    if not required_splits.issubset(historical_manifest.get("shards", {})):
        raise ValueError("historical Stage 1B manifest lacks required splits")

    scaffold_counts: Counter[str] = Counter()
    for record in _iter_records(historical, historical_manifest, "train"):
        scaffold_counts[str(record["scaffold"])] += 1
    scaffold_assignment = _assign_train_scaffolds(
        scaffold_counts, train_fraction=train_fraction
    )

    output = Path(output_dir).expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"v2 processed data already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.tmp")
    if temporary.exists():
        raise FileExistsError(f"stale v2 preprocessing path exists: {temporary}")
    temporary.mkdir()
    writer = _StreamingShardWriter(temporary, shard_size)
    descriptor_sum = torch.zeros(10, dtype=torch.float64)
    descriptor_square_sum = torch.zeros(10, dtype=torch.float64)
    descriptor_count = 0
    split_scaffolds = {name: set() for name in V2_SPLIT_ROLES}

    for record in _iter_records(historical, historical_manifest, "train"):
        scaffold = str(record["scaffold"])
        destination = scaffold_assignment[scaffold]
        writer.add(destination, record)
        split_scaffolds[destination].add(scaffold)
        if destination == "train":
            descriptors = record["target_descriptors"].double()
            descriptor_sum += descriptors
            descriptor_square_sum += descriptors.square()
            descriptor_count += 1
    for record in _iter_records(historical, historical_manifest, "validation"):
        writer.add("validation", record)
        split_scaffolds["validation"].add(str(record["scaffold"]))
    for record in _iter_records(historical, historical_manifest, "test"):
        writer.add("historical_test", record)
        split_scaffolds["historical_test"].add(str(record["scaffold"]))
    writer.finish()

    if descriptor_count == 0:
        raise RuntimeError("v2 training split has no descriptor statistics")
    descriptor_mean = descriptor_sum / descriptor_count
    variance = descriptor_square_sum / descriptor_count - descriptor_mean.square()
    descriptor_std = variance.clamp_min(0).sqrt().clamp_min(1e-8)
    split_counts = {
        name: len(writer.split_ids[name]) for name in V2_SPLIT_ROLES
    }
    split_payload = {
        name: writer.split_ids[name] for name in V2_SPLIT_ROLES
    }
    canonical_payload = {
        name: writer.split_hashes[name] for name in V2_SPLIT_ROLES
    }
    train_calibration_overlap = (
        split_scaffolds["train"] & split_scaffolds["calibration"]
    )
    manifest = {
        "schema_version": 2,
        "status": "pass" if not train_calibration_overlap else "fail",
        "dataset_role": "stage1b_v2_development",
        "historical_root": str(historical),
        "historical_manifest_sha256": sha256_file(historical_manifest_path),
        "historical_canonical_dataset_hash": historical_manifest.get(
            "canonical_dataset_hash"
        ),
        "historical_split_hash": historical_manifest.get("split_hash"),
        "source_sha256": historical_manifest.get("source_sha256"),
        "train_fraction_of_historical_train": train_fraction,
        "calibration_fraction_of_historical_train": 1.0 - train_fraction,
        "split_roles": V2_SPLIT_ROLES,
        "historical_test_used_for_v2_design": True,
        "historical_test_confirmatory": False,
        "split_counts": split_counts,
        "split_scaffold_counts": {
            name: len(values) for name, values in split_scaffolds.items()
        },
        "train_calibration_scaffold_overlap_count": len(
            train_calibration_overlap
        ),
        "split_hash": hashlib.sha256(
            json.dumps(
                split_payload, sort_keys=True, separators=(",", ":")
            ).encode("utf-8")
        ).hexdigest(),
        "canonical_dataset_hash": hashlib.sha256(
            json.dumps(
                canonical_payload, sort_keys=True, separators=(",", ":")
            ).encode("utf-8")
        ).hexdigest(),
        "descriptor_train_mean": descriptor_mean.float().tolist(),
        "descriptor_train_std": descriptor_std.float().tolist(),
        "shards": writer.shards,
        "shard_record_counts": writer.shard_counts,
    }
    (temporary / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    temporary.replace(output)
    return manifest


class Stage1BV2ShardDataset(Dataset):
    def __init__(
        self,
        root: str | Path,
        *,
        split: str,
        cache_size: int = 1,
        allow_post_hoc: bool = False,
    ):
        self.root = Path(root).expanduser().resolve()
        self.manifest = json.loads(
            (self.root / "manifest.json").read_text(encoding="utf-8")
        )
        if self.manifest.get("status") != "pass":
            raise RuntimeError("Stage 1B-v2 preprocessing manifest is not pass")
        if split not in V2_SPLIT_ROLES:
            raise ValueError(f"unsupported Stage 1B-v2 split: {split!r}")
        if split == "historical_test" and not allow_post_hoc:
            raise PermissionError("historical v1 test is post-hoc-only in Stage 1B-v2")
        if cache_size <= 0:
            raise ValueError("cache_size must be positive")
        self.split = split
        self.shard_paths = tuple(
            self.root / name for name in self.manifest["shards"][split]
        )
        self.shard_lengths = tuple(
            int(value)
            for value in self.manifest["shard_record_counts"][split]
        )
        self.cumulative = []
        total = 0
        for length in self.shard_lengths:
            total += length
            self.cumulative.append(total)
        if total != int(self.manifest["split_counts"][split]):
            raise ValueError("v2 shard count does not match manifest")
        self.cache_size = cache_size
        self._cache: OrderedDict[int, list[dict]] = OrderedDict()
        self.descriptor_mean = torch.tensor(
            self.manifest["descriptor_train_mean"], dtype=torch.float32
        )
        self.descriptor_std = torch.tensor(
            self.manifest["descriptor_train_std"], dtype=torch.float32
        )

    @property
    def shard_ranges(self) -> tuple[range, ...]:
        start = 0
        ranges = []
        for length in self.shard_lengths:
            ranges.append(range(start, start + length))
            start += length
        return tuple(ranges)

    def __len__(self) -> int:
        return self.cumulative[-1] if self.cumulative else 0

    def _load_shard(self, shard_index: int) -> list[dict]:
        if shard_index in self._cache:
            records = self._cache.pop(shard_index)
            self._cache[shard_index] = records
            return records
        records = load_stage1b_shard(self.shard_paths[shard_index])
        self._cache[shard_index] = records
        while len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)
        return records

    def __getitem__(self, index: int) -> dict:
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError(index)
        shard_index = bisect.bisect_right(self.cumulative, index)
        start = self.cumulative[shard_index - 1] if shard_index else 0
        return self._load_shard(shard_index)[index - start]
