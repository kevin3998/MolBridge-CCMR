from __future__ import annotations

import bisect
import json
import math
import random
from collections import OrderedDict
from pathlib import Path
from typing import Iterator

from torch.utils.data import Dataset, Sampler

from .zinc250k_preprocess import load_stage1b_shard


class Stage1BShardDataset(Dataset):
    """Map-style dataset with a small shard cache and no eager concatenation."""

    def __init__(self, root: str | Path, *, split: str, cache_size: int = 1):
        self.root = Path(root).expanduser().resolve()
        self.manifest = json.loads((self.root / "manifest.json").read_text(encoding="utf-8"))
        if self.manifest.get("status") != "pass":
            raise RuntimeError("Stage 1B preprocessing manifest status is not pass.")
        if split not in ("train", "validation", "test"):
            raise ValueError(f"Unsupported Stage 1B split: {split!r}.")
        if cache_size <= 0:
            raise ValueError("cache_size must be positive.")
        self.split = split
        self.shard_paths = tuple(self.root / name for name in self.manifest["shards"][split])
        recorded_counts = self.manifest.get("shard_record_counts", {}).get(split)
        if recorded_counts is None:
            self.shard_lengths = tuple(len(load_stage1b_shard(path)) for path in self.shard_paths)
        else:
            self.shard_lengths = tuple(int(value) for value in recorded_counts)
        self.cumulative = []
        total = 0
        for length in self.shard_lengths:
            total += length
            self.cumulative.append(total)
        expected = int(self.manifest["split_counts"][split])
        if total != expected:
            raise ValueError(
                f"Stage 1B shard counts for {split} sum to {total}, expected {expected}."
            )
        self.cache_size = cache_size
        self._cache: OrderedDict[int, list[dict]] = OrderedDict()
        self.descriptor_mean = self._statistics("descriptor_train_mean")
        self.descriptor_std = self._statistics("descriptor_train_std")

    @staticmethod
    def _tensor(values):
        import torch

        return torch.tensor(values, dtype=torch.float32)

    def _statistics(self, key: str):
        values = self.manifest.get(key)
        if not isinstance(values, list) or len(values) != 10:
            raise ValueError(f"Stage 1B manifest requires {key} with length 10.")
        return self._tensor(values)

    @property
    def loaded_shard_count(self) -> int:
        return len(self._cache)

    @property
    def shard_ranges(self) -> tuple[range, ...]:
        ranges = []
        start = 0
        for length in self.shard_lengths:
            ranges.append(range(start, start + length))
            start += length
        return tuple(ranges)

    def __len__(self) -> int:
        return self.cumulative[-1] if self.cumulative else 0

    def _load_shard(self, shard_index: int) -> list[dict]:
        if shard_index in self._cache:
            values = self._cache.pop(shard_index)
            self._cache[shard_index] = values
            return values
        values = load_stage1b_shard(self.shard_paths[shard_index])
        self._cache[shard_index] = values
        while len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)
        return values

    def __getitem__(self, index: int) -> dict:
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError(index)
        shard_index = bisect.bisect_right(self.cumulative, index)
        shard_start = self.cumulative[shard_index - 1] if shard_index else 0
        return self._load_shard(shard_index)[index - shard_start]


class ShardAwareDistributedSampler(Sampler[int]):
    """Shuffle shards and their records while retaining sequential shard access."""

    def __init__(
        self,
        dataset: Stage1BShardDataset,
        *,
        num_replicas: int = 1,
        rank: int = 0,
        seed: int = 0,
        drop_last_batch_size: int | None = None,
    ):
        if num_replicas <= 0 or not 0 <= rank < num_replicas:
            raise ValueError("Invalid distributed sampler rank configuration.")
        self.dataset = dataset
        self.num_replicas = num_replicas
        self.rank = rank
        self.seed = seed
        if drop_last_batch_size is not None and drop_last_batch_size <= 0:
            raise ValueError("drop_last_batch_size must be positive when provided.")
        self.drop_last_batch_size = drop_last_batch_size
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def _ordered_indices(self) -> list[int]:
        rng = random.Random(self.seed + self.epoch)
        shard_indices = list(range(len(self.dataset.shard_ranges)))
        rng.shuffle(shard_indices)
        ordered: list[int] = []
        for shard_index in shard_indices:
            values = list(self.dataset.shard_ranges[shard_index])
            rng.shuffle(values)
            ordered.extend(values)
        return ordered

    def __iter__(self) -> Iterator[int]:
        ordered = self._ordered_indices()
        if self.drop_last_batch_size is not None:
            global_batch = self.num_replicas * self.drop_last_batch_size
            ordered = ordered[: len(ordered) // global_batch * global_batch]
        return iter(ordered[self.rank :: self.num_replicas])

    def __len__(self) -> int:
        if self.drop_last_batch_size is not None:
            global_batch = self.num_replicas * self.drop_last_batch_size
            usable = len(self.dataset) // global_batch * global_batch
            return usable // self.num_replicas
        remaining = max(len(self.dataset) - self.rank, 0)
        return math.ceil(remaining / self.num_replicas)
