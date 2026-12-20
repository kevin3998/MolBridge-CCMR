"""Deterministic hash-ordered sampler with exact resume position."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Sequence

from .hashing import canonical_json_sha256, is_sha256


@dataclass
class ResumableEpochSampler:
    molecule_hashes: Sequence[str]
    batch_size: int
    seed: int

    def __post_init__(self) -> None:
        self.molecule_hashes = tuple(self.molecule_hashes)
        if (
            not self.molecule_hashes
            or len(set(self.molecule_hashes)) != len(self.molecule_hashes)
            or any(not is_sha256(value) for value in self.molecule_hashes)
            or self.batch_size <= 0
        ):
            raise ValueError("sampler requires unique SHA256 identities and batch_size > 0")
        self.epoch = 0
        self.position = 0
        self._refresh_order()

    def _refresh_order(self) -> None:
        self.order = tuple(
            sorted(
                range(len(self.molecule_hashes)),
                key=lambda index: hashlib.sha256(
                    (
                        f"sampler\0{self.molecule_hashes[index]}\0"
                        f"{self.epoch}\0{self.seed}"
                    ).encode("utf-8")
                ).hexdigest(),
            )
        )
        self.order_hash = canonical_json_sha256(list(self.order))

    def set_epoch(self, epoch: int) -> None:
        if epoch < 0:
            raise ValueError("sampler epoch must be non-negative")
        self.epoch = epoch
        self.position = 0
        self._refresh_order()

    def next_batch_indices(self) -> tuple[int, ...]:
        if self.position >= len(self.order):
            raise StopIteration
        end = min(self.position + self.batch_size, len(self.order))
        batch = self.order[self.position : end]
        self.position = end
        return batch

    def state_dict(self) -> dict:
        return {
            "dataset_sha256": canonical_json_sha256(list(self.molecule_hashes)),
            "batch_size": self.batch_size,
            "seed": self.seed,
            "epoch": self.epoch,
            "position": self.position,
            "order_hash": self.order_hash,
        }

    def load_state_dict(self, state: dict) -> None:
        expected_keys = {
            "dataset_sha256",
            "batch_size",
            "seed",
            "epoch",
            "position",
            "order_hash",
        }
        if set(state) != expected_keys:
            raise ValueError("sampler state fields mismatch")
        if (
            state["dataset_sha256"]
            != canonical_json_sha256(list(self.molecule_hashes))
            or state["batch_size"] != self.batch_size
            or state["seed"] != self.seed
        ):
            raise ValueError("sampler configuration mismatch")
        self.epoch = int(state["epoch"])
        self.position = int(state["position"])
        self._refresh_order()
        if state["order_hash"] != self.order_hash:
            raise ValueError("sampler order hash mismatch")
        if self.position < 0 or self.position > len(self.order):
            raise ValueError("sampler resume position is invalid")
