"""Immutable, strict Stage 2 checkpoint save and resume."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Mapping

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from .conditional_entry import EXECUTION_VERSION, SCHEMA_VERSION
from .hashing import is_sha256, sha256_file
from .optimization import Stage2LRSchedule
from .sampler import ResumableEpochSampler
from .schemas import REGISTERED_TRAINING_SEEDS


_COMMON_KEYS = {
    "schema_version",
    "execution_version",
    "global_step",
    "epoch",
    "gradient_accumulation_steps",
    "model_state_registry",
    "optimizer",
    "schedule",
    "provenance",
}
_RANK_KEYS = {
    "rank",
    "world_size",
    "python_rng_state",
    "numpy_rng_state",
    "torch_cpu_rng_state",
    "torch_cuda_rng_state",
    "sampler",
}
_PROVENANCE_HASH_FIELDS = {
    "tokenizer_sha256",
    "stage1a_sha256",
    "stage1b_sha256",
    "data_sha256",
    "fact_sha256",
    "templates_sha256",
    "task_plan_sha256",
    "adapter_config_sha256",
    "update_policy_sha256",
    "backend_provision_sha256",
    "optimizer_config_sha256",
    "scheduler_config_sha256",
}
_PROVENANCE_FIELDS = _PROVENANCE_HASH_FIELDS | {
    "seed",
    "world_size",
    "backend_id",
    "git_commit",
}


def should_save_checkpoint(global_step: int, *, is_epoch_end: bool) -> bool:
    if global_step <= 0:
        raise ValueError("global_step must be positive")
    return global_step % 500 == 0 or is_epoch_end


def _tensor_state(module: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {
        key: value.detach().cpu().contiguous()
        for key, value in module.state_dict().items()
    }


def _write_json_atomic(path: Path, payload: Mapping) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


class Stage2CheckpointManager:
    def __init__(
        self,
        run_dir: str | Path,
        *,
        provenance: Mapping,
        schema_version: int = SCHEMA_VERSION,
        execution_version: str = EXECUTION_VERSION,
    ) -> None:
        self.run_dir = Path(run_dir)
        self.provenance = dict(provenance)
        self.schema_version = schema_version
        self.execution_version = execution_version
        git_commit = self.provenance.get("git_commit")
        if (
            not _PROVENANCE_FIELDS.issubset(self.provenance)
            or self.provenance.get("seed") not in REGISTERED_TRAINING_SEEDS
            or not isinstance(self.provenance.get("world_size"), int)
            or self.provenance["world_size"] <= 0
            or not isinstance(self.provenance.get("backend_id"), str)
            or not self.provenance["backend_id"]
            or not all(
                is_sha256(self.provenance.get(field))
                for field in _PROVENANCE_HASH_FIELDS
            )
            or not isinstance(git_commit, str)
            or len(git_commit) not in {40, 64}
            or any(character not in "0123456789abcdef" for character in git_commit.lower())
        ):
            raise ValueError("checkpoint provenance is incomplete or invalid")
        if not isinstance(schema_version, int) or schema_version <= 0 or not execution_version:
            raise ValueError("checkpoint artifact identity is invalid")

    def save(
        self,
        *,
        global_step: int,
        epoch: int,
        adapter: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        schedule: Stage2LRSchedule,
        sampler: ResumableEpochSampler,
        rank: int,
        world_size: int,
        gradient_accumulation_steps: int,
        optimizer_boundary: bool,
        is_best: bool = False,
    ) -> Path:
        if not optimizer_boundary:
            raise ValueError("Stage 2 checkpoints may only save at an optimizer boundary")
        if global_step <= 0 or epoch < 0 or gradient_accumulation_steps <= 0:
            raise ValueError("invalid Stage 2 checkpoint counters")
        if world_size <= 0 or rank < 0 or rank >= world_size:
            raise ValueError("invalid Stage 2 distributed rank")
        if world_size != self.provenance["world_size"]:
            raise ValueError("checkpoint world size differs from run provenance")
        step_dir = (
            self.run_dir / "checkpoints" / f"step_{global_step:09d}"
        )
        if step_dir.exists():
            raise FileExistsError(f"immutable checkpoint already exists: {step_dir}")
        state_dir = step_dir / "training_state"
        state_dir.mkdir(parents=True)
        save_file(_tensor_state(adapter), step_dir / "adapter.safetensors")
        common = {
            "schema_version": self.schema_version,
            "execution_version": self.execution_version,
            "global_step": global_step,
            "epoch": epoch,
            "gradient_accumulation_steps": gradient_accumulation_steps,
            "model_state_registry": {
                "adapter_keys": sorted(adapter.state_dict()),
            },
            "optimizer": optimizer.state_dict(),
            "schedule": {
                "total_optimizer_steps": schedule.total_optimizer_steps,
                "warmup_steps": schedule.warmup_steps,
            },
            "provenance": self.provenance,
        }
        rank_state = {
            "rank": rank,
            "world_size": world_size,
            "python_rng_state": random.getstate(),
            "numpy_rng_state": np.random.get_state(),
            "torch_cpu_rng_state": torch.get_rng_state(),
            "torch_cuda_rng_state": (
                torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
            ),
            "sampler": sampler.state_dict(),
        }
        torch.save(common, state_dir / "common.pt")
        torch.save(rank_state, state_dir / f"rank_{rank:03d}.pt")
        files = []
        for path in sorted(step_dir.rglob("*")):
            if path.is_file() and path.name != "manifest.json":
                files.append(
                    {
                        "path": path.relative_to(step_dir).as_posix(),
                        "sha256": sha256_file(path),
                        "size_bytes": path.stat().st_size,
                    }
                )
        manifest = {
            "schema_version": self.schema_version,
            "execution_version": self.execution_version,
            "status": "complete",
            "global_step": global_step,
            "epoch": epoch,
            "world_size": world_size,
            "provenance": self.provenance,
            "files": files,
        }
        _write_json_atomic(step_dir / "manifest.json", manifest)
        manifest_sha = sha256_file(step_dir / "manifest.json")
        pointer = {
            "checkpoint": step_dir.relative_to(self.run_dir).as_posix(),
            "manifest_sha256": manifest_sha,
        }
        self.run_dir.mkdir(parents=True, exist_ok=True)
        _write_json_atomic(self.run_dir / "last.json", pointer)
        if is_best:
            _write_json_atomic(self.run_dir / "best.json", pointer)
        return step_dir

    def load(
        self,
        step_dir: str | Path,
        *,
        adapter: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        sampler: ResumableEpochSampler,
        expected_provenance: Mapping,
        rank: int,
        world_size: int,
    ) -> dict:
        root = Path(step_dir)
        try:
            manifest = json.loads(
                (root / "manifest.json").read_text(encoding="utf-8")
            )
        except (OSError, UnicodeError, json.JSONDecodeError) as error:
            raise ValueError(f"checkpoint manifest is unreadable: {error}") from error
        if (
            manifest.get("schema_version") != self.schema_version
            or manifest.get("execution_version") != self.execution_version
            or manifest.get("status") != "complete"
        ):
            raise ValueError("old or incomplete checkpoint schema")
        if manifest.get("world_size") != world_size:
            raise ValueError("checkpoint world size mismatch")
        if manifest.get("provenance") != dict(expected_provenance):
            raise ValueError("checkpoint provenance mismatch")
        if (root / "lora").exists():
            raise ValueError("checkpoint layout contains a legacy LoRA directory")
        expected_paths = set()
        for record in manifest.get("files", []):
            relative = record.get("path")
            if not isinstance(relative, str):
                raise ValueError("checkpoint file registry is invalid")
            path = root / relative
            expected_paths.add(relative)
            if (
                not path.is_file()
                or path.stat().st_size != record.get("size_bytes")
                or sha256_file(path) != record.get("sha256")
            ):
                raise ValueError(f"checkpoint file hash mismatch: {relative}")
        actual_paths = {
            path.relative_to(root).as_posix()
            for path in root.rglob("*")
            if path.is_file() and path.name != "manifest.json"
        }
        if actual_paths != expected_paths:
            raise ValueError("checkpoint file registry has missing or unexpected paths")
        common = torch.load(
            root / "training_state/common.pt",
            map_location="cpu",
            weights_only=False,
        )
        rank_state = torch.load(
            root / f"training_state/rank_{rank:03d}.pt",
            map_location="cpu",
            weights_only=False,
        )
        if set(common) != _COMMON_KEYS or set(rank_state) != _RANK_KEYS:
            raise ValueError("checkpoint training state fields mismatch")
        if (
            common["provenance"] != dict(expected_provenance)
            or rank_state["rank"] != rank
            or rank_state["world_size"] != world_size
        ):
            raise ValueError("checkpoint rank or provenance mismatch")
        adapter_state = load_file(root / "adapter.safetensors")
        if set(common["model_state_registry"]) != {"adapter_keys"}:
            raise ValueError("checkpoint model-state registry is not adapter-only")
        if sorted(adapter_state) != common["model_state_registry"]["adapter_keys"]:
            raise ValueError("adapter tensor keys mismatch")
        adapter.load_state_dict(adapter_state, strict=True)
        optimizer.load_state_dict(common["optimizer"])
        sampler.load_state_dict(rank_state["sampler"])
        random.setstate(rank_state["python_rng_state"])
        np.random.set_state(rank_state["numpy_rng_state"])
        torch.set_rng_state(rank_state["torch_cpu_rng_state"])
        if torch.cuda.is_available():
            torch.cuda.set_rng_state_all(rank_state["torch_cuda_rng_state"])
        return common
