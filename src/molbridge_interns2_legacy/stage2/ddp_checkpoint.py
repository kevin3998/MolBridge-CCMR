"""Atomic multi-rank Stage 2 checkpoint publication and strict resume."""

from __future__ import annotations

import json
import os
import random
import tempfile
from pathlib import Path
from typing import Mapping

import numpy as np
import torch
import torch.distributed as dist
from safetensors.torch import load_file, save_file

from .conditional_entry import EXECUTION_VERSION, SCHEMA_VERSION
from .ddp_training import DistributedGlobalBatchPlan
from .hashing import is_sha256, sha256_file
from .optimization import Stage2LRSchedule


_HASH_FIELDS = {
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
_PROVENANCE_FIELDS = _HASH_FIELDS | {
    "seed",
    "world_size",
    "backend_id",
    "git_commit",
}
_STRUCTURED_V6_EXECUTION_VERSION = (
    "route_b_stage2_seed42_adapter_only_structured_facts_output_contract_v2"
)
_STRUCTURED_V7_EXECUTION_VERSION = (
    "route_b_stage2_seed42_adapter_only_structured_facts_output_contract_v3"
)
_STRUCTURED_PARAMETER_COUNTS = {0: 12_079_872, 1: 17_595_392, 2: 23_109_376}
_V7_CANDIDATES = {
    "compact_lambda1_legacy": (1.0, "legacy_record_order"),
    "compact_lambda05_legacy": (0.5, "legacy_record_order"),
    "compact_lambda05_balanced": (0.5, "balanced_task_interleaver_v1"),
}
_COMMON_FIELDS = {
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
_RANK_FIELDS = {
    "rank",
    "world_size",
    "python_rng_state",
    "numpy_rng_state",
    "torch_cpu_rng_state",
    "torch_cuda_rng_state",
    "batch_plan",
}


def _unwrap(module: torch.nn.Module) -> torch.nn.Module:
    return module.module if hasattr(module, "module") else module


def _tensor_state(module: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {
        key: value.detach().cpu().contiguous()
        for key, value in _unwrap(module).state_dict().items()
    }


def _publish_torch(path: Path, payload: object) -> None:
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
        torch.save(payload, temporary)
        os.link(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _write_json(path: Path, payload: Mapping, *, replace: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        if replace:
            temporary.replace(path)
        else:
            os.link(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _barrier(world_size: int) -> None:
    if world_size == 1:
        return
    if not dist.is_available() or not dist.is_initialized():
        raise RuntimeError("multi-rank checkpointing requires an initialized process group")
    dist.barrier()


class DistributedStage2CheckpointManager:
    def __init__(
        self,
        run_dir: str | Path,
        *,
        provenance: Mapping,
        schema_version: int = SCHEMA_VERSION,
        execution_version: str = EXECUTION_VERSION,
    ) -> None:
        self.run_dir = Path(run_dir).expanduser().resolve()
        self.provenance = dict(provenance)
        self.schema_version = schema_version
        self.execution_version = execution_version
        git_commit = self.provenance.get("git_commit")
        structured_v6 = (
            schema_version == 6
            and execution_version == _STRUCTURED_V6_EXECUTION_VERSION
        )
        structured_v7 = (
            schema_version == 7
            and execution_version == _STRUCTURED_V7_EXECUTION_VERSION
        )
        structured = structured_v6 or structured_v7
        if structured_v7:
            expected_provenance = _PROVENANCE_FIELDS | {
                "contract_candidate_id",
                "mixer_depth",
                "adapter_parameter_count",
                "preference_loss_coefficient",
                "batch_order_strategy",
                "task_multiset_sha256",
                "ordered_task_sha256",
            }
            if self.provenance.get("model_selection_only") is True:
                expected_provenance |= {
                    "model_selection_only",
                    "internal_selection_manifest_sha256",
                }
            else:
                expected_provenance |= {
                    "adapter_architecture_version",
                    "formal_activation_sha256",
                    "batch_order_algorithm_sha256",
                    "batch_repair_manifest_sha256",
                }
        elif structured_v6 and self.provenance.get("model_selection_only") is True:
            expected_provenance = _PROVENANCE_FIELDS | {
                "mixer_depth",
                "adapter_parameter_count",
                "model_selection_only",
                "internal_selection_manifest_sha256",
            }
        elif structured_v6:
            expected_provenance = _PROVENANCE_FIELDS | {
                "mixer_depth",
                "adapter_parameter_count",
                "adapter_architecture_version",
            }
        else:
            expected_provenance = _PROVENANCE_FIELDS
        depth = self.provenance.get("mixer_depth")
        candidate_identity = _V7_CANDIDATES.get(
            self.provenance.get("contract_candidate_id")
        )
        structured_valid = (
            not structured
            or (
                depth in _STRUCTURED_PARAMETER_COUNTS
                and self.provenance.get("adapter_parameter_count")
                == _STRUCTURED_PARAMETER_COUNTS[depth]
                and (
                    is_sha256(self.provenance.get("internal_selection_manifest_sha256"))
                    if self.provenance.get("model_selection_only") is True
                    else (
                        depth == 0
                        and self.provenance.get("adapter_architecture_version")
                        == "molecular_adapter_depth0_v1"
                        and "mixer_selection_sha256" not in self.provenance
                    )
                )
            )
        )
        if structured_v7:
            structured_valid = bool(
                depth == 0
                and self.provenance.get("adapter_parameter_count")
                == _STRUCTURED_PARAMETER_COUNTS[0]
                and candidate_identity
                == (
                    self.provenance.get("preference_loss_coefficient"),
                    self.provenance.get("batch_order_strategy"),
                )
                and is_sha256(self.provenance.get("task_multiset_sha256"))
                and is_sha256(self.provenance.get("ordered_task_sha256"))
                and (
                    is_sha256(
                        self.provenance.get(
                            "internal_selection_manifest_sha256"
                        )
                    )
                    if self.provenance.get("model_selection_only") is True
                    else (
                        self.provenance.get("adapter_architecture_version")
                        == "molecular_adapter_depth0_v1"
                        and is_sha256(
                            self.provenance.get("formal_activation_sha256")
                        )
                        and is_sha256(
                            self.provenance.get(
                                "batch_order_algorithm_sha256"
                            )
                        )
                        and is_sha256(
                            self.provenance.get(
                                "batch_repair_manifest_sha256"
                            )
                        )
                    )
                )
            )
        if (
            set(self.provenance) != expected_provenance
            or self.provenance.get("seed") != 42
            or not isinstance(self.provenance.get("world_size"), int)
            or self.provenance["world_size"] <= 0
            or self.provenance.get("backend_id") != "chemdfm_v2_14b"
            or not all(is_sha256(self.provenance.get(field)) for field in _HASH_FIELDS)
            or not isinstance(git_commit, str)
            or len(git_commit) not in {40, 64}
            or any(character not in "0123456789abcdef" for character in git_commit.lower())
            or not structured_valid
        ):
            raise ValueError("distributed checkpoint provenance is incomplete or invalid")
        if not isinstance(schema_version, int) or schema_version <= 0 or not execution_version:
            raise ValueError("distributed checkpoint artifact identity is invalid")

    def save_distributed(
        self,
        *,
        global_step: int,
        epoch: int,
        adapter: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        schedule: Stage2LRSchedule,
        batch_plan: DistributedGlobalBatchPlan,
        rank: int,
        world_size: int,
        gradient_accumulation_steps: int,
        optimizer_boundary: bool,
        is_best: bool = False,
    ) -> Path:
        if not optimizer_boundary:
            raise ValueError("distributed checkpoints require an optimizer boundary")
        if (
            global_step <= 0
            or epoch < 0
            or world_size != self.provenance["world_size"]
            or rank < 0
            or rank >= world_size
            or gradient_accumulation_steps <= 0
            or batch_plan.rank != rank
            or batch_plan.world_size != world_size
            or batch_plan.gradient_accumulation_steps != gradient_accumulation_steps
        ):
            raise ValueError("distributed checkpoint counters or rank are invalid")
        checkpoints = self.run_dir / "checkpoints"
        final = checkpoints / f"step_{global_step:09d}"
        staging = checkpoints / f".step_{global_step:09d}.staging"
        if rank == 0:
            checkpoints.mkdir(parents=True, exist_ok=True)
            if final.exists() or staging.exists():
                raise FileExistsError(f"immutable distributed checkpoint exists: {final}")
            state_dir = staging / "training_state"
            state_dir.mkdir(parents=True)
            save_file(_tensor_state(adapter), staging / "adapter.safetensors")
            common = {
                "schema_version": self.schema_version,
                "execution_version": self.execution_version,
                "global_step": global_step,
                "epoch": epoch,
                "gradient_accumulation_steps": gradient_accumulation_steps,
                "model_state_registry": {
                    "adapter_keys": sorted(_unwrap(adapter).state_dict()),
                },
                "optimizer": optimizer.state_dict(),
                "schedule": {
                    "total_optimizer_steps": schedule.total_optimizer_steps,
                    "warmup_steps": schedule.warmup_steps,
                },
                "provenance": self.provenance,
            }
            _publish_torch(state_dir / "common.pt", common)
        _barrier(world_size)

        rank_state = {
            "rank": rank,
            "world_size": world_size,
            "python_rng_state": random.getstate(),
            "numpy_rng_state": np.random.get_state(),
            "torch_cpu_rng_state": torch.get_rng_state(),
            "torch_cuda_rng_state": (
                torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
            ),
            "batch_plan": batch_plan.state_dict(),
        }
        _publish_torch(
            staging / "training_state" / f"rank_{rank:03d}.pt",
            rank_state,
        )
        _barrier(world_size)

        if rank == 0:
            expected_rank_files = {
                f"rank_{value:03d}.pt" for value in range(world_size)
            }
            actual_rank_files = {
                path.name for path in (staging / "training_state").glob("rank_*.pt")
            }
            if actual_rank_files != expected_rank_files:
                raise RuntimeError("distributed checkpoint is missing rank state")
            files = [
                {
                    "path": path.relative_to(staging).as_posix(),
                    "sha256": sha256_file(path),
                    "size_bytes": path.stat().st_size,
                }
                for path in sorted(staging.rglob("*"))
                if path.is_file() and path.name != "manifest.json"
            ]
            manifest = {
                "schema_version": self.schema_version,
                "execution_version": self.execution_version,
                "artifact_type": "stage2_seed42_distributed_checkpoint",
                "status": "complete",
                "global_step": global_step,
                "epoch": epoch,
                "world_size": world_size,
                "provenance": self.provenance,
                "files": files,
            }
            _write_json(staging / "manifest.json", manifest, replace=False)
            staging.rename(final)
            pointer = {
                "checkpoint": final.relative_to(self.run_dir).as_posix(),
                "manifest_sha256": sha256_file(final / "manifest.json"),
            }
            _write_json(self.run_dir / "last.json", pointer, replace=True)
            if is_best:
                _write_json(self.run_dir / "best.json", pointer, replace=True)
        _barrier(world_size)
        if not final.is_dir():
            raise RuntimeError("distributed checkpoint was not atomically published")
        return final

    def load_rank(
        self,
        step_dir: str | Path,
        *,
        adapter: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        batch_plan: DistributedGlobalBatchPlan,
        rank: int,
        world_size: int,
    ) -> dict:
        root = Path(step_dir).expanduser().resolve()
        common = self._load_common(root, world_size=world_size)
        if rank < 0 or rank >= world_size:
            raise ValueError("distributed checkpoint rank is invalid")
        rank_state = torch.load(
            root / f"training_state/rank_{rank:03d}.pt",
            map_location="cpu",
            weights_only=False,
        )
        if set(rank_state) != _RANK_FIELDS:
            raise ValueError("distributed checkpoint state fields mismatch")
        if (
            rank_state["rank"] != rank
            or rank_state["world_size"] != world_size
            or common["gradient_accumulation_steps"]
            != batch_plan.gradient_accumulation_steps
        ):
            raise ValueError("distributed checkpoint common or rank state mismatch")

        self._load_models(
            root,
            common=common,
            adapter=adapter,
        )
        optimizer.load_state_dict(common["optimizer"])
        batch_plan.load_state_dict(rank_state["batch_plan"])
        random.setstate(rank_state["python_rng_state"])
        np.random.set_state(rank_state["numpy_rng_state"])
        torch.set_rng_state(rank_state["torch_cpu_rng_state"])
        if torch.cuda.is_available():
            torch.cuda.set_rng_state_all(rank_state["torch_cuda_rng_state"])
        return common

    def load_model_only(
        self,
        step_dir: str | Path,
        *,
        adapter: torch.nn.Module,
    ) -> dict:
        root = Path(step_dir).expanduser().resolve()
        common = self._load_common(
            root,
            world_size=self.provenance["world_size"],
        )
        self._load_models(
            root,
            common=common,
            adapter=adapter,
        )
        return common

    def _load_common(self, root: Path, *, world_size: int) -> dict:
        try:
            manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as error:
            raise ValueError("distributed checkpoint manifest is unreadable") from error
        if (
            manifest.get("schema_version") != self.schema_version
            or manifest.get("execution_version") != self.execution_version
            or manifest.get("artifact_type") != "stage2_seed42_distributed_checkpoint"
            or manifest.get("status") != "complete"
            or manifest.get("world_size") != world_size
            or world_size != self.provenance["world_size"]
            or manifest.get("provenance") != self.provenance
        ):
            raise ValueError("distributed checkpoint identity or provenance mismatch")
        if (root / "lora").exists():
            raise ValueError("distributed checkpoint contains a legacy LoRA directory")
        expected_paths = set()
        for record in manifest.get("files", []):
            relative = record.get("path")
            if not isinstance(relative, str):
                raise ValueError("distributed checkpoint file registry is invalid")
            path = (root / relative).resolve()
            expected_paths.add(relative)
            if (
                not path.is_relative_to(root)
                or not path.is_file()
                or path.stat().st_size != record.get("size_bytes")
                or sha256_file(path) != record.get("sha256")
            ):
                raise ValueError(f"distributed checkpoint file hash mismatch: {relative}")
        actual_paths = {
            path.relative_to(root).as_posix()
            for path in root.rglob("*")
            if path.is_file() and path.name != "manifest.json"
        }
        if actual_paths != expected_paths:
            raise ValueError("distributed checkpoint has missing or unexpected files")
        expected_rank_paths = {
            f"training_state/rank_{value:03d}.pt" for value in range(world_size)
        }
        if not expected_rank_paths.issubset(expected_paths):
            raise ValueError("distributed checkpoint rank-state registry is incomplete")

        common = torch.load(
            root / "training_state/common.pt",
            map_location="cpu",
            weights_only=False,
        )
        if set(common) != _COMMON_FIELDS:
            raise ValueError("distributed checkpoint state fields mismatch")
        if (
            common["schema_version"] != self.schema_version
            or common["execution_version"] != self.execution_version
            or common["provenance"] != self.provenance
            or set(common["model_state_registry"]) != {"adapter_keys"}
        ):
            raise ValueError("distributed checkpoint common state mismatch")
        return common

    @staticmethod
    def _load_models(
        root: Path,
        *,
        common: Mapping,
        adapter: torch.nn.Module,
    ) -> None:
        adapter_module = _unwrap(adapter)
        adapter_state = load_file(root / "adapter.safetensors")
        if sorted(adapter_state) != common["model_state_registry"]["adapter_keys"]:
            raise ValueError("distributed adapter tensor keys mismatch")
        adapter_module.load_state_dict(adapter_state, strict=True)
