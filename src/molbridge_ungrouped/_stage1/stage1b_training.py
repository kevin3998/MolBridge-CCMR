from __future__ import annotations

import json
import math
import os
import random
import copy
import time
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import Tensor
from torch.nn.parallel import DistributedDataParallel
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader

from .stage1b_checkpoint import save_stage1b_checkpoint
from .stage1b_dataset import ShardAwareDistributedSampler, Stage1BShardDataset
from .stage1b_factory import build_stage1b_model_from_config
from .stage1b_pretraining import (
    Stage1BAuxiliaryHeads,
    Stage1BCollator,
    Stage1BPretrainingModel,
)
from .stage1b_structure_targets import (
    ATOM_FEATURE_CARDINALITIES,
    BOND_FEATURE_CARDINALITIES,
)
from .stage1b_provenance import source_git_commit
from .graph_encoder import sha256_file


LOSS_GROUPS = ("atom", "bond", "motif", "descriptor", "fingerprint", "preference")
BASELINE_ARTIFACT_FILENAME = "constant_baseline_artifact.json"


def stage1b_smoke_config(config: Mapping[str, object]) -> dict:
    smoke = copy.deepcopy(dict(config))
    smoke["training"]["max_epochs"] = 1
    smoke["training"]["early_stopping_patience"] = 1
    return smoke


def _entropy(probabilities: Tensor) -> Tensor:
    probabilities = probabilities.clamp(1e-8, 1 - 1e-8)
    return -(probabilities * probabilities.log())


def _field_entropy(probabilities: Tensor, cardinalities: tuple[int, ...]) -> Tensor:
    values = []
    offset = 0
    for cardinality in cardinalities:
        field = probabilities[offset : offset + cardinality]
        values.append(_entropy(field).sum())
        offset += cardinality
    return torch.stack(values).mean()


def compute_constant_baseline(
    records: Iterable[Mapping[str, object]],
    *,
    descriptor_mean: Tensor,
    descriptor_std: Tensor,
) -> dict[str, float]:
    target_names = (
        "atom_histogram",
        "atom_count",
        "bond_histogram",
        "bond_count",
        "motif_presence",
        "motif_log_counts",
        "motif_coverage",
        "motif_size_histogram",
        "descriptors",
        "morgan_fingerprint",
    )
    sums: dict[str, Tensor] = {}
    sample_count = 0
    valid_bond_count = 0
    bond_histogram_sum = torch.zeros(sum(BOND_FEATURE_CARDINALITIES))
    atom_log_count_sum = torch.zeros(1)
    bond_log_count_sum = torch.zeros(1)
    for record in records:
        sample_count += 1
        for name in target_names:
            value = record[f"target_{name}"].float()
            sums[name] = sums.get(name, torch.zeros_like(value)) + value
        atom_log_count_sum += torch.log1p(record["target_atom_count"].float())
        bond_log_count_sum += torch.log1p(record["target_bond_count"].float())
        if bool(record["target_bond_histogram_mask"].item()):
            valid_bond_count += 1
            bond_histogram_sum += record["target_bond_histogram"].float()
    if sample_count == 0:
        raise ValueError("Constant baseline requires at least one training record.")
    means = {name: value / sample_count for name, value in sums.items()}
    atom_probability = means["atom_histogram"]
    mean_atom_count = atom_log_count_sum / sample_count
    mean_bond_count = bond_log_count_sum / sample_count
    mean_motif_counts = means["motif_log_counts"]
    mean_motif_coverage = means["motif_coverage"]
    mean_standardized_descriptors = (
        means["descriptors"] - descriptor_mean
    ) / descriptor_std.clamp_min(1e-8)
    atom_count_error = torch.tensor(0.0)
    bond_count_error = torch.tensor(0.0)
    motif_count_error = torch.tensor(0.0)
    motif_coverage_error = torch.tensor(0.0)
    descriptor_error = torch.tensor(0.0)
    for record in records:
        atom_count_error += F.smooth_l1_loss(
            torch.log1p(record["target_atom_count"].float()),
            mean_atom_count,
            reduction="sum",
        )
        bond_count_error += F.smooth_l1_loss(
            torch.log1p(record["target_bond_count"].float()),
            mean_bond_count,
            reduction="sum",
        )
        motif_count_error += F.smooth_l1_loss(
            record["target_motif_log_counts"].float(),
            mean_motif_counts,
            reduction="sum",
        )
        motif_coverage_error += F.smooth_l1_loss(
            record["target_motif_coverage"].float(),
            mean_motif_coverage,
            reduction="sum",
        )
        standardized = (
            record["target_descriptors"].float() - descriptor_mean
        ) / descriptor_std.clamp_min(1e-8)
        descriptor_error += F.smooth_l1_loss(
            standardized,
            mean_standardized_descriptors,
            reduction="sum",
        )
    atom = _field_entropy(atom_probability, ATOM_FEATURE_CARDINALITIES) + atom_count_error / sample_count
    bond_histogram_loss = torch.tensor(0.0)
    if valid_bond_count:
        bond_probability = bond_histogram_sum / valid_bond_count
        bond_histogram_loss = _field_entropy(
            bond_probability, BOND_FEATURE_CARDINALITIES
        )
    bond = bond_histogram_loss + bond_count_error / sample_count
    motif_presence_probability = means["motif_presence"]
    presence_entropy = (
        _entropy(motif_presence_probability)
        + _entropy(1 - motif_presence_probability)
    ).mean()
    motif_size_probability = means["motif_size_histogram"]
    motif = (
        presence_entropy
        + motif_count_error / (sample_count * 3)
        + motif_coverage_error / (sample_count * 3)
        + _entropy(motif_size_probability).sum()
    )
    descriptor = descriptor_error / (sample_count * 10)
    fingerprint_probability = means["morgan_fingerprint"]
    fingerprint = (
        _entropy(fingerprint_probability) + _entropy(1 - fingerprint_probability)
    ).mean()
    preference = F.softplus(torch.tensor(0.2))
    return {
        "atom": float(atom.item()),
        "bond": float(bond.item()),
        "motif": float(motif.item()),
        "descriptor": float(descriptor.item()),
        "fingerprint": float(fingerprint.item()),
        "preference": float(preference.item()),
    }


def normalized_validation_composite(
    model_losses: Mapping[str, float],
    baseline_losses: Mapping[str, float],
) -> tuple[float, dict[str, float]]:
    gains = {
        name: 1.0 - float(model_losses[name]) / max(float(baseline_losses[name]), 1e-12)
        for name in LOSS_GROUPS
    }
    return sum(gains.values()) / len(gains), gains


def _save_constant_baseline_artifact(
    path: Path,
    *,
    baseline: Mapping[str, float],
    provenance: Mapping[str, object],
) -> None:
    if set(baseline) != set(LOSS_GROUPS):
        raise RuntimeError("Stage 1B constant baseline has missing or unexpected groups.")
    payload = {
        "schema_version": 1,
        "baseline": {name: float(baseline[name]) for name in LOSS_GROUPS},
        "provenance": dict(provenance),
    }
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def _load_constant_baseline_artifact(
    path: Path,
    *,
    expected_provenance: Mapping[str, object],
) -> dict[str, float]:
    if not path.exists():
        raise RuntimeError(
            "Stage 1B constant baseline artifact is missing; run the baseline provision command."
        )
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != 1 or set(payload) != {
        "schema_version",
        "baseline",
        "provenance",
    }:
        raise RuntimeError("Stage 1B constant baseline artifact schema is invalid.")
    if payload["provenance"] != dict(expected_provenance):
        raise RuntimeError("Stage 1B constant baseline provenance mismatch.")
    baseline = payload["baseline"]
    if not isinstance(baseline, dict) or set(baseline) != set(LOSS_GROUPS):
        raise RuntimeError("Stage 1B constant baseline groups are invalid.")
    values = {name: float(baseline[name]) for name in LOSS_GROUPS}
    if not all(math.isfinite(value) and value > 0 for value in values.values()):
        raise RuntimeError("Stage 1B constant baseline values must be positive and finite.")
    return values


def _constant_baseline_provenance(data_root: Path, manifest: Mapping[str, object]) -> dict:
    return {
        "dataset_manifest_sha256": sha256_file(data_root / "manifest.json"),
        "canonical_dataset_hash": manifest["canonical_dataset_hash"],
        "split_hash": manifest["split_hash"],
    }


def provision_stage1b_constant_baseline(config: Mapping[str, object]) -> dict:
    data_config = config["data"]
    data_root = Path(data_config["processed_root"])
    train_dataset = Stage1BShardDataset(data_root, split=data_config["train_split"])
    baseline = compute_constant_baseline(
        train_dataset,
        descriptor_mean=train_dataset.descriptor_mean,
        descriptor_std=train_dataset.descriptor_std,
    )
    provenance = _constant_baseline_provenance(data_root, train_dataset.manifest)
    destination = data_root / BASELINE_ARTIFACT_FILENAME
    _save_constant_baseline_artifact(
        destination,
        baseline=baseline,
        provenance=provenance,
    )
    return {
        "status": "pass",
        "path": str(destination.resolve()),
        "baseline": baseline,
        "provenance": provenance,
        "sha256": sha256_file(destination),
    }


def cosine_warmup_multiplier(step: int, *, total_steps: int, warmup_steps: int) -> float:
    if total_steps <= 0:
        raise ValueError("total_steps must be positive.")
    if step <= warmup_steps and warmup_steps > 0:
        return step / warmup_steps
    progress = min(max((step - warmup_steps) / max(total_steps - warmup_steps, 1), 0.0), 1.0)
    return 0.5 * (1.0 + math.cos(math.pi * progress))


@dataclass
class EarlyStoppingTracker:
    patience: int
    best_score: float = -math.inf
    best_epoch: int = 0
    stale_epochs: int = 0

    @property
    def should_stop(self) -> bool:
        return self.stale_epochs >= self.patience

    def update(self, score: float, *, epoch: int) -> bool:
        if score > self.best_score:
            self.best_score = score
            self.best_epoch = epoch
            self.stale_epochs = 0
            return True
        self.stale_epochs += 1
        return False


def _distributed_context() -> tuple[bool, int, int, int]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    distributed = world_size > 1
    if distributed and not dist.is_initialized():
        if not torch.cuda.is_available():
            raise RuntimeError("Formal Stage 1B distributed training requires CUDA/NCCL.")
        torch.cuda.set_device(local_rank)
        dist.init_process_group(
            backend="nccl",
            device_id=torch.device(f"cuda:{local_rank}"),
        )
    return distributed, rank, local_rank, world_size


def _config_hash(config: Mapping[str, object]) -> str:
    import hashlib

    payload = json.dumps(config, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _git_commit() -> str:
    return source_git_commit()


def _autocast(device: torch.device, precision: str):
    if device.type == "cuda" and precision == "bf16":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()


@torch.no_grad()
def evaluate_stage1b_model(
    model: Stage1BPretrainingModel,
    loader: DataLoader,
    *,
    device: torch.device,
    precision: str,
) -> dict[str, float]:
    model.eval()
    sums = {name: 0.0 for name in LOSS_GROUPS}
    preference_correct = 0
    preference_total = 0
    sample_count = 0
    for batch in loader:
        batch.to(device)
        with _autocast(device, precision):
            output = model(batch)
        batch_size = len(batch.hierarchy.molecule_ids)
        sample_count += batch_size
        for name in LOSS_GROUPS:
            sums[name] += float(output.losses[name].detach().float().item()) * batch_size
        if output.corrupted_auxiliary is not None:
            correct_scores = output.auxiliary["preference_score"][batch.corruption_indices]
            corrupted_scores = output.corrupted_auxiliary["preference_score"]
            preference_correct += int((correct_scores > corrupted_scores).sum().item())
            preference_total += int(correct_scores.numel())
    if sample_count == 0:
        raise RuntimeError("Validation split is empty.")
    metrics = {name: value / sample_count for name, value in sums.items()}
    metrics["preference_accuracy"] = preference_correct / max(preference_total, 1)
    metrics["sample_count"] = float(sample_count)
    return metrics


def _save_training_state(
    path: Path,
    *,
    model: Stage1BPretrainingModel,
    optimizer: AdamW,
    scheduler: LambdaLR,
    epoch: int,
    tracker: EarlyStoppingTracker,
    provenance: Mapping[str, object],
) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "epoch": epoch,
            "tracker": tracker.__dict__,
            "provenance": dict(provenance),
        },
        temporary,
    )
    temporary.replace(path)


def _load_training_state(
    path: Path,
    *,
    model: torch.nn.Module,
    optimizer: AdamW,
    scheduler: LambdaLR,
    expected_provenance: Mapping[str, object],
) -> tuple[int, EarlyStoppingTracker]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise RuntimeError("Stage 1B training state must be a dictionary.")
    if payload.get("provenance") != dict(expected_provenance):
        raise RuntimeError("Stage 1B training state provenance mismatch.")
    required = {"model", "optimizer", "scheduler", "epoch", "tracker", "provenance"}
    if set(payload) != required:
        raise RuntimeError("Stage 1B training state has missing or unexpected fields.")
    model.load_state_dict(payload["model"], strict=True)
    optimizer.load_state_dict(payload["optimizer"])
    scheduler.load_state_dict(payload["scheduler"])
    epoch = int(payload["epoch"])
    if epoch <= 0:
        raise RuntimeError("Stage 1B resume epoch must be positive.")
    tracker_payload = payload["tracker"]
    if not isinstance(tracker_payload, dict):
        raise RuntimeError("Stage 1B early-stopping state is invalid.")
    tracker = EarlyStoppingTracker(
        patience=int(tracker_payload["patience"]),
        best_score=float(tracker_payload["best_score"]),
        best_epoch=int(tracker_payload["best_epoch"]),
        stale_epochs=int(tracker_payload["stale_epochs"]),
    )
    return epoch, tracker


def _write_epoch_control(path: Path, control: Mapping[str, object]) -> None:
    required = {"epoch", "stop", "composite"}
    if set(control) != required:
        raise RuntimeError("Stage 1B epoch control has invalid fields.")
    payload = {
        "epoch": int(control["epoch"]),
        "stop": bool(control["stop"]),
        "composite": float(control["composite"]),
    }
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(
        json.dumps(payload, sort_keys=True) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def _wait_for_epoch_control(
    path: Path,
    *,
    expected_epoch: int,
    timeout_seconds: float = 7200.0,
    poll_seconds: float = 1.0,
) -> dict:
    if timeout_seconds <= 0 or poll_seconds <= 0:
        raise ValueError("Epoch control timeout and polling interval must be positive.")
    deadline = time.monotonic() + timeout_seconds
    while True:
        if path.exists():
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                payload = None
            if (
                isinstance(payload, dict)
                and set(payload) == {"epoch", "stop", "composite"}
                and int(payload["epoch"]) == expected_epoch
            ):
                return {
                    "epoch": int(payload["epoch"]),
                    "stop": bool(payload["stop"]),
                    "composite": float(payload["composite"]),
                }
        if time.monotonic() >= deadline:
            raise TimeoutError(
                f"Timed out waiting for Stage 1B epoch control {expected_epoch}."
            )
        time.sleep(poll_seconds)


def run_stage1b_training(
    config: Mapping[str, object],
    *,
    seed: int,
    output_dir: str | Path,
    resume: bool = False,
) -> dict | None:
    distributed, rank, local_rank, world_size = _distributed_context()
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    random.seed(seed + rank)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    data_config = config["data"]
    training = config["training"]
    data_root = Path(data_config["processed_root"])
    train_dataset = Stage1BShardDataset(data_root, split=data_config["train_split"])
    validation_dataset = Stage1BShardDataset(
        data_root, split=data_config["validation_split"]
    )
    output = Path(output_dir).expanduser().resolve()
    dataset_manifest_sha256 = sha256_file(data_root / "manifest.json")
    state_provenance = {
        "seed": seed,
        "config_hash": _config_hash(config),
        "dataset_manifest_sha256": dataset_manifest_sha256,
        "split_hash": train_dataset.manifest["split_hash"],
        "encoder_sha256": config["molecular_encoder"]["expected_sha256"],
        "git_commit": _git_commit(),
    }
    if rank == 0:
        output.mkdir(parents=True, exist_ok=True)
        if not resume and (output / "training_state.pt").exists():
            raise RuntimeError(
                "A Stage 1B training state already exists; pass resume=True explicitly."
            )
    if distributed:
        dist.barrier()
    collator = Stage1BCollator(
        train_dataset.descriptor_mean, train_dataset.descriptor_std
    )
    baseline = _load_constant_baseline_artifact(
        data_root / BASELINE_ARTIFACT_FILENAME,
        expected_provenance=_constant_baseline_provenance(
            data_root, train_dataset.manifest
        ),
    )
    if rank == 0:
        (output / "constant_baseline.json").write_text(
            json.dumps(baseline, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    token_model = build_stage1b_model_from_config(config)
    model = Stage1BPretrainingModel(
        token_model=token_model,
        heads=Stage1BAuxiliaryHeads(hidden_dim=768),
    ).to(device)
    per_gpu_batch = int(training["per_gpu_batch_size"])
    sampler = ShardAwareDistributedSampler(
        train_dataset,
        num_replicas=world_size,
        rank=rank,
        seed=seed,
        drop_last_batch_size=per_gpu_batch,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=per_gpu_batch,
        sampler=sampler,
        collate_fn=collator,
        num_workers=int(training["num_workers"]),
        pin_memory=device.type == "cuda",
        drop_last=True,
    )
    validation_loader = None
    if rank == 0:
        validation_loader = DataLoader(
            validation_dataset,
            batch_size=per_gpu_batch,
            shuffle=False,
            collate_fn=collator,
            num_workers=0,
        )
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = AdamW(
        trainable,
        lr=float(training["learning_rate"]),
        weight_decay=float(training["weight_decay"]),
        betas=tuple(float(value) for value in training["betas"]),
    )
    total_steps = int(training["max_epochs"]) * len(train_loader)
    warmup_steps = int(total_steps * float(training["warmup_fraction"]))
    scheduler = LambdaLR(
        optimizer,
        lr_lambda=lambda step: cosine_warmup_multiplier(
            step, total_steps=total_steps, warmup_steps=warmup_steps
        ),
    )
    tracker = EarlyStoppingTracker(int(training["early_stopping_patience"]))
    start_epoch = 1
    history = []
    if resume:
        state_path = output / "training_state.pt"
        if not state_path.exists():
            raise RuntimeError("Resume requires training_state.pt.")
        resumed_epoch, tracker = _load_training_state(
            state_path,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            expected_provenance=state_provenance,
        )
        start_epoch = resumed_epoch + 1
        if rank == 0:
            history_path = output / "history.jsonl"
            if not history_path.exists():
                raise RuntimeError("Resume requires history.jsonl.")
            history = [
                json.loads(line)
                for line in history_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            if not history or int(history[-1]["epoch"]) != resumed_epoch:
                raise RuntimeError("Training history does not match the resume epoch.")
    training_model = (
        DistributedDataParallel(
            model,
            device_ids=[local_rank],
            broadcast_buffers=False,
        )
        if distributed
        else model
    )
    if distributed:
        dist.barrier()

    precision = str(training["precision"])
    for epoch in range(start_epoch, int(training["max_epochs"]) + 1):
        control_path = output / f".epoch_{epoch:03d}_control.json"
        if distributed:
            if rank == 0:
                control_path.unlink(missing_ok=True)
            dist.barrier()
        sampler.set_epoch(epoch)
        training_model.train()
        for batch in train_loader:
            batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            with _autocast(device, precision):
                train_output = training_model(batch)
                loss = train_output.losses["total"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, float(training["gradient_clip_norm"]))
            optimizer.step()
            scheduler.step()
        if distributed:
            dist.barrier()
        if rank == 0:
            assert validation_loader is not None
            metrics = evaluate_stage1b_model(
                model,
                validation_loader,
                device=device,
                precision=precision,
            )
            composite, gains = normalized_validation_composite(metrics, baseline)
            improved = tracker.update(composite, epoch=epoch)
            epoch_record = {
                "epoch": epoch,
                "validation": metrics,
                "normalized_gains": gains,
                "validation_composite": composite,
                "learning_rate": scheduler.get_last_lr()[0],
            }
            history.append(epoch_record)
            with (output / "history.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(epoch_record, sort_keys=True) + "\n")
            if improved:
                dataset_manifest = train_dataset.manifest
                save_stage1b_checkpoint(
                    output / "best",
                    fusion=model.token_model.fusion,
                    qformer=model.token_model.qformer,
                    heads=model.heads,
                    provenance={
                        "encoder_sha256": config["molecular_encoder"]["expected_sha256"],
                        "dataset_sha256": dataset_manifest["source_sha256"],
                        "dataset_manifest_sha256": dataset_manifest_sha256,
                        "canonical_dataset_hash": dataset_manifest["canonical_dataset_hash"],
                        "split_hash": dataset_manifest["split_hash"],
                        "config_hash": state_provenance["config_hash"],
                        "git_commit": state_provenance["git_commit"],
                        "seed": seed,
                        "validation_composite": composite,
                    },
                )
            _save_training_state(
                output / "training_state.pt",
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch,
                tracker=tracker,
                provenance=state_provenance,
            )
            control = {
                "epoch": epoch,
                "stop": tracker.should_stop,
                "composite": composite,
            }
            if distributed:
                _write_epoch_control(control_path, control)
        else:
            control = _wait_for_epoch_control(
                control_path,
                expected_epoch=epoch,
            )
        if distributed:
            dist.barrier()
            if rank == 0:
                control_path.unlink(missing_ok=True)
            dist.barrier()
        assert control is not None
        if control["stop"]:
            break

    summary = None
    if rank == 0:
        summary = {
            "seed": seed,
            "best_validation_composite": tracker.best_score,
            "best_epoch": tracker.best_epoch,
            "epochs_completed": len(history),
            "baseline": baseline,
            "history": history,
        }
        (output / "training_summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    if distributed:
        dist.barrier()
        dist.destroy_process_group()
    return summary
