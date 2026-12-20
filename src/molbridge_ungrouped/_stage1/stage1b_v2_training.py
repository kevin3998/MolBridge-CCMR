from __future__ import annotations

import copy
import json
import math
import os
import random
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

from .graph_encoder import sha256_file
from .stage1b_dataset import ShardAwareDistributedSampler
from .stage1b_pretraining import Stage1BCollator
from .stage1b_structure_targets import (
    ATOM_FEATURE_CARDINALITIES,
    BOND_FEATURE_CARDINALITIES,
)
from .stage1b_training import (
    EarlyStoppingTracker,
    _autocast,
    _config_hash,
    _distributed_context,
    _git_commit,
    _load_training_state,
    _save_training_state,
    _wait_for_epoch_control,
    _write_epoch_control,
    compute_constant_baseline,
    cosine_warmup_multiplier,
)
from .stage1b_v2_checkpoint import save_stage1b_v2_checkpoint
from .stage1b_v2_data import Stage1BV2ShardDataset
from .stage1b_v2_optimized_batch import Stage1BV2OptimizedCollator
from .stage1b_v2_optimized_data import (
    OPTIMIZED_EXECUTION_VERSION,
    Stage1BV2OptimizedShardDataset,
)
from .stage1b_v2_factory import build_stage1b_v2_model_from_config
from .stage1b_v2_motif_relations import (
    build_packed_motif_relations,
    select_motif_target_window,
)
from .stage1b_v2_pretraining import Stage1BV2PretrainingModel
from .stage1b_v2_supervision import (
    Stage1BV2AuxiliaryHeads,
    build_explicit_motif_targets,
)
from .stage1b_v2_static_supervision import materialize_explicit_motif_targets
from .stage1b_v2_validation import evaluate_stage1b_v2_distributed


V2_LOSS_GROUPS = (
    "atom",
    "bond",
    "descriptor",
    "fingerprint",
    "graph_preference",
    "explicit_motif",
    "slot_matching",
    "slot_contrastive",
    "motif_aggregate",
)
V2_BASELINE_ARTIFACT_FILENAME = "constant_baseline_v2.json"


def stage1b_v2_smoke_config(config: Mapping[str, object]) -> dict:
    smoke = copy.deepcopy(dict(config))
    smoke["training"]["max_epochs"] = 1
    smoke["training"]["early_stopping_patience"] = 1
    smoke["training"]["max_batches_per_epoch"] = 1
    smoke["training"]["max_validation_batches"] = 1
    smoke["training"]["per_gpu_batch_size"] = min(
        int(smoke["training"]["per_gpu_batch_size"]), 2
    )
    return smoke


def _entropy(probabilities: Tensor) -> Tensor:
    probabilities = probabilities.clamp(1e-8, 1.0 - 1e-8)
    return -(probabilities * probabilities.log())


def _field_entropy(probabilities: Tensor, cardinalities: tuple[int, ...]) -> Tensor:
    values = []
    offset = 0
    for cardinality in cardinalities:
        values.append(_entropy(probabilities[offset : offset + cardinality]).sum())
        offset += cardinality
    return torch.stack(values).mean()


def _local_target_pass(
    records: Iterable[Mapping[str, object]],
    *,
    count_means: tuple[Tensor, Tensor] | None = None,
    batch_size: int = 64,
    optimized: bool = False,
) -> dict[str, Tensor | float | int]:
    if batch_size <= 0:
        raise ValueError("local baseline batch size must be positive")
    collator = (
        Stage1BV2OptimizedCollator(torch.zeros(10), torch.ones(10))
        if optimized
        else Stage1BCollator(torch.zeros(10), torch.ones(10))
    )
    atom_sum = torch.zeros(sum(ATOM_FEATURE_CARDINALITIES))
    bond_sum = torch.zeros(sum(BOND_FEATURE_CARDINALITIES))
    selected_atom_sum = torch.zeros(sum(ATOM_FEATURE_CARDINALITIES))
    selected_bond_sum = torch.zeros(sum(BOND_FEATURE_CARDINALITIES))
    count_sum = torch.zeros(3)
    selected_count_sum = torch.zeros(3)
    count_error = torch.tensor(0.0)
    selected_count_error = torch.tensor(0.0)
    motif_count = 0
    selected_count = 0
    valid_bonds = 0
    selected_valid_bonds = 0
    molecule_count = 0
    uniform_contrastive = 0.0
    pending = []

    def consume(record_batch):
        nonlocal atom_sum, bond_sum, selected_atom_sum, selected_bond_sum
        nonlocal count_sum, selected_count_sum, count_error, selected_count_error
        nonlocal motif_count, selected_count, valid_bonds, selected_valid_bonds
        nonlocal molecule_count, uniform_contrastive
        batch = collator(record_batch)
        if optimized:
            targets = materialize_explicit_motif_targets(batch.motif_counts)
            window = batch.target_window
        else:
            targets = build_explicit_motif_targets(batch.hierarchy)
            relations = build_packed_motif_relations(batch.hierarchy)
            window = select_motif_target_window(
                relations, batch.hierarchy, epoch=0, window_size=6
            )
        selected = window.target_motif_index
        atom_sum += targets.atom_histogram.sum(dim=0)
        bond_sum += targets.bond_histogram[targets.bond_histogram_mask].sum(dim=0)
        selected_atom_sum += targets.atom_histogram[selected].sum(dim=0)
        selected_mask = targets.bond_histogram_mask[selected]
        selected_bond_sum += targets.bond_histogram[selected][selected_mask].sum(dim=0)
        count_sum += targets.log_counts.sum(dim=0)
        selected_count_sum += targets.log_counts[selected].sum(dim=0)
        current_motif_count = int(targets.log_counts.shape[0])
        current_selected_count = int(selected.shape[0])
        motif_count += current_motif_count
        selected_count += current_selected_count
        valid_bonds += int(targets.bond_histogram_mask.sum().item())
        selected_valid_bonds += int(selected_mask.sum().item())
        molecule_count += len(record_batch)
        for molecule_index in range(len(record_batch)):
            motif_length = int(
                (targets.motif_ptr[molecule_index + 1] - targets.motif_ptr[molecule_index]).item()
            )
            target_length = int(
                (window.target_ptr[molecule_index + 1] - window.target_ptr[molecule_index]).item()
            )
            uniform_contrastive += target_length * math.log(motif_length)
        if count_means is not None:
            count_error += F.smooth_l1_loss(
                targets.log_counts,
                count_means[0].expand_as(targets.log_counts),
                reduction="sum",
            )
            selected_count_error += F.smooth_l1_loss(
                targets.log_counts[selected],
                count_means[1].expand_as(targets.log_counts[selected]),
                reduction="sum",
            )

    for record in records:
        pending.append(record)
        if len(pending) == batch_size:
            consume(pending)
            pending = []
    if pending:
        consume(pending)
    return {
        "atom_sum": atom_sum,
        "bond_sum": bond_sum,
        "selected_atom_sum": selected_atom_sum,
        "selected_bond_sum": selected_bond_sum,
        "count_sum": count_sum,
        "selected_count_sum": selected_count_sum,
        "count_error": count_error,
        "selected_count_error": selected_count_error,
        "motif_count": motif_count,
        "selected_count": selected_count,
        "valid_bonds": valid_bonds,
        "selected_valid_bonds": selected_valid_bonds,
        "molecule_count": molecule_count,
        "uniform_contrastive": uniform_contrastive,
    }


def compute_stage1b_v2_constant_baseline(
    records: Iterable[Mapping[str, object]],
    *,
    descriptor_mean: Tensor,
    descriptor_std: Tensor,
    local_statistics_batch_size: int = 64,
    optimized: bool = False,
) -> dict[str, float]:
    base = compute_constant_baseline(
        records,
        descriptor_mean=descriptor_mean,
        descriptor_std=descriptor_std,
    )
    first = _local_target_pass(
        records,
        batch_size=local_statistics_batch_size,
        optimized=optimized,
    )
    motif_count = int(first["motif_count"])
    selected_count = int(first["selected_count"])
    molecule_count = int(first["molecule_count"])
    if not motif_count or not selected_count or not molecule_count:
        raise ValueError("v2 baseline requires explicit and selected motifs")
    count_mean = first["count_sum"] / motif_count
    selected_count_mean = first["selected_count_sum"] / selected_count
    second = _local_target_pass(
        records,
        count_means=(count_mean, selected_count_mean),
        batch_size=local_statistics_batch_size,
        optimized=optimized,
    )

    atom_probability = first["atom_sum"] / motif_count
    explicit_atom = _field_entropy(atom_probability, ATOM_FEATURE_CARDINALITIES)
    explicit_bond = torch.tensor(0.0)
    if int(first["valid_bonds"]):
        explicit_bond = _field_entropy(
            first["bond_sum"] / int(first["valid_bonds"]),
            BOND_FEATURE_CARDINALITIES,
        )
    explicit_counts = second["count_error"] / (motif_count * 3)
    explicit_motif = torch.stack(
        (explicit_atom, explicit_bond, explicit_counts, torch.tensor(1.0))
    ).mean()

    selected_atom = _field_entropy(
        first["selected_atom_sum"] / selected_count,
        ATOM_FEATURE_CARDINALITIES,
    )
    selected_bond = torch.tensor(0.0)
    if int(first["selected_valid_bonds"]):
        selected_bond = _field_entropy(
            first["selected_bond_sum"] / int(first["selected_valid_bonds"]),
            BOND_FEATURE_CARDINALITIES,
        )
    selected_counts = second["selected_count_error"] / (selected_count * 3)
    selected_structure = torch.stack(
        (selected_atom, selected_bond, selected_counts, torch.tensor(1.0))
    ).mean()
    objectness_probability = selected_count / (molecule_count * 6)
    objectness = _entropy(torch.tensor(objectness_probability)) + _entropy(
        torch.tensor(1.0 - objectness_probability)
    )
    slot_matching = objectness + selected_structure
    slot_contrastive = float(first["uniform_contrastive"]) / selected_count
    baseline = {
        "atom": base["atom"],
        "bond": base["bond"],
        "descriptor": base["descriptor"],
        "fingerprint": base["fingerprint"],
        "graph_preference": base["preference"],
        "explicit_motif": float(explicit_motif.item()),
        "slot_matching": float(slot_matching.item()),
        "slot_contrastive": slot_contrastive,
        "motif_aggregate": base["motif"],
    }
    return {name: max(float(baseline[name]), 1e-8) for name in V2_LOSS_GROUPS}


def normalized_v2_validation_composite(
    model_losses: Mapping[str, float],
    baseline_losses: Mapping[str, float],
) -> tuple[float, dict[str, float]]:
    gains = {
        name: 1.0
        - float(model_losses[name]) / max(float(baseline_losses[name]), 1e-12)
        for name in V2_LOSS_GROUPS
    }
    return sum(gains.values()) / len(gains), gains


def _baseline_provenance(root: Path, manifest: Mapping[str, object]) -> dict:
    provenance = {
        "architecture_version": "stage1b_v2_explicit_motif_slots",
        "dataset_manifest_sha256": sha256_file(root / "manifest.json"),
        "canonical_dataset_hash": manifest["canonical_dataset_hash"],
        "split_hash": manifest["split_hash"],
        "target_window_epoch": 0,
    }
    if manifest.get("schema_version") == 3:
        provenance.update(
            {
                "execution_version": manifest["execution_version"],
                "parent_dataset_manifest_sha256": manifest[
                    "parent_dataset_manifest_sha256"
                ],
                "static_field_registry_hash": manifest[
                    "static_field_registry_hash"
                ],
            }
        )
    return provenance


def provision_stage1b_v2_constant_baseline(config: Mapping[str, object]) -> dict:
    root = Path(config["data"]["processed_root"])
    optimized = (
        config.get("execution", {}).get("version") == OPTIMIZED_EXECUTION_VERSION
    )
    dataset_class = (
        Stage1BV2OptimizedShardDataset if optimized else Stage1BV2ShardDataset
    )
    dataset = dataset_class(root, split=config["data"]["train_split"])
    baseline = compute_stage1b_v2_constant_baseline(
        dataset,
        descriptor_mean=dataset.descriptor_mean,
        descriptor_std=dataset.descriptor_std,
        local_statistics_batch_size=int(
            config["training"].get("baseline_local_batch_size", 64)
        ),
        optimized=optimized,
    )
    payload = {
        "schema_version": 3 if optimized else 2,
        "baseline": baseline,
        "provenance": _baseline_provenance(root, dataset.manifest),
    }
    path = root / V2_BASELINE_ARTIFACT_FILENAME
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    temporary.replace(path)
    return {"status": "pass", "path": str(path.resolve()), "sha256": sha256_file(path), **payload}


def _load_baseline(root: Path, manifest: Mapping[str, object]) -> dict[str, float]:
    path = root / V2_BASELINE_ARTIFACT_FILENAME
    if not path.exists():
        raise RuntimeError("Stage 1B-v2 constant baseline artifact is missing")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("provenance") != _baseline_provenance(root, manifest):
        raise RuntimeError("Stage 1B-v2 baseline provenance mismatch")
    baseline = payload.get("baseline")
    if not isinstance(baseline, dict) or set(baseline) != set(V2_LOSS_GROUPS):
        raise RuntimeError("Stage 1B-v2 baseline loss groups are invalid")
    values = {name: float(baseline[name]) for name in V2_LOSS_GROUPS}
    if not all(math.isfinite(value) and value > 0 for value in values.values()):
        raise RuntimeError("Stage 1B-v2 baseline values must be finite and positive")
    return values


@torch.no_grad()
def evaluate_stage1b_v2_model(
    model: Stage1BV2PretrainingModel,
    loader: DataLoader,
    *,
    device: torch.device,
    precision: str,
    max_batches: int | None = None,
) -> dict[str, float]:
    model.eval()
    sums = {name: 0.0 for name in V2_LOSS_GROUPS}
    preference_correct = 0
    preference_total = 0
    sample_count = 0
    batch_count = 0
    for batch_index, batch in enumerate(loader):
        if max_batches is not None and batch_index >= max_batches:
            break
        batch_count += 1
        batch.to(device)
        with _autocast(device, precision):
            output = model(batch)
        batch_size = len(batch.hierarchy.molecule_ids)
        sample_count += batch_size
        for name in V2_LOSS_GROUPS:
            sums[name] += float(output.losses[name].detach().float().item()) * batch_size
        if output.corrupted_auxiliary is not None:
            correct = output.auxiliary["preference_score"][batch.corruption_indices]
            corrupted = output.corrupted_auxiliary["preference_score"]
            preference_correct += int((correct > corrupted).sum().item())
            preference_total += int(correct.numel())
    if sample_count == 0:
        raise RuntimeError("Stage 1B-v2 validation split is empty")
    metrics = {name: value / sample_count for name, value in sums.items()}
    metrics["preference_accuracy"] = preference_correct / max(preference_total, 1)
    metrics["sample_count"] = float(sample_count)
    metrics["batch_count"] = float(batch_count)
    return metrics


def run_stage1b_v2_training(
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
    execution = config.get("execution", {})
    if execution.get("version") != OPTIMIZED_EXECUTION_VERSION:
        raise RuntimeError("formal Stage 1B-v2 training requires optimized execution")
    if execution.get("online_target_fallback") is not False:
        raise RuntimeError("online target fallback must be disabled")
    if execution.get("online_relation_fallback") is not False:
        raise RuntimeError("online relation fallback must be disabled")
    if int(training["num_workers"]) != 0:
        raise RuntimeError("optimized mutable collator requires num_workers == 0")
    performance_artifact = Path(execution["performance_validation_artifact"])
    if not performance_artifact.is_file():
        raise RuntimeError("optimized performance validation artifact is missing")
    performance_validation = json.loads(
        performance_artifact.read_text(encoding="utf-8")
    )
    if performance_validation.get("status") != "pass":
        raise RuntimeError("optimized performance validation did not pass")
    if performance_validation.get("execution_version") != OPTIMIZED_EXECUTION_VERSION:
        raise RuntimeError("performance artifact execution version mismatch")
    data_root = Path(data_config["processed_root"])
    train_dataset = Stage1BV2OptimizedShardDataset(
        data_root, split=data_config["train_split"]
    )
    validation_dataset = Stage1BV2OptimizedShardDataset(
        data_root, split=data_config["selection_split"]
    )
    output = Path(output_dir).expanduser().resolve()
    dataset_manifest_sha256 = sha256_file(data_root / "manifest.json")
    performance_provenance = performance_validation.get("provenance", {})
    if performance_provenance.get("git_commit") != _git_commit():
        raise RuntimeError("performance artifact was produced from another Git commit")
    if performance_provenance.get("config_hash") != _config_hash(config):
        raise RuntimeError("performance artifact resolved-config hash mismatch")
    if performance_provenance.get(
        "optimized_dataset_manifest_sha256"
    ) != dataset_manifest_sha256:
        raise RuntimeError("performance artifact dataset manifest mismatch")
    state_provenance = {
        "architecture_version": "stage1b_v2_explicit_motif_slots",
        "execution_version": OPTIMIZED_EXECUTION_VERSION,
        "seed": seed,
        "config_hash": _config_hash(config),
        "dataset_manifest_sha256": dataset_manifest_sha256,
        "parent_dataset_manifest_sha256": train_dataset.manifest[
            "parent_dataset_manifest_sha256"
        ],
        "static_field_registry_hash": train_dataset.manifest[
            "static_field_registry_hash"
        ],
        "performance_validation_artifact_sha256": sha256_file(
            performance_artifact
        ),
        "split_hash": train_dataset.manifest["split_hash"],
        "encoder_sha256": config["molecular_encoder"]["expected_sha256"],
        "git_commit": _git_commit(),
    }
    if rank == 0:
        output.mkdir(parents=True, exist_ok=True)
        if not resume and (output / "training_state.pt").exists():
            raise RuntimeError("v2 training state exists; pass resume explicitly")
    if distributed:
        dist.barrier()
    train_collator = Stage1BV2OptimizedCollator(
        train_dataset.descriptor_mean, train_dataset.descriptor_std
    )
    validation_collator = Stage1BV2OptimizedCollator(
        validation_dataset.descriptor_mean, validation_dataset.descriptor_std
    )
    baseline = _load_baseline(data_root, train_dataset.manifest)
    if rank == 0:
        (output / "constant_baseline.json").write_text(
            json.dumps(baseline, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

    token_model = build_stage1b_v2_model_from_config(config)
    model = Stage1BV2PretrainingModel(
        token_model=token_model,
        heads=Stage1BV2AuxiliaryHeads(hidden_dim=768, teacher_dim=600),
        target_window_size=int(config["motif"]["target_window_size"]),
        slot_contrastive_temperature=float(
            config["motif"]["slot_contrastive_temperature"]
        ),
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
        collate_fn=train_collator,
        num_workers=0,
        pin_memory=device.type == "cuda",
        drop_last=True,
    )
    if len(train_loader) == 0:
        raise RuntimeError("v2 training loader has no complete batch")
    validation_loader = None
    if rank == 0:
        validation_loader = DataLoader(
            validation_dataset,
            batch_size=per_gpu_batch,
            shuffle=False,
            collate_fn=validation_collator,
            num_workers=0,
        )
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = AdamW(
        trainable,
        lr=float(training["learning_rate"]),
        weight_decay=float(training["weight_decay"]),
        betas=tuple(float(value) for value in training["betas"]),
    )
    batches_per_epoch = min(
        len(train_loader), int(training.get("max_batches_per_epoch", len(train_loader)))
    )
    total_steps = int(training["max_epochs"]) * batches_per_epoch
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
        resumed_epoch, tracker = _load_training_state(
            output / "training_state.pt",
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            expected_provenance=state_provenance,
        )
        start_epoch = resumed_epoch + 1
        history = [
            json.loads(line)
            for line in (output / "history.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ] if rank == 0 else []
    training_model = (
        DistributedDataParallel(model, device_ids=[local_rank], broadcast_buffers=False)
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
        train_collator.set_target_window_epoch(epoch - 1)
        training_model.train()
        for batch_index, batch in enumerate(train_loader):
            if batch_index >= batches_per_epoch:
                break
            batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            with _autocast(device, precision):
                train_output = training_model(batch)
                loss = train_output.losses["total"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                trainable, float(training["gradient_clip_norm"])
            )
            optimizer.step()
            scheduler.step()
        if distributed:
            dist.barrier()
        validated_mode = performance_validation.get("validation", {}).get(
            "formal_mode"
        )
        if validated_mode not in {"distributed", "optimized_rank0_fallback"}:
            raise RuntimeError("performance artifact lacks a validated validation mode")
        distributed_validation = (
            bool(execution.get("distributed_validation", True))
            and validated_mode == "distributed"
        )
        max_validation_batches = (
            int(training["max_validation_batches"])
            if "max_validation_batches" in training
            else None
        )
        if distributed_validation:
            metrics = evaluate_stage1b_v2_distributed(
                model,
                validation_dataset,
                validation_collator,
                device=device,
                precision=precision,
                batch_size=per_gpu_batch,
                rank=rank,
                world_size=world_size,
                max_batches=max_validation_batches,
            )
        elif rank == 0:
            assert validation_loader is not None
            validation_collator.set_target_window_epoch(0)
            metrics = evaluate_stage1b_v2_model(
                model,
                validation_loader,
                device=device,
                precision=precision,
                max_batches=max_validation_batches,
            )
        else:
            metrics = None
        if rank == 0:
            assert metrics is not None
            composite, gains = normalized_v2_validation_composite(metrics, baseline)
            improved = tracker.update(composite, epoch=epoch)
            epoch_record = {
                "epoch": epoch,
                "target_window_epoch": epoch - 1,
                "validation_target_window_epoch": 0,
                "validation": metrics,
                "normalized_gains": gains,
                "validation_composite": composite,
                "learning_rate": scheduler.get_last_lr()[0],
            }
            history.append(epoch_record)
            with (output / "history.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(epoch_record, sort_keys=True) + "\n")
            if improved:
                manifest = train_dataset.manifest
                save_stage1b_v2_checkpoint(
                    output / "best",
                    fusion=model.token_model.fusion,
                    bridge=model.token_model.bridge,
                    heads=model.heads,
                    provenance={
                        "encoder_sha256": config["molecular_encoder"]["expected_sha256"],
                        "dataset_sha256": manifest["source_sha256"],
                        "dataset_manifest_sha256": dataset_manifest_sha256,
                        "execution_version": OPTIMIZED_EXECUTION_VERSION,
                        "parent_dataset_manifest_sha256": train_dataset.manifest[
                            "parent_dataset_manifest_sha256"
                        ],
                        "static_field_registry_hash": train_dataset.manifest[
                            "static_field_registry_hash"
                        ],
                        "performance_validation_artifact_sha256": state_provenance[
                            "performance_validation_artifact_sha256"
                        ],
                        "canonical_dataset_hash": manifest["canonical_dataset_hash"],
                        "split_hash": manifest["split_hash"],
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
            control = {"epoch": epoch, "stop": tracker.should_stop, "composite": composite}
            if distributed:
                _write_epoch_control(control_path, control)
        else:
            control = _wait_for_epoch_control(control_path, expected_epoch=epoch)
        if distributed:
            dist.barrier()
            if rank == 0:
                control_path.unlink(missing_ok=True)
            dist.barrier()
        if control["stop"]:
            break

    summary = None
    if rank == 0:
        summary = {
            "architecture_version": "stage1b_v2_explicit_motif_slots",
            "execution_version": OPTIMIZED_EXECUTION_VERSION,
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
