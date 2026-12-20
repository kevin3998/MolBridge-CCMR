from __future__ import annotations

import json
import math
import os
import platform
import statistics
import time
from datetime import timedelta
from pathlib import Path
from typing import Any, Callable, Mapping

import torch
import torch.distributed as dist
from torch.optim import AdamW
from torch.utils.data import DataLoader

from .config import load_config
from .graph_encoder import sha256_file
from .stage1b_pretraining import Stage1BCollator
from .stage1b_training import (
    _autocast,
    _config_hash,
    _git_commit,
)
from .stage1b_v2_model import Stage1BV2GraphTokenModel
from .stage1b_v2_optimized_batch import Stage1BV2OptimizedCollator
from .stage1b_v2_optimized_data import (
    OPTIMIZED_EXECUTION_VERSION,
    Stage1BV2OptimizedShardDataset,
)
from .stage1b_v2_pretraining import Stage1BV2PretrainingModel
from .stage1b_v2_supervision import Stage1BV2AuxiliaryHeads
from .stage1b_v2_factory import build_stage1b_v2_model_from_config
from .stage1b_v2_training import (
    V2_LOSS_GROUPS,
    _load_baseline,
    evaluate_stage1b_v2_model,
    normalized_v2_validation_composite,
)
from .stage1b_v2_validation import evaluate_stage1b_v2_distributed


def _configure_optimization_determinism() -> dict[str, Any]:
    """Lock deterministic CUDA math without changing the BF16 attention backend."""

    required_workspace = ":4096:8"
    current_workspace = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    if torch.cuda.is_initialized() and current_workspace != required_workspace:
        raise RuntimeError(
            "CUBLAS_WORKSPACE_CONFIG must be set before CUDA initialization"
        )
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = required_workspace
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.set_float32_matmul_precision("highest")
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    return {
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
        "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "tf32_matmul_allowed": bool(torch.backends.cuda.matmul.allow_tf32),
        "tf32_cudnn_allowed": bool(torch.backends.cudnn.allow_tf32),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
    }


def _configure_optimization_performance_runtime() -> dict[str, Any]:
    """Match formal BF16 training while keeping timing inputs explicitly locked."""

    required_workspace = ":4096:8"
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != required_workspace:
        raise RuntimeError(
            "performance timing requires the locked cuBLAS workspace config"
        )
    torch.use_deterministic_algorithms(False)
    torch.set_float32_matmul_precision("highest")
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    return {
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
        "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "tf32_matmul_allowed": bool(torch.backends.cuda.matmul.allow_tf32),
        "tf32_cudnn_allowed": bool(torch.backends.cudnn.allow_tf32),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
    }


def _optimization_distributed_context() -> tuple[bool, int, int, int]:
    """Create the gate's CPU control plane without a long-lived NCCL wait.

    The optimization gate deliberately runs the single-GPU reference evaluator
    before the four-rank optimized evaluator.  The other ranks can therefore
    wait for tens of minutes.  They only exchange Python metric objects, so a
    Gloo process group is the correct control plane; enqueuing a CUDA/NCCL
    barrier here can trip NCCL's heartbeat watchdog while rank zero is busy in
    the reference CUDA path.
    """

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    distributed = world_size > 1
    if distributed:
        if not torch.cuda.is_available():
            raise RuntimeError(
                "Formal Stage 1B optimization validation requires CUDA GPUs."
            )
        torch.cuda.set_device(local_rank)
        if not dist.is_initialized():
            dist.init_process_group(
                backend="gloo",
                timeout=timedelta(hours=2),
            )
        elif dist.get_backend() != "gloo":
            raise RuntimeError(
                "Stage 1B optimization validation requires a Gloo control plane."
            )
    return distributed, rank, local_rank, world_size


def load_execution_reference(path: str | Path) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("stage") != "route_b_stage1b_v2_execution_reference":
        raise ValueError("execution reference has the wrong stage")
    if payload.get("formal_resume_prohibited") is not True:
        raise ValueError("pre-optimization reference must prohibit formal resume")
    if payload.get("candidate_library_accessed") is not False or payload.get(
        "sealed_data_accessed"
    ) is not False:
        raise ValueError("execution reference violates data isolation")
    return payload


def _model(config: Mapping[str, Any], device: torch.device) -> Stage1BV2PretrainingModel:
    token_model = build_stage1b_v2_model_from_config(config)
    return Stage1BV2PretrainingModel(
        token_model=token_model,
        heads=Stage1BV2AuxiliaryHeads(hidden_dim=768, teacher_dim=600),
        target_window_size=int(config["motif"]["target_window_size"]),
        slot_contrastive_temperature=float(
            config["motif"]["slot_contrastive_temperature"]
        ),
    ).to(device)


def _set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _restore_rng(cpu_state: torch.Tensor, cuda_state: torch.Tensor | None) -> None:
    torch.set_rng_state(cpu_state)
    if cuda_state is not None:
        torch.cuda.set_rng_state(cuda_state)


def _tensor_close(actual, expected, *, rtol: float, atol: float) -> bool:
    return bool(torch.allclose(actual, expected, rtol=rtol, atol=atol))


def _forward_backward_equivalence(
    model: Stage1BV2PretrainingModel,
    reference_batch,
    optimized_batch,
    *,
    device: torch.device,
    precision: str,
    loss_rtol: float,
    loss_atol: float,
    gradient_rtol: float,
    gradient_atol: float,
) -> dict[str, Any]:
    model.train()
    parameters = [item for item in model.parameters() if item.requires_grad]
    _set_seed(17)
    cpu_rng = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state() if device.type == "cuda" else None
    model.zero_grad(set_to_none=True)
    with _autocast(device, precision):
        reference = model.forward_reference(reference_batch, epoch=0)
        reference_loss = reference.losses["total"]
    reference_loss.backward()
    reference_gradients = [
        None if item.grad is None else item.grad.detach().cpu().clone()
        for item in parameters
    ]
    reference_losses = {
        key: value.detach().float().cpu() for key, value in reference.losses.items()
    }
    model.zero_grad(set_to_none=True)
    _restore_rng(cpu_rng, cuda_rng)
    with _autocast(device, precision):
        optimized = model(optimized_batch)
        optimized_loss = optimized.losses["total"]
    optimized_loss.backward()
    loss_pass = all(
        _tensor_close(
            optimized.losses[name].detach().float().cpu(),
            reference_losses[name],
            rtol=loss_rtol,
            atol=loss_atol,
        )
        for name in reference_losses
    )
    gradient_pass = True
    maximum_gradient_absolute_error = 0.0
    for parameter, expected in zip(parameters, reference_gradients, strict=True):
        actual = None if parameter.grad is None else parameter.grad.detach().cpu()
        if actual is None or expected is None:
            gradient_pass &= actual is None and expected is None
            continue
        maximum_gradient_absolute_error = max(
            maximum_gradient_absolute_error,
            float((actual.float() - expected.float()).abs().max().item()),
        )
        gradient_pass &= _tensor_close(
            actual.float(),
            expected.float(),
            rtol=gradient_rtol,
            atol=gradient_atol,
        )
    assignment_equal = torch.equal(
        reference.assignment.target_to_slot,
        optimized.assignment.target_to_slot,
    ) and torch.equal(
        reference.assignment.target_motif_index,
        optimized.assignment.target_motif_index,
    )
    model.zero_grad(set_to_none=True)
    return {
        "status": "pass" if loss_pass and gradient_pass and assignment_equal else "fail",
        "loss_pass": loss_pass,
        "gradient_pass": gradient_pass,
        "assignment_index_exact": assignment_equal,
        "maximum_gradient_absolute_error": maximum_gradient_absolute_error,
        "loss_absolute_errors": {
            name: abs(
                float(optimized.losses[name].detach().float().cpu())
                - float(reference_losses[name])
            )
            for name in reference_losses
        },
    }


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _time_step(
    model: Stage1BV2PretrainingModel,
    batch,
    *,
    reference: bool,
    optimizer: AdamW,
    device: torch.device,
    precision: str,
) -> float:
    optimizer.zero_grad(set_to_none=True)
    _synchronize(device)
    started = time.perf_counter()
    with _autocast(device, precision):
        output = (
            model.forward_reference(batch, epoch=0)
            if reference
            else model(batch)
        )
        loss = output.losses["total"]
    loss.backward()
    torch.nn.utils.clip_grad_norm_(
        [item for item in model.parameters() if item.requires_grad], 1.0
    )
    optimizer.step()
    _synchronize(device)
    elapsed = time.perf_counter() - started
    if not math.isfinite(float(loss.detach().float())):
        raise RuntimeError("non-finite loss during performance benchmark")
    return elapsed


def _distribution(values: list[float]) -> dict[str, float]:
    ordered = sorted(values)
    p95_index = max(0, math.ceil(0.95 * len(ordered)) - 1)
    return {
        "median_seconds": statistics.median(values),
        "p95_seconds": ordered[p95_index],
        "minimum_seconds": ordered[0],
        "maximum_seconds": ordered[-1],
    }


def _benchmark_train_steps(
    model: Stage1BV2PretrainingModel,
    reference_batch,
    optimized_batch,
    *,
    device: torch.device,
    precision: str,
    warmup_steps: int,
    timed_steps: int,
) -> dict[str, Any]:
    model.train()
    optimizer = AdamW(
        [item for item in model.parameters() if item.requires_grad],
        lr=2e-4,
        weight_decay=0.05,
        betas=(0.9, 0.98),
    )
    for index in range(warmup_steps):
        for reference, batch in (
            ((True, reference_batch), (False, optimized_batch))
            if index % 2 == 0
            else ((False, optimized_batch), (True, reference_batch))
        ):
            _time_step(
                model,
                batch,
                reference=reference,
                optimizer=optimizer,
                device=device,
                precision=precision,
            )
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    timings = {"reference": [], "optimized": []}
    for index in range(timed_steps):
        order = (
            (("reference", True, reference_batch), ("optimized", False, optimized_batch))
            if index % 2 == 0
            else (("optimized", False, optimized_batch), ("reference", True, reference_batch))
        )
        for name, reference, batch in order:
            timings[name].append(
                _time_step(
                    model,
                    batch,
                    reference=reference,
                    optimizer=optimizer,
                    device=device,
                    precision=precision,
                )
            )
    reference = _distribution(timings["reference"])
    optimized = _distribution(timings["optimized"])
    peak = (
        int(torch.cuda.max_memory_allocated(device))
        if device.type == "cuda"
        else 0
    )
    return {
        "warmup_steps_per_path": warmup_steps,
        "timed_steps_per_path": timed_steps,
        "reference": reference,
        "optimized": optimized,
        "median_speedup": reference["median_seconds"] / optimized["median_seconds"],
        "p95_speedup": reference["p95_seconds"] / optimized["p95_seconds"],
        "peak_memory_bytes": peak,
    }


def _evaluate_reference(
    model,
    dataset,
    collator,
    *,
    device: torch.device,
    precision: str,
    batch_size: int,
) -> dict[str, float]:
    model.eval()
    sums = {name: 0.0 for name in V2_LOSS_GROUPS}
    sample_count = 0
    preference_correct = 0
    preference_total = 0
    for records in DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=lambda values: values,
        num_workers=0,
    ):
        batch = collator(records).to(device)
        with torch.no_grad(), _autocast(device, precision):
            output = model.forward_reference(batch, epoch=0)
        count = len(records)
        sample_count += count
        for name in V2_LOSS_GROUPS:
            sums[name] += float(output.losses[name].detach().float().item()) * count
        if output.corrupted_auxiliary is not None:
            correct = output.auxiliary["preference_score"][batch.corruption_indices]
            corrupted = output.corrupted_auxiliary["preference_score"]
            preference_correct += int((correct > corrupted).sum().item())
            preference_total += int(correct.numel())
    result = {name: value / sample_count for name, value in sums.items()}
    result["preference_accuracy"] = preference_correct / max(preference_total, 1)
    result["sample_count"] = float(sample_count)
    result["batch_count"] = float(math.ceil(sample_count / batch_size))
    return result


def _validation_equivalence(
    reference: Mapping[str, float],
    optimized: Mapping[str, float],
    baseline: Mapping[str, float],
) -> dict[str, Any]:
    loss_errors = {
        name: abs(float(reference[name]) - float(optimized[name]))
        for name in V2_LOSS_GROUPS
    }
    reference_composite, _ = normalized_v2_validation_composite(reference, baseline)
    optimized_composite, _ = normalized_v2_validation_composite(optimized, baseline)
    return {
        "loss_absolute_errors": loss_errors,
        "composite_absolute_error": abs(reference_composite - optimized_composite),
        "preference_accuracy_exact": (
            reference["preference_accuracy"] == optimized["preference_accuracy"]
        ),
        "sample_count_exact": reference["sample_count"] == optimized["sample_count"],
        "batch_count_exact": reference["batch_count"] == optimized["batch_count"],
        "status": (
            "pass"
            if max(loss_errors.values()) <= 1e-6
            and abs(reference_composite - optimized_composite) <= 1e-7
            and reference["preference_accuracy"] == optimized["preference_accuracy"]
            and reference["sample_count"] == optimized["sample_count"]
            and reference["batch_count"] == optimized["batch_count"]
            else "fail"
        ),
    }


def run_stage1b_v2_optimization_validation(
    *,
    config_path: str | Path,
    reference_path: str | Path,
    output_path: str | Path,
    warmup_steps: int = 5,
    timed_steps: int = 50,
) -> dict[str, Any] | None:
    equivalence_runtime = _configure_optimization_determinism()
    distributed, rank, local_rank, world_size = _optimization_distributed_context()
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    config = load_config(config_path)
    reference_artifact = load_execution_reference(reference_path)
    if config.get("execution", {}).get("version") != OPTIMIZED_EXECUTION_VERSION:
        raise RuntimeError("optimization validation requires optimized config")
    root = Path(config["data"]["processed_root"])
    train = Stage1BV2OptimizedShardDataset(root, split=config["data"]["train_split"])
    validation = Stage1BV2OptimizedShardDataset(
        root, split=config["data"]["selection_split"]
    )
    batch_size = int(config["training"]["per_gpu_batch_size"])
    optimized_collator = Stage1BV2OptimizedCollator(
        train.descriptor_mean, train.descriptor_std
    )
    raw_collator = Stage1BCollator(train.descriptor_mean, train.descriptor_std)
    records = [train[index] for index in range(batch_size)]
    reference_batch = raw_collator(records).to(device)
    optimized_batch = optimized_collator(records).to(device)

    equivalence = None
    train_benchmark = None
    if rank == 0:
        _set_seed(17)
        benchmark_model = _model(config, device)
        equivalence = {
            "float32": _forward_backward_equivalence(
                benchmark_model,
                reference_batch,
                optimized_batch,
                device=device,
                precision="float32",
                loss_rtol=1e-6,
                loss_atol=1e-7,
                gradient_rtol=1e-5,
                gradient_atol=1e-7,
            )
        }
        if device.type == "cuda":
            equivalence["bf16"] = _forward_backward_equivalence(
                benchmark_model,
                reference_batch,
                optimized_batch,
                device=device,
                precision="bf16",
                loss_rtol=2e-3,
                loss_atol=2e-4,
                gradient_rtol=5e-3,
                gradient_atol=5e-4,
            )
        performance_runtime = _configure_optimization_performance_runtime()
        train_benchmark = _benchmark_train_steps(
            benchmark_model,
            reference_batch,
            optimized_batch,
            device=device,
            precision="bf16" if device.type == "cuda" else "float32",
            warmup_steps=warmup_steps,
            timed_steps=timed_steps,
        )
        del benchmark_model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    if distributed:
        dist.barrier()

    validation_runtime = _configure_optimization_determinism()
    _set_seed(17)
    validation_model = _model(config, device).eval()
    validation_raw_collator = Stage1BCollator(
        validation.descriptor_mean, validation.descriptor_std
    )
    validation_optimized_collator = Stage1BV2OptimizedCollator(
        validation.descriptor_mean, validation.descriptor_std
    )
    reference_metrics = None
    reference_seconds = None
    if rank == 0:
        started = time.perf_counter()
        reference_metrics = _evaluate_reference(
            validation_model,
            validation,
            validation_raw_collator,
            device=device,
            precision="bf16" if device.type == "cuda" else "float32",
            batch_size=batch_size,
        )
        _synchronize(device)
        reference_seconds = time.perf_counter() - started
    if distributed:
        objects = [reference_metrics, reference_seconds]
        dist.broadcast_object_list(objects, src=0)
        reference_metrics, reference_seconds = objects
        dist.barrier()
    started = time.perf_counter()
    optimized_metrics = evaluate_stage1b_v2_distributed(
        validation_model,
        validation,
        validation_optimized_collator,
        device=device,
        precision="bf16" if device.type == "cuda" else "float32",
        batch_size=batch_size,
        rank=rank,
        world_size=world_size,
    )
    _synchronize(device)
    if distributed:
        dist.barrier()
    optimized_seconds = time.perf_counter() - started

    report = None
    if rank == 0:
        assert reference_metrics is not None and optimized_metrics is not None
        baseline = _load_baseline(root, train.manifest)
        validation_equivalence = _validation_equivalence(
            reference_metrics, optimized_metrics, baseline
        )
        distributed_speedup = reference_seconds / optimized_seconds
        validation_mode = "distributed"
        validation_performance_pass = distributed_speedup >= 3.0
        if validation_equivalence["status"] != "pass":
            fallback_loader = DataLoader(
                validation,
                batch_size=batch_size,
                shuffle=False,
                collate_fn=validation_optimized_collator,
                num_workers=0,
            )
            started = time.perf_counter()
            fallback_metrics = evaluate_stage1b_v2_model(
                validation_model,
                fallback_loader,
                device=device,
                precision="bf16" if device.type == "cuda" else "float32",
            )
            _synchronize(device)
            fallback_seconds = time.perf_counter() - started
            fallback_equivalence = _validation_equivalence(
                reference_metrics, fallback_metrics, baseline
            )
            validation_mode = "optimized_rank0_fallback"
            validation_performance_pass = fallback_equivalence["status"] == "pass"
        else:
            fallback_metrics = None
            fallback_seconds = None
            fallback_equivalence = None
        assert train_benchmark is not None and equivalence is not None
        gates = {
            "equivalence": all(item["status"] == "pass" for item in equivalence.values()),
            "train_median_speedup": train_benchmark["median_speedup"] >= 2.0,
            "train_p95_speedup": train_benchmark["p95_speedup"] >= 1.67,
            "peak_memory": train_benchmark["peak_memory_bytes"] < 18 * 1024**3,
            "validation": validation_performance_pass,
            "optimized_manifest": train.manifest.get("status") == "pass",
            "data_isolation": (
                train.manifest.get("candidate_library_accessed") is False
                and train.manifest.get("sealed_data_accessed") is False
            ),
        }
        report = {
            "schema_version": 1,
            "stage": "route_b_stage1b_v2_execution_optimization_validation",
            "execution_version": OPTIMIZED_EXECUTION_VERSION,
            "status": "pass" if all(gates.values()) else "fail",
            "gates": gates,
            "reference_artifact": reference_artifact,
            "equivalence": equivalence,
            "train_step_benchmark": train_benchmark,
            "validation": {
                "formal_mode": validation_mode,
                "reference_seconds": reference_seconds,
                "distributed_seconds": optimized_seconds,
                "distributed_speedup": distributed_speedup,
                "reference_metrics": reference_metrics,
                "optimized_metrics": optimized_metrics,
                "distributed_equivalence": validation_equivalence,
                "fallback_metrics": fallback_metrics,
                "fallback_seconds": fallback_seconds,
                "fallback_equivalence": fallback_equivalence,
            },
            "provenance": {
                "git_commit": _git_commit(),
                "config_path": str(Path(config_path).resolve()),
                "config_hash": _config_hash(config),
                "config_file_sha256": sha256_file(config_path),
                "optimized_dataset_manifest_sha256": sha256_file(
                    root / "manifest.json"
                ),
                "parent_dataset_manifest_sha256": train.manifest[
                    "parent_dataset_manifest_sha256"
                ],
                "static_field_registry_hash": train.manifest[
                    "static_field_registry_hash"
                ],
            },
            "environment": {
                "python": platform.python_version(),
                "pytorch": torch.__version__,
                "cuda": torch.version.cuda,
                "world_size": world_size,
                "distributed_control_backend": (
                    dist.get_backend() if distributed else None
                ),
                "equivalence_runtime": equivalence_runtime,
                "performance_runtime": performance_runtime,
                "validation_runtime": validation_runtime,
                "device": (
                    torch.cuda.get_device_name(device)
                    if device.type == "cuda"
                    else "cpu"
                ),
            },
            "candidate_library_accessed": False,
            "sealed_data_accessed": False,
        }
        destination = Path(output_path).expanduser().resolve()
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(f".{destination.name}.tmp")
        temporary.write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, destination)
    if distributed:
        dist.barrier()
        dist.destroy_process_group()
    return report
