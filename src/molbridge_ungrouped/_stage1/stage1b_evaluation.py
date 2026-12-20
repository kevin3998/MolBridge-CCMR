from __future__ import annotations

import dataclasses
import json
import platform
import statistics
from collections.abc import Iterable
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor

from .hierarchical_fusion import HierarchicalMemory
from .hierarchical_motif_builder import MOTIF_SOURCE_BRICS
from .stage1b_pretraining import (
    Stage1BPretrainingModel,
    compute_stage1b_losses,
    compute_stage1b_motif_loss_per_sample,
)


HIERARCHY_LEVELS = ("atom", "motif", "global")
LOSS_GROUPS = ("atom", "bond", "motif", "descriptor", "fingerprint", "preference")


def _gate(value: float | bool, threshold: float | bool, *, comparison: str) -> dict:
    if comparison == ">=":
        passed = float(value) >= float(threshold)
    elif comparison == ">":
        passed = float(value) > float(threshold)
    elif comparison == "<=":
        passed = float(value) <= float(threshold)
    elif comparison == "is":
        passed = bool(value) is bool(threshold)
    else:  # pragma: no cover - internal programming guard
        raise ValueError(f"Unsupported gate comparison: {comparison}")
    return {
        "value": value,
        "threshold": threshold,
        "comparison": comparison,
        "pass": passed,
    }


def assess_stage1b_metrics(metrics: dict, *, device_type: str) -> dict:
    numerical_tolerance = 1e-5 if device_type == "cuda" else 1e-6
    test_losses = metrics["test_losses"]
    baseline = metrics["constant_baseline"]
    all_tasks_beat_baseline = all(
        float(test_losses[name]) < float(baseline[name]) for name in LOSS_GROUPS
    )
    repeat_noise = float(metrics["repeat_token_max_abs_error"])
    meaningful_bond_distance = max(1e-6, repeat_noise * 10.0)
    gates = {
        "permutation_invariance": _gate(
            metrics["permutation_max_abs_error"], numerical_tolerance, comparison="<="
        ),
        "shuffle_atom": _gate(metrics["shuffle_atom_loss_ratio"], 1.10, comparison=">="),
        "shuffle_motif": _gate(metrics["shuffle_motif_loss_ratio"], 1.10, comparison=">="),
        "shuffle_global": _gate(metrics["shuffle_global_loss_ratio"], 1.10, comparison=">="),
        "shuffle_all": _gate(
            metrics["shuffle_all_auxiliary_loss_ratio"], 1.20, comparison=">="
        ),
        "motif_deletion_distance": _gate(
            metrics["motif_deletion_median_cosine_distance"], 0.02, comparison=">="
        ),
        "motif_deletion_loss": _gate(
            metrics["motif_deletion_loss_ratio"], 1.05, comparison=">="
        ),
        "repeat_determinism": _gate(repeat_noise, numerical_tolerance, comparison="<="),
        "bond_perturbation_distance": _gate(
            metrics["bond_token_median_cosine_distance"],
            meaningful_bond_distance,
            comparison=">",
        ),
        "preference_accuracy": _gate(metrics["preference_accuracy"], 0.75, comparison=">="),
        "preference_auroc": _gate(metrics["preference_auroc"], 0.80, comparison=">="),
        "atom_no_collapse": _gate(
            metrics["atom_cross_molecule_std"], 1e-3, comparison=">"
        ),
        "motif_no_collapse": _gate(
            metrics["motif_cross_molecule_std"], 1e-3, comparison=">"
        ),
        "global_no_collapse": _gate(
            metrics["global_cross_molecule_std"], 1e-3, comparison=">"
        ),
        "all_tasks_beat_baseline": _gate(
            all_tasks_beat_baseline, True, comparison="is"
        ),
        "normalized_composite_gain": _gate(
            metrics["normalized_composite_gain"], 0.15, comparison=">="
        ),
    }
    return {"pass": all(gate["pass"] for gate in gates.values()), "gates": gates}


def binary_auroc(positive_scores: Tensor, negative_scores: Tensor) -> float:
    """Return exact rank-based AUROC with half credit for tied pairs."""

    positive = positive_scores.detach().float().reshape(-1).cpu()
    negative = negative_scores.detach().float().reshape(-1).cpu()
    if positive.numel() == 0 or negative.numel() == 0:
        raise ValueError("AUROC requires at least one positive and one negative score.")
    scores = torch.cat((positive, negative))
    labels = torch.cat(
        (
            torch.ones(positive.numel(), dtype=torch.bool),
            torch.zeros(negative.numel(), dtype=torch.bool),
        )
    )
    order = torch.argsort(scores, stable=True)
    sorted_scores = scores[order]
    ranks = torch.empty_like(scores, dtype=torch.float64)
    start = 0
    while start < sorted_scores.numel():
        end = start + 1
        while end < sorted_scores.numel() and sorted_scores[end] == sorted_scores[start]:
            end += 1
        average_rank = (start + 1 + end) / 2.0
        ranks[order[start:end]] = average_rank
        start = end
    positive_rank_sum = ranks[labels].sum()
    positive_count = positive.numel()
    negative_count = negative.numel()
    statistic = positive_rank_sum - positive_count * (positive_count + 1) / 2
    return float((statistic / (positive_count * negative_count)).item())


def _cycle_packed(values: Tensor, ptr: Tensor) -> tuple[Tensor, Tensor]:
    batch_size = int(ptr.numel() - 1)
    if batch_size < 2:
        raise ValueError("Cross-molecule shuffling requires at least two molecules.")
    segments = [values[int(ptr[i]) : int(ptr[i + 1])] for i in range(batch_size)]
    cycled = segments[1:] + segments[:1]
    lengths = [int(segment.shape[0]) for segment in cycled]
    new_ptr = torch.tensor(
        [0, *torch.tensor(lengths, dtype=torch.long).cumsum(0).tolist()],
        dtype=ptr.dtype,
        device=ptr.device,
    )
    return torch.cat(cycled, dim=0), new_ptr


def shuffle_hierarchical_memory(
    memory: HierarchicalMemory,
    *,
    levels: Iterable[str],
) -> HierarchicalMemory:
    """Cycle whole molecule memories while retaining the original labels."""

    requested = frozenset(levels)
    unknown = requested - set(HIERARCHY_LEVELS)
    if unknown:
        raise ValueError(f"Unknown hierarchy levels: {sorted(unknown)}")
    if not requested:
        raise ValueError("At least one hierarchy level must be shuffled.")
    changes = {}
    if "atom" in requested:
        changes["atom_memory"], changes["atom_ptr"] = _cycle_packed(
            memory.atom_memory, memory.atom_ptr
        )
    if "motif" in requested:
        changes["motif_memory"], changes["motif_ptr"] = _cycle_packed(
            memory.motif_memory, memory.motif_ptr
        )
    if "global" in requested:
        if memory.global_memory.shape[0] < 2:
            raise ValueError("Cross-molecule shuffling requires at least two molecules.")
        changes["global_memory"] = memory.global_memory.roll(shifts=-1, dims=0)
    return dataclasses.replace(memory, **changes)


def delete_nonfallback_motifs(memory, hierarchy) -> tuple[HierarchicalMemory, Tensor]:
    """Delete one deterministic non-fallback motif from every eligible molecule."""

    keep = torch.ones(
        memory.motif_memory.shape[0], dtype=torch.bool, device=memory.motif_memory.device
    )
    affected = torch.zeros(
        len(memory.molecule_ids), dtype=torch.bool, device=memory.motif_memory.device
    )
    new_lengths = []
    for graph_index in range(len(memory.molecule_ids)):
        motif_start = int(memory.motif_ptr[graph_index])
        motif_end = int(memory.motif_ptr[graph_index + 1])
        atom_count = int(hierarchy.graphs.ptr[graph_index + 1] - hierarchy.graphs.ptr[graph_index])
        eligible = []
        preferred = []
        for motif_index in range(motif_start, motif_end):
            motif_size = int(
                hierarchy.motif_atom_ptr[motif_index + 1]
                - hierarchy.motif_atom_ptr[motif_index]
            )
            source_mask = int(hierarchy.motif_source_mask[motif_index])
            is_fallback = source_mask == MOTIF_SOURCE_BRICS and motif_size == atom_count
            if not is_fallback:
                eligible.append(motif_index)
                if source_mask != MOTIF_SOURCE_BRICS:
                    preferred.append(motif_index)
        if eligible:
            selected = preferred[0] if preferred else eligible[0]
            keep[selected] = False
            affected[graph_index] = True
            new_lengths.append(motif_end - motif_start - 1)
        else:
            new_lengths.append(motif_end - motif_start)
    new_ptr = torch.tensor(
        [0, *torch.tensor(new_lengths, dtype=torch.long).cumsum(0).tolist()],
        dtype=memory.motif_ptr.dtype,
        device=memory.motif_ptr.device,
    )
    return (
        dataclasses.replace(
            memory,
            motif_memory=memory.motif_memory[keep],
            motif_ptr=new_ptr,
        ),
        affected,
    )


def _autocast(device: torch.device, precision: str):
    if device.type == "cuda" and precision == "bf16":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()


def _reverse_packed(values: Tensor, ptr: Tensor) -> Tensor:
    return torch.cat(
        [values[int(ptr[i]) : int(ptr[i + 1])].flip(0) for i in range(ptr.numel() - 1)],
        dim=0,
    )


def _auxiliary_total(losses: dict[str, Tensor]) -> Tensor:
    return (
        losses["atom"]
        + losses["bond"]
        + losses["motif"]
        + 0.5 * losses["descriptor"]
        + losses["fingerprint"]
    )


def _cross_molecule_std(values: list[Tensor]) -> float:
    stacked = torch.cat(values, dim=0).float()
    if stacked.shape[0] < 2:
        raise ValueError("Cross-molecule token variance requires at least two molecules.")
    return float(stacked.std(dim=0, correction=0).mean().item())


@torch.no_grad()
def evaluate_stage1b_counterfactuals(
    model: Stage1BPretrainingModel,
    loader,
    *,
    constant_baseline: dict[str, float],
    device: torch.device,
    precision: str,
) -> dict:
    """Evaluate all preregistered Stage 1B structural counterfactuals."""

    model.eval()
    loss_sums = {name: 0.0 for name in LOSS_GROUPS}
    sample_count = 0
    preference_loss_sum = 0.0
    preference_pair_count = 0
    correct_scores = []
    corrupted_scores = []
    bond_distances = []
    motif_distances = []
    level_summaries = {name: [] for name in HIERARCHY_LEVELS}
    permutation_max_error = 0.0
    repeat_max_error = 0.0
    deletion_motif_loss = 0.0
    deletion_base_motif_loss = 0.0
    deletion_sample_count = 0
    shuffle_sums = {"atom": 0.0, "motif": 0.0, "global": 0.0, "all": 0.0}
    shuffle_bases = {"atom": 0.0, "motif": 0.0, "global": 0.0, "all": 0.0}
    shuffle_sample_count = 0

    for batch in loader:
        batch.to(device)
        batch_size = len(batch.hierarchy.molecule_ids)
        with _autocast(device, precision):
            output = model(batch)
        sample_count += batch_size
        for name in LOSS_GROUPS:
            if name != "preference":
                loss_sums[name] += float(output.losses[name].float().item()) * batch_size

        tokens = output.token_output.tokens
        level_summaries["atom"].append(tokens[:, :8].mean(dim=1).detach().cpu())
        level_summaries["motif"].append(tokens[:, 8:14].mean(dim=1).detach().cpu())
        level_summaries["global"].append(tokens[:, 14:16].mean(dim=1).detach().cpu())

        if output.corrupted_auxiliary is not None:
            pair_count = int(batch.corruption_indices.numel())
            preference_pair_count += pair_count
            preference_loss_sum += float(output.losses["preference"].float().item()) * pair_count
            selected_correct = output.auxiliary["preference_score"][batch.corruption_indices]
            selected_corrupt = output.corrupted_auxiliary["preference_score"]
            correct_scores.append(selected_correct.detach().float().cpu())
            corrupted_scores.append(selected_corrupt.detach().float().cpu())
            correct_pair_tokens = tokens[batch.corruption_indices].reshape(pair_count, -1).float()
            corrupt_pair_tokens = output.corrupted_token_output.tokens.reshape(pair_count, -1).float()
            bond_distances.append(
                (1.0 - F.cosine_similarity(correct_pair_tokens, corrupt_pair_tokens, dim=-1))
                .detach()
                .cpu()
            )

        encoder_device_type = batch.hierarchy.graphs.x.device.type
        autocast_disabled = (
            torch.autocast(device_type=encoder_device_type, enabled=False)
            if encoder_device_type in {"cpu", "cuda"}
            else nullcontext()
        )
        with autocast_disabled:
            encoded = model.token_model.encoder(batch.hierarchy.graphs)
        with _autocast(device, precision):
            memory = model.token_model.fusion(encoded, batch.hierarchy)
            repeated = model.token_model.qformer(memory).tokens
            repeat_max_error = max(
                repeat_max_error,
                float((tokens - repeated).abs().max().float().item()),
            )
            permuted_memory = dataclasses.replace(
                memory,
                atom_memory=_reverse_packed(memory.atom_memory, memory.atom_ptr),
                motif_memory=_reverse_packed(memory.motif_memory, memory.motif_ptr),
            )
            permuted = model.token_model.qformer(permuted_memory).tokens
            permutation_max_error = max(
                permutation_max_error,
                float((repeated - permuted).abs().max().float().item()),
            )

            deleted_memory, affected = delete_nonfallback_motifs(memory, batch.hierarchy)
            if affected.any():
                deleted_tokens = model.token_model.qformer(deleted_memory).tokens
                distances = 1.0 - F.cosine_similarity(
                    repeated[affected, 8:14].float(),
                    deleted_tokens[affected, 8:14].float(),
                    dim=-1,
                )
                motif_distances.append(distances.detach().cpu().reshape(-1))
                deleted_auxiliary = model.heads(deleted_tokens)
                deleted_per_sample = compute_stage1b_motif_loss_per_sample(
                    deleted_auxiliary, batch
                )
                base_per_sample = compute_stage1b_motif_loss_per_sample(
                    output.auxiliary, batch
                )
                deletion_motif_loss += float(deleted_per_sample[affected].float().sum().item())
                deletion_base_motif_loss += float(base_per_sample[affected].float().sum().item())
                deletion_sample_count += int(affected.sum().item())

            if batch_size >= 2:
                base_auxiliary = _auxiliary_total(dict(output.losses))
                shuffle_sample_count += batch_size
                level_specs = {
                    "atom": (("atom",), "atom"),
                    "motif": (("motif",), "motif"),
                    "global": (("global",), "descriptor"),
                    "all": (HIERARCHY_LEVELS, None),
                }
                for name, (levels, task) in level_specs.items():
                    shuffled_memory = shuffle_hierarchical_memory(memory, levels=levels)
                    shuffled_tokens = model.token_model.qformer(shuffled_memory).tokens
                    shuffled_auxiliary = model.heads(shuffled_tokens)
                    shuffled_losses = compute_stage1b_losses(
                        shuffled_auxiliary, None, batch
                    )
                    if task is None:
                        shuffled_value = _auxiliary_total(shuffled_losses)
                        base_value = base_auxiliary
                    else:
                        shuffled_value = shuffled_losses[task]
                        base_value = output.losses[task]
                    shuffle_sums[name] += float(shuffled_value.float().item()) * batch_size
                    shuffle_bases[name] += float(base_value.float().item()) * batch_size

    if sample_count < 2:
        raise RuntimeError("Stage 1B evaluation requires at least two test molecules.")
    if preference_pair_count == 0:
        raise RuntimeError("Stage 1B evaluation requires held-out corrupted graph pairs.")
    if shuffle_sample_count == 0:
        raise RuntimeError("Stage 1B evaluation could not form a cross-molecule shuffle batch.")
    if deletion_sample_count == 0 or not motif_distances:
        raise RuntimeError("Stage 1B evaluation found no non-fallback motif to delete.")

    loss_sums["preference"] = preference_loss_sum
    test_losses = {
        name: loss_sums[name]
        / (preference_pair_count if name == "preference" else sample_count)
        for name in LOSS_GROUPS
    }
    gains = {
        name: 1.0 - test_losses[name] / max(float(constant_baseline[name]), 1e-12)
        for name in LOSS_GROUPS
    }
    positive = torch.cat(correct_scores)
    negative = torch.cat(corrupted_scores)
    return {
        "sample_count": sample_count,
        "preference_pair_count": preference_pair_count,
        "test_losses": test_losses,
        "constant_baseline": {name: float(constant_baseline[name]) for name in LOSS_GROUPS},
        "normalized_gains": gains,
        "normalized_composite_gain": sum(gains.values()) / len(gains),
        "permutation_max_abs_error": permutation_max_error,
        "repeat_token_max_abs_error": repeat_max_error,
        "shuffle_atom_loss_ratio": shuffle_sums["atom"] / max(shuffle_bases["atom"], 1e-12),
        "shuffle_motif_loss_ratio": shuffle_sums["motif"] / max(shuffle_bases["motif"], 1e-12),
        "shuffle_global_loss_ratio": shuffle_sums["global"] / max(shuffle_bases["global"], 1e-12),
        "shuffle_all_auxiliary_loss_ratio": shuffle_sums["all"] / max(shuffle_bases["all"], 1e-12),
        "motif_deletion_median_cosine_distance": float(torch.cat(motif_distances).median().item()),
        "motif_deletion_loss_ratio": deletion_motif_loss / max(deletion_base_motif_loss, 1e-12),
        "bond_token_median_cosine_distance": float(torch.cat(bond_distances).median().item()),
        "preference_accuracy": float((positive > negative).float().mean().item()),
        "preference_auroc": binary_auroc(positive, negative),
        "atom_cross_molecule_std": _cross_molecule_std(level_summaries["atom"]),
        "motif_cross_molecule_std": _cross_molecule_std(level_summaries["motif"]),
        "global_cross_molecule_std": _cross_molecule_std(level_summaries["global"]),
    }


def select_checkpoint_by_validation(runs: list[dict]) -> dict:
    if not runs:
        raise ValueError("At least one Stage 1B run is required for checkpoint selection.")
    return max(runs, key=lambda run: float(run["validation_composite"]))


def _environment_versions() -> dict[str, str]:
    import ogb
    import rdkit

    return {
        "python": platform.python_version(),
        "pytorch": torch.__version__,
        "rdkit": rdkit.__version__,
        "ogb": ogb.__version__,
        "cuda": str(torch.version.cuda),
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }


def _mean_std(runs: list[dict], key: str) -> dict[str, float]:
    values = [float(run["metrics"][key]) for run in runs]
    return {"mean": statistics.fmean(values), "std": statistics.pstdev(values)}


def run_stage1b_beta_validation(
    config: dict,
    *,
    output_path: str | Path,
) -> dict:
    from torch.utils.data import DataLoader

    from .stage1b_checkpoint import load_stage1b_checkpoint
    from .stage1b_dataset import Stage1BShardDataset
    from .stage1b_factory import build_stage1b_model_from_config
    from .stage1b_pretraining import Stage1BAuxiliaryHeads, Stage1BCollator

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    precision = str(config["evaluation"]["precision"])
    if precision != "float32":
        raise ValueError("Formal Stage 1B counterfactual evaluation is locked to float32.")
    data_root = Path(config["data"]["processed_root"])
    test_dataset = Stage1BShardDataset(data_root, split=config["data"]["test_split"])
    collator = Stage1BCollator(test_dataset.descriptor_mean, test_dataset.descriptor_std)
    test_loader = DataLoader(
        test_dataset,
        batch_size=int(config["training"]["per_gpu_batch_size"]),
        shuffle=False,
        collate_fn=collator,
        num_workers=0,
    )
    checkpoint_root = Path(config["checkpointing"]["output_root"])
    runs = []
    reference_baseline = None
    reference_provenance = None
    for seed_value in config["training"]["seeds"]:
        seed = int(seed_value)
        seed_root = checkpoint_root / f"seed_{seed}"
        baseline = json.loads((seed_root / "constant_baseline.json").read_text(encoding="utf-8"))
        if reference_baseline is None:
            reference_baseline = baseline
        elif baseline != reference_baseline:
            raise RuntimeError("Constant baseline differs across Stage 1B seeds.")
        token_model = build_stage1b_model_from_config(config)
        heads = Stage1BAuxiliaryHeads(hidden_dim=768)
        manifest = load_stage1b_checkpoint(
            seed_root / "best" / "manifest.json",
            fusion=token_model.fusion,
            qformer=token_model.qformer,
            heads=heads,
            expected_encoder_sha256=config["molecular_encoder"]["expected_sha256"],
        )
        provenance = {
            key: manifest[key]
            for key in (
                "encoder_sha256",
                "dataset_sha256",
                "dataset_manifest_sha256",
                "canonical_dataset_hash",
                "split_hash",
                "config_hash",
            )
        }
        if reference_provenance is None:
            reference_provenance = provenance
        elif provenance != reference_provenance:
            raise RuntimeError("Stage 1B seed checkpoints do not share data/model provenance.")
        model = Stage1BPretrainingModel(token_model=token_model, heads=heads).to(device)
        metrics = evaluate_stage1b_counterfactuals(
            model,
            test_loader,
            constant_baseline=baseline,
            device=device,
            precision=precision,
        )
        assessment = assess_stage1b_metrics(metrics, device_type=device.type)
        runs.append(
            {
                "seed": seed,
                "checkpoint_manifest": str((seed_root / "best" / "manifest.json").resolve()),
                "validation_composite": float(manifest["validation_composite"]),
                "metrics": metrics,
                "assessment": assessment,
            }
        )
        del model, token_model, heads
        if device.type == "cuda":
            torch.cuda.empty_cache()

    selected = select_checkpoint_by_validation(runs)
    aggregate_keys = (
        "normalized_composite_gain",
        "preference_accuracy",
        "preference_auroc",
        "motif_deletion_median_cosine_distance",
        "bond_token_median_cosine_distance",
        "atom_cross_molecule_std",
        "motif_cross_molecule_std",
        "global_cross_molecule_std",
    )
    report = {
        "stage": "1B-beta",
        "status": "pass" if all(run["assessment"]["pass"] for run in runs) else "fail",
        "environment": _environment_versions(),
        "evaluation_precision": precision,
        "seed_count": len(runs),
        "runs": runs,
        "test_mean_std": {key: _mean_std(runs, key) for key in aggregate_keys},
        "selection_rule": "highest validation_composite; test and benchmark metrics excluded",
        "selected_seed": selected["seed"],
        "selected_checkpoint_manifest": selected["checkpoint_manifest"],
        "provenance": reference_provenance,
    }
    destination = Path(output_path).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.tmp")
    temporary.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(destination)
    return report
