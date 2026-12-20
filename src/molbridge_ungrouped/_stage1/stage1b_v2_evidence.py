from __future__ import annotations

import dataclasses
import hashlib
import json
import bisect
from collections import OrderedDict
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import torch
from torch import Tensor

from .graph_encoder import sha256_file
from .stage1b_v2_counterfactuals import AssignedSlotEffects
from .stage1b_v2_counterfactuals import run_assigned_motif_counterfactuals
from .stage1b_v2_gate_protocol import SeedGateEvidence
from .stage1b_v2_gates import (
    bootstrap_scaffold_statistic,
    molecule_equivalence_metrics,
    summarize_assignment_validity,
)
from .stage1b_v2_model import Stage1BV2Memory
from .stage1b_v2_model import Stage1BV2GraphTokenModel
from .stage1b_v2_motif_relations import PackedMotifRelations
from .stage1b_v2_pretraining import (
    Stage1BV2PretrainingModel,
    compute_stage1b_v2_molecule_losses,
    compute_stage1b_v2_molecule_losses_per_sample,
)
from .stage1b_v2_supervision import PackedSlotAssignment
from .stage1b_v2_supervision import Stage1BV2AuxiliaryHeads
from .stage1b_v2_training import (
    V2_LOSS_GROUPS,
    normalized_v2_validation_composite,
)
from .stage1b_v2_checkpoint import load_stage1b_v2_checkpoint
from .stage1b_v2_factory import build_stage1b_v2_model_from_config
from .zinc250k_preprocess import load_stage1b_shard


HIERARCHY_LEVELS = ("atom", "motif", "global")


@dataclass(frozen=True)
class SeedGateEvidenceArtifact:
    tensor_path: Path
    manifest_path: Path
    manifest: dict[str, Any]


@dataclass(frozen=True)
class Stage1BV2StructuralEvidence:
    dataset_role: str
    molecule_scaffold_ids: tuple[str, ...]
    deletion_effects: AssignedSlotEffects
    deletion_scaffold_ids: tuple[str, ...]
    assignment_summary: dict[str, Any]
    structural_metrics: dict[str, Any]
    same_process_bitwise_equal: bool
    token_content_sha256: str
    molecule_diagnostics: tuple[dict[str, Any], ...]


@dataclass(frozen=True)
class Stage1BV2ModelEquivalence:
    comparison_name: str
    relative_frobenius: Tensor
    absolute_frobenius: Tensor
    absolute_max: Tensor
    whole_tensor_cosine_distance: Tensor
    slot_cosine_distance: Tensor
    global_absolute_max: float


class SealedStage1BShardDataset:
    """Read tensor-only sealed shards without exposing them to training APIs."""

    def __init__(self, root: str | Path, *, cache_size: int = 1):
        self.root = Path(root).expanduser().resolve()
        self.manifest = json.loads(
            (self.root / "manifest.json").read_text(encoding="utf-8")
        )
        if self.manifest.get("dataset_role") != "sealed_confirmatory_only":
            raise ValueError("dataset is not the sealed confirmatory pool")
        if self.manifest.get("schema_version") != 2 or self.manifest.get(
            "execution_version"
        ) != "stage1b_v2_static_batched_v1":
            raise ValueError("sealed dataset lacks optimized static execution fields")
        if self.manifest.get("status") != "materialized_unscored":
            raise RuntimeError("sealed dataset has already changed evaluation state")
        if self.manifest.get("training_access_prohibited") is not True or (
            self.manifest.get("calibration_access_prohibited") is not True
        ):
            raise ValueError("sealed dataset access prohibitions are missing")
        if cache_size <= 0:
            raise ValueError("sealed shard cache size must be positive")
        self.shard_paths = tuple(
            self.root / name for name in self.manifest["shards"]
        )
        self.shard_lengths = tuple(
            int(value) for value in self.manifest["shard_record_counts"]
        )
        if len(self.shard_paths) != len(self.shard_lengths):
            raise ValueError("sealed shard paths and record counts differ")
        self.cumulative = []
        total = 0
        for length in self.shard_lengths:
            total += length
            self.cumulative.append(total)
        if total != int(self.manifest["selected_count"]):
            raise ValueError("sealed shard count differs from selection manifest")
        self.cache_size = cache_size
        self._cache: OrderedDict[int, list[dict]] = OrderedDict()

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


def load_stage1b_v2_evaluation_model(
    config: Mapping[str, Any],
    *,
    seed: int,
    device: torch.device,
) -> tuple[Stage1BV2PretrainingModel, dict[str, Any], Path]:
    registered = tuple(int(value) for value in config["training"]["seeds"])
    if seed not in registered:
        raise ValueError(f"evaluation seed is not preregistered: {seed}")
    token_model = build_stage1b_v2_model_from_config(config)
    heads = Stage1BV2AuxiliaryHeads(hidden_dim=768, teacher_dim=600)
    manifest_path = (
        Path(config["checkpointing"]["output_root"])
        / f"seed_{seed}"
        / "best"
        / "manifest.json"
    ).expanduser().resolve()
    manifest = load_stage1b_v2_checkpoint(
        manifest_path,
        fusion=token_model.fusion,
        bridge=token_model.bridge,
        heads=heads,
        expected_encoder_sha256=config["molecular_encoder"]["expected_sha256"],
    )
    if int(manifest.get("seed", -1)) != seed:
        raise ValueError("checkpoint manifest seed mismatch")
    model = Stage1BV2PretrainingModel(
        token_model=token_model,
        heads=heads,
        target_window_size=int(config["motif"]["target_window_size"]),
        slot_contrastive_temperature=float(
            config["motif"]["slot_contrastive_temperature"]
        ),
    ).to(device)
    model.eval()
    return model, manifest, manifest_path


def _equivalence_mapping(evidence: SeedGateEvidence) -> dict[str, Tensor]:
    values = evidence.equivalence_relative_frobenius
    if isinstance(values, Tensor):
        return {"primary": values}
    return {str(name): tensor for name, tensor in values.items()}


def save_seed_gate_evidence(
    output_dir: str | Path,
    evidence: SeedGateEvidence,
    *,
    provenance: Mapping[str, Any],
) -> SeedGateEvidenceArtifact:
    """Persist one seed's evidence as strict tensor data plus a JSON manifest."""

    output = Path(output_dir).expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"seed gate evidence already exists: {output}")
    temporary = output.with_name(f".{output.name}.tmp")
    if temporary.exists():
        raise FileExistsError(f"stale seed gate evidence path exists: {temporary}")
    temporary.mkdir(parents=True)
    comparisons = _equivalence_mapping(evidence)
    if not comparisons:
        raise ValueError("seed gate evidence has no equivalence comparisons")
    tensor_payload = {
        **{
            f"equivalence.{name}": values.detach().cpu()
            for name, values in comparisons.items()
        },
        **{
            f"deletion.{field.name}": getattr(evidence.deletion_effects, field.name)
            .detach()
            .cpu()
            for field in dataclasses.fields(AssignedSlotEffects)
        },
    }
    tensor_path = temporary / "evidence.pt"
    torch.save(tensor_payload, tensor_path)
    manifest = {
        "schema_version": 1,
        "stage": "route_b_stage1b_v2_seed_gate_evidence",
        "seed": int(evidence.seed),
        "dataset_role": evidence.dataset_role,
        "molecule_scaffold_ids": list(evidence.molecule_scaffold_ids),
        "deletion_scaffold_ids": list(evidence.deletion_scaffold_ids),
        "equivalence_comparisons": sorted(comparisons),
        "assignment_summary": evidence.assignment_summary,
        "structural_metrics": evidence.structural_metrics,
        "same_process_bitwise_equal": bool(evidence.same_process_bitwise_equal),
        "cold_start_hashes": list(evidence.cold_start_hashes),
        "molecule_diagnostics": list(evidence.molecule_diagnostics),
        "tensor_filename": tensor_path.name,
        "tensor_sha256": sha256_file(tensor_path),
        "tensor_keys": sorted(tensor_payload),
        "provenance": dict(provenance),
    }
    manifest_path = temporary / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            manifest,
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )
    temporary.replace(output)
    return SeedGateEvidenceArtifact(
        tensor_path=output / tensor_path.name,
        manifest_path=output / manifest_path.name,
        manifest=manifest,
    )


def load_seed_gate_evidence(
    manifest_path: str | Path,
    *,
    expected_role: str,
    expected_seed: int,
) -> tuple[SeedGateEvidence, dict[str, Any]]:
    path = Path(manifest_path).expanduser().resolve()
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("stage") != "route_b_stage1b_v2_seed_gate_evidence":
        raise ValueError("manifest is not Stage 1B-v2 seed gate evidence")
    if manifest.get("dataset_role") != expected_role:
        raise ValueError("seed gate evidence role mismatch")
    if int(manifest.get("seed", -1)) != expected_seed:
        raise ValueError("seed gate evidence seed mismatch")
    tensor_path = path.parent / str(manifest["tensor_filename"])
    if sha256_file(tensor_path) != manifest.get("tensor_sha256"):
        raise ValueError("seed gate evidence tensor SHA256 mismatch")
    payload = torch.load(tensor_path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or sorted(payload) != manifest.get("tensor_keys"):
        raise ValueError("seed gate evidence tensor key registry mismatch")
    comparisons = {
        name: payload[f"equivalence.{name}"]
        for name in manifest["equivalence_comparisons"]
    }
    effects = AssignedSlotEffects(
        **{
            field.name: payload[f"deletion.{field.name}"]
            for field in dataclasses.fields(AssignedSlotEffects)
        }
    )
    evidence = SeedGateEvidence(
        seed=expected_seed,
        dataset_role=expected_role,
        molecule_scaffold_ids=tuple(manifest["molecule_scaffold_ids"]),
        equivalence_relative_frobenius=comparisons,
        deletion_effects=effects,
        deletion_scaffold_ids=tuple(manifest["deletion_scaffold_ids"]),
        assignment_summary=dict(manifest["assignment_summary"]),
        structural_metrics=dict(manifest["structural_metrics"]),
        same_process_bitwise_equal=bool(manifest["same_process_bitwise_equal"]),
        cold_start_hashes=tuple(manifest["cold_start_hashes"]),
        molecule_diagnostics=tuple(manifest.get("molecule_diagnostics", [])),
    )
    return evidence, manifest


def _cycle_order(batch_size: int) -> list[int]:
    if batch_size < 2:
        raise ValueError("cross-molecule shuffling requires at least two molecules")
    return [*range(1, batch_size), 0]


def _packed_segments(values: Tensor, ptr: Tensor) -> list[Tensor]:
    return [
        values[int(ptr[index].item()) : int(ptr[index + 1].item())]
        for index in range(int(ptr.shape[0] - 1))
    ]


def _ptr_from_lengths(lengths: list[int], reference: Tensor) -> Tensor:
    values = [0]
    for length in lengths:
        values.append(values[-1] + length)
    return torch.tensor(values, dtype=torch.long, device=reference.device)


def _cycle_packed(values: Tensor, ptr: Tensor, order: list[int]) -> tuple[Tensor, Tensor]:
    segments = _packed_segments(values, ptr)
    cycled = [segments[index] for index in order]
    return torch.cat(cycled, dim=0), _ptr_from_lengths(
        [int(segment.shape[0]) for segment in cycled], ptr
    )


def _cycle_motif_relations(
    relations: PackedMotifRelations,
    order: list[int],
) -> PackedMotifRelations:
    relation_indices = []
    relation_attributes = []
    diversity_orders = []
    motif_lengths = []
    diversity_lengths = []
    new_offset = 0
    left, right = relations.relation_index
    for donor_index in order:
        motif_start = int(relations.motif_ptr[donor_index].item())
        motif_stop = int(relations.motif_ptr[donor_index + 1].item())
        keep = (
            (left >= motif_start)
            & (left < motif_stop)
            & (right >= motif_start)
            & (right < motif_stop)
        )
        relation_indices.append(
            relations.relation_index[:, keep] - motif_start + new_offset
        )
        relation_attributes.append(relations.relation_attr[keep])
        diversity_start = int(relations.diversity_ptr[donor_index].item())
        diversity_stop = int(relations.diversity_ptr[donor_index + 1].item())
        diversity_orders.append(
            relations.diversity_order[diversity_start:diversity_stop]
            - motif_start
            + new_offset
        )
        motif_length = motif_stop - motif_start
        motif_lengths.append(motif_length)
        diversity_lengths.append(diversity_stop - diversity_start)
        new_offset += motif_length
    return PackedMotifRelations(
        relation_index=torch.cat(relation_indices, dim=1),
        relation_attr=torch.cat(relation_attributes, dim=0),
        motif_ptr=_ptr_from_lengths(motif_lengths, relations.motif_ptr),
        diversity_order=torch.cat(diversity_orders, dim=0),
        diversity_ptr=_ptr_from_lengths(
            diversity_lengths, relations.diversity_ptr
        ),
        # Labels and result order remain that of the receiving molecules.
        molecule_ids=relations.molecule_ids,
    )


def shuffle_stage1b_v2_memory(
    memory: Stage1BV2Memory,
    relations: PackedMotifRelations,
    *,
    levels: Iterable[str],
) -> tuple[Stage1BV2Memory, PackedMotifRelations]:
    """Cycle complete donor molecule memories while retaining receiver labels."""

    requested = frozenset(levels)
    unknown = requested - set(HIERARCHY_LEVELS)
    if unknown:
        raise ValueError(f"unknown hierarchy levels: {sorted(unknown)}")
    if not requested:
        raise ValueError("at least one hierarchy level must be shuffled")
    batch_size = len(memory.molecule_ids)
    if relations.molecule_ids != memory.molecule_ids:
        raise ValueError("memory and motif relation molecule order differs")
    order = _cycle_order(batch_size)
    changes = {}
    shuffled_relations = relations
    if "atom" in requested:
        changes["atom_memory"], changes["atom_ptr"] = _cycle_packed(
            memory.atom_memory, memory.atom_ptr, order
        )
    if "motif" in requested:
        changes["motif_memory"], changes["motif_ptr"] = _cycle_packed(
            memory.motif_memory, memory.motif_ptr, order
        )
        changes["motif_teacher"], teacher_ptr = _cycle_packed(
            memory.motif_teacher, memory.motif_ptr, order
        )
        if not torch.equal(teacher_ptr, changes["motif_ptr"]):
            raise RuntimeError("motif memory and teacher boundaries diverged")
        shuffled_relations = _cycle_motif_relations(relations, order)
        if not torch.equal(shuffled_relations.motif_ptr, changes["motif_ptr"]):
            raise RuntimeError("motif memory and relation boundaries diverged")
    if "global" in requested:
        changes["global_memory"] = memory.global_memory[order]
    return dataclasses.replace(memory, **changes), shuffled_relations


def _record_batches(records, batch_size: int):
    if batch_size < 2:
        raise ValueError("formal evidence batches require at least two molecules")
    record_count = len(records)
    if record_count < 2:
        raise ValueError("formal evidence requires at least two molecules")
    start = 0
    while start < record_count:
        remaining = record_count - start
        size = min(batch_size, remaining)
        # Keep the final molecule with the preceding batch so every shuffle and
        # positive control has a donor without duplicating any observation.
        if remaining == batch_size + 1:
            size = remaining
        stop = start + size
        yield [records[index] for index in range(start, stop)]
        start = stop


class _AssignmentAccumulator:
    def __init__(self):
        self.objectness = []
        self.target_indices = []
        self.target_slots = []
        self.best_costs = []
        self.second_costs = []
        self.margins = []
        self.target_counts = []
        self.source_masks = []
        self.motif_sizes = []
        self.motif_offset = 0

    def add(self, output, hierarchy) -> None:
        assignment = output.assignment
        self.objectness.append(
            output.auxiliary["slot_objectness_logits"].detach().cpu()
        )
        self.target_indices.append(
            assignment.target_motif_index.detach().cpu() + self.motif_offset
        )
        self.target_slots.append(assignment.target_to_slot.detach().cpu())
        self.best_costs.append(assignment.best_cost.detach().cpu())
        self.second_costs.append(assignment.second_best_cost.detach().cpu())
        self.margins.append(assignment.normalized_margin.detach().cpu())
        self.target_counts.extend(
            (assignment.target_ptr[1:] - assignment.target_ptr[:-1])
            .detach()
            .cpu()
            .tolist()
        )
        self.source_masks.append(hierarchy.motif_source_mask.detach().cpu())
        self.motif_sizes.append(
            (hierarchy.motif_atom_ptr[1:] - hierarchy.motif_atom_ptr[:-1])
            .detach()
            .cpu()
        )
        self.motif_offset += int(hierarchy.motif_ptr[-1].item())

    def summarize(self, config: Mapping[str, Any]) -> dict[str, Any]:
        target_ptr = _ptr_from_lengths(
            [int(value) for value in self.target_counts], torch.tensor([0])
        )
        assignment = PackedSlotAssignment(
            target_motif_index=torch.cat(self.target_indices),
            target_ptr=target_ptr,
            target_to_slot=torch.cat(self.target_slots),
            best_cost=torch.cat(self.best_costs),
            second_best_cost=torch.cat(self.second_costs),
            normalized_margin=torch.cat(self.margins),
        )
        return summarize_assignment_validity(
            torch.cat(self.objectness, dim=0),
            assignment,
            motif_source_mask=torch.cat(self.source_masks),
            motif_sizes=torch.cat(self.motif_sizes),
            objectness_threshold=float(config["objectness_threshold"]),
            margin_threshold=float(config["normalized_margin_threshold"]),
            minimum_coverage=float(config["minimum_coverage"]),
            minimum_stratum_coverage=float(config["minimum_stratum_coverage"]),
            minimum_stratum_samples=int(config["minimum_stratum_samples"]),
        )


def _concatenate_effects(effects: list[AssignedSlotEffects]) -> AssignedSlotEffects:
    if not effects:
        raise RuntimeError("formal evidence contains no eligible motif counterfactual")
    return AssignedSlotEffects(
        **{
            field.name: torch.cat(
                [getattr(effect, field.name).detach().cpu() for effect in effects]
            )
            for field in dataclasses.fields(AssignedSlotEffects)
        }
    )


def _binary_auroc(positive_scores: Tensor, negative_scores: Tensor) -> float:
    positive = positive_scores.detach().float().reshape(-1).cpu()
    negative = negative_scores.detach().float().reshape(-1).cpu()
    if positive.numel() == 0 or negative.numel() == 0:
        raise ValueError("AUROC requires positive and negative scores")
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
        stop = start + 1
        while stop < sorted_scores.numel() and sorted_scores[stop] == sorted_scores[start]:
            stop += 1
        ranks[order[start:stop]] = (start + 1 + stop) / 2.0
        start = stop
    positive_count = positive.numel()
    negative_count = negative.numel()
    statistic = ranks[labels].sum() - positive_count * (positive_count + 1) / 2
    return float((statistic / (positive_count * negative_count)).item())


def _cross_molecule_std(values: list[Tensor]) -> float:
    stacked = torch.cat(values, dim=0).float()
    if stacked.shape[0] < 2:
        raise ValueError("cross-molecule variance requires two molecules")
    return float(stacked.std(dim=0, correction=0).mean().item())


def _update_token_digest(digest, molecule_ids: tuple[str, ...], tokens: Tensor) -> None:
    cpu = tokens.detach().cpu().contiguous()
    metadata = json.dumps(
        {
            "molecule_ids": list(molecule_ids),
            "dtype": str(cpu.dtype),
            "shape": list(cpu.shape),
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    digest.update(metadata)
    digest.update(b"\0")
    digest.update(cpu.view(torch.uint8).numpy().tobytes())


@torch.no_grad()
def collect_stage1b_v2_structural_evidence(
    model: Stage1BV2PretrainingModel,
    records,
    *,
    collator,
    dataset_role: str,
    constant_baseline: Mapping[str, float],
    device: torch.device,
    batch_size: int,
    assignment_config: Mapping[str, Any],
    counterfactual_variant_batch_size: int = 64,
    statistics_config: Mapping[str, Any] | None = None,
) -> Stage1BV2StructuralEvidence:
    """Collect graph-use evidence without fitting any threshold."""

    if dataset_role not in {
        "development_calibration_only",
        "sealed_confirmatory_only",
    }:
        raise ValueError("unsupported formal evidence dataset role")
    if set(constant_baseline) != set(V2_LOSS_GROUPS):
        raise ValueError("formal evidence requires all Stage 1B-v2 baselines")
    model.to(device).eval()
    assignment_accumulator = _AssignmentAccumulator()
    all_effects = []
    deletion_scaffolds = []
    molecule_scaffolds = []
    molecule_diagnostics = []
    level_summaries = {level: [] for level in HIERARCHY_LEVELS}
    loss_sums = {name: 0.0 for name in V2_LOSS_GROUPS}
    loss_denominators = {name: 0 for name in V2_LOSS_GROUPS}
    shuffle_sums = {level: 0.0 for level in (*HIERARCHY_LEVELS, "all")}
    shuffle_bases = {level: 0.0 for level in (*HIERARCHY_LEVELS, "all")}
    shuffle_pairs = {
        level: {"base": [], "shuffled": []}
        for level in (*HIERARCHY_LEVELS, "all")
    }
    preference_correct = []
    preference_corrupted = []
    same_process_equal = True
    token_digest = hashlib.sha256()
    deletion_eligible_molecules = 0
    sample_count = 0

    for record_batch in _record_batches(records, batch_size):
        batch = collator(record_batch)
        batch.to(device)
        output = model(batch)
        batch_count = len(record_batch)
        sample_count += batch_count
        scaffolds = [str(record["scaffold"]) for record in record_batch]
        molecule_scaffolds.extend(scaffolds)
        for record in record_batch:
            source_masks = record["motif_source_mask"].detach().cpu().tolist()
            categories = []
            if any(int(mask) & 1 for mask in source_masks):
                categories.append("brics")
            if any(int(mask) & 2 for mask in source_masks):
                categories.append("ring_system")
            if any(int(mask) & 4 for mask in source_masks):
                categories.append("heteroatom_neighborhood")
            molecule_diagnostics.append(
                {
                    "molecule_id": str(record["molecule_id"]),
                    "atom_count": int(record["x"].shape[0]),
                    "motif_count": int(record["motif_source_mask"].shape[0]),
                    "structure_categories": categories,
                }
            )
        assignment_accumulator.add(output, batch.hierarchy)
        _update_token_digest(
            token_digest, output.token_output.molecule_ids, output.token_output.tokens
        )

        for name in V2_LOSS_GROUPS:
            denominator = (
                int(batch.corruption_indices.numel())
                if name == "graph_preference"
                else batch_count
            )
            loss_sums[name] += float(output.losses[name].float().item()) * denominator
            loss_denominators[name] += denominator

        tokens = output.token_output.tokens
        level_summaries["atom"].append(tokens[:, :8].mean(dim=1).cpu())
        level_summaries["motif"].append(tokens[:, 8:14].mean(dim=1).cpu())
        level_summaries["global"].append(tokens[:, 14:16].mean(dim=1).cpu())
        if output.corrupted_auxiliary is not None and batch.corruption_indices.numel():
            preference_correct.append(
                output.auxiliary["preference_score"][batch.corruption_indices]
                .detach()
                .cpu()
            )
            preference_corrupted.append(
                output.corrupted_auxiliary["preference_score"].detach().cpu()
            )

        encoded = model.token_model.encode_graph(batch.hierarchy)
        memory = model.token_model.fusion(encoded, batch.hierarchy)
        relations = batch.relations
        repeated = model.token_model.bridge(memory, relations)
        same_process_equal &= torch.equal(tokens, repeated.tokens)
        base_molecule_losses = compute_stage1b_v2_molecule_losses(
            output.auxiliary, batch
        )
        base_per_sample = compute_stage1b_v2_molecule_losses_per_sample(
            output.auxiliary, batch
        )
        shuffle_specs = {
            "atom": (("atom",), "atom"),
            "motif": (("motif",), "motif_aggregate"),
            "global": (("global",), "descriptor"),
            "all": (HIERARCHY_LEVELS, "weighted_total"),
        }
        for name, (levels, task) in shuffle_specs.items():
            shuffled_memory, shuffled_relations = shuffle_stage1b_v2_memory(
                memory, relations, levels=levels
            )
            shuffled = model.token_model.bridge(
                shuffled_memory, shuffled_relations
            )
            shuffled_auxiliary = model.heads(
                shuffled.local_tokens,
                shuffled.tokens,
                shuffled.explicit_motif_memory,
            )
            shuffled_losses = compute_stage1b_v2_molecule_losses(
                shuffled_auxiliary, batch
            )
            shuffled_per_sample = compute_stage1b_v2_molecule_losses_per_sample(
                shuffled_auxiliary, batch
            )
            shuffle_sums[name] += float(shuffled_losses[task].item()) * batch_count
            shuffle_bases[name] += float(base_molecule_losses[task].item()) * batch_count
            shuffle_pairs[name]["base"].append(
                base_per_sample[task].detach().cpu()
            )
            shuffle_pairs[name]["shuffled"].append(
                shuffled_per_sample[task].detach().cpu()
            )

        try:
            counterfactual = run_assigned_motif_counterfactuals(
                model.token_model,
                batch.hierarchy,
                batch.relations,
                output.assignment,
                variant_batch_size=counterfactual_variant_batch_size,
            )
        except RuntimeError as error:
            if "no eligible motif counterfactuals" not in str(error):
                raise
        else:
            all_effects.append(counterfactual.effects)
            counts = (
                counterfactual.assignment.target_ptr[1:]
                - counterfactual.assignment.target_ptr[:-1]
            ).detach().cpu().tolist()
            deletion_eligible_molecules += sum(int(count > 0) for count in counts)
            for scaffold, count in zip(scaffolds, counts):
                deletion_scaffolds.extend([scaffold] * int(count))

    if not preference_correct:
        raise RuntimeError("formal evidence contains no held-out corruption pairs")
    test_losses = {
        name: loss_sums[name] / max(loss_denominators[name], 1)
        for name in V2_LOSS_GROUPS
    }
    composite, gains = normalized_v2_validation_composite(
        test_losses, constant_baseline
    )
    correct_scores = torch.cat(preference_correct)
    corrupted_scores = torch.cat(preference_corrupted)
    statistical = dict(
        statistics_config
        or {
            "bootstrap_draws": 200,
            "bootstrap_seed": 20260715,
            "confidence_level": 0.95,
            "relative_error_epsilon": 1e-12,
        }
    )
    shuffle_paired = {}
    for name, pairs in shuffle_pairs.items():
        base_values = torch.cat(pairs["base"]).double()
        shuffled_values = torch.cat(pairs["shuffled"]).double()
        difference = shuffled_values - base_values
        epsilon = float(statistical["relative_error_epsilon"])
        log_ratio = torch.log(
            (shuffled_values + epsilon) / (base_values + epsilon)
        )
        bootstrap_arguments = {
            "draws": int(statistical["bootstrap_draws"]),
            "seed": int(statistical["bootstrap_seed"]),
            "confidence_level": float(statistical["confidence_level"]),
            "statistic": "mean",
        }
        shuffle_paired[name] = {
            "sample_count": int(base_values.numel()),
            "raw_ratio": float(
                shuffled_values.sum().item()
                / max(base_values.sum().item(), epsilon)
            ),
            "base_median": float(base_values.median().item()),
            "base_minimum": float(base_values.min().item()),
            "paired_absolute_difference": bootstrap_scaffold_statistic(
                difference,
                molecule_scaffolds,
                **bootstrap_arguments,
            ),
            "paired_log_ratio": bootstrap_scaffold_statistic(
                log_ratio,
                molecule_scaffolds,
                **bootstrap_arguments,
            ),
        }
    structural_metrics = {
        "sample_count": sample_count,
        "preference_pair_count": int(correct_scores.numel()),
        "test_losses": test_losses,
        "constant_baseline": {
            name: float(constant_baseline[name]) for name in V2_LOSS_GROUPS
        },
        "normalized_gains": gains,
        "normalized_composite_gain": composite,
        "all_tasks_beat_baseline": all(
            test_losses[name] < float(constant_baseline[name])
            for name in V2_LOSS_GROUPS
        ),
        "shuffle_atom_loss_ratio": shuffle_sums["atom"]
        / max(shuffle_bases["atom"], 1e-12),
        "shuffle_motif_loss_ratio": shuffle_sums["motif"]
        / max(shuffle_bases["motif"], 1e-12),
        "shuffle_global_loss_ratio": shuffle_sums["global"]
        / max(shuffle_bases["global"], 1e-12),
        "shuffle_all_auxiliary_loss_ratio": shuffle_sums["all"]
        / max(shuffle_bases["all"], 1e-12),
        "preference_accuracy": float(
            (correct_scores > corrupted_scores).float().mean().item()
        ),
        "preference_auroc": _binary_auroc(correct_scores, corrupted_scores),
        "atom_cross_molecule_std": _cross_molecule_std(level_summaries["atom"]),
        "motif_cross_molecule_std": _cross_molecule_std(level_summaries["motif"]),
        "global_cross_molecule_std": _cross_molecule_std(level_summaries["global"]),
        "deletion_eligible_molecule_fraction": deletion_eligible_molecules
        / sample_count,
        "shuffle_paired_statistics": shuffle_paired,
    }
    return Stage1BV2StructuralEvidence(
        dataset_role=dataset_role,
        molecule_scaffold_ids=tuple(molecule_scaffolds),
        deletion_effects=_concatenate_effects(all_effects),
        deletion_scaffold_ids=tuple(deletion_scaffolds),
        assignment_summary=assignment_accumulator.summarize(assignment_config),
        structural_metrics=structural_metrics,
        same_process_bitwise_equal=same_process_equal,
        token_content_sha256=token_digest.hexdigest(),
        molecule_diagnostics=tuple(molecule_diagnostics),
    )


@torch.no_grad()
def collect_stage1b_v2_model_equivalence(
    *,
    reference_model: Stage1BV2GraphTokenModel,
    candidate_model: Stage1BV2GraphTokenModel,
    records,
    collator,
    reference_device: torch.device,
    candidate_device: torch.device,
    batch_size: int,
    comparison_name: str,
    epsilon: float = 1e-12,
) -> Stage1BV2ModelEquivalence:
    """Compare two fixed inference paths with one statistic per molecule."""

    if not comparison_name:
        raise ValueError("equivalence comparison requires a name")
    if reference_model is candidate_model and reference_device != candidate_device:
        raise ValueError("cross-device equivalence requires distinct model instances")
    reference_model.to(reference_device).eval()
    candidate_model.to(candidate_device).eval()
    pieces = []
    global_max = 0.0
    for record_batch in _record_batches(records, batch_size):
        reference_batch = collator(record_batch)
        candidate_batch = collator(record_batch)
        reference_batch.to(reference_device)
        candidate_batch.to(candidate_device)
        reference = reference_model(
            reference_batch.hierarchy, reference_batch.relations
        ).tokens.detach().cpu()
        candidate = candidate_model(
            candidate_batch.hierarchy, candidate_batch.relations
        ).tokens.detach().cpu()
        metrics = molecule_equivalence_metrics(
            reference, candidate, epsilon=epsilon
        )
        pieces.append(metrics)
        global_max = max(global_max, metrics.global_absolute_max)
    return Stage1BV2ModelEquivalence(
        comparison_name=comparison_name,
        relative_frobenius=torch.cat(
            [piece.relative_frobenius for piece in pieces]
        ),
        absolute_frobenius=torch.cat(
            [piece.absolute_frobenius for piece in pieces]
        ),
        absolute_max=torch.cat([piece.absolute_max for piece in pieces]),
        whole_tensor_cosine_distance=torch.cat(
            [piece.whole_tensor_cosine_distance for piece in pieces]
        ),
        slot_cosine_distance=torch.cat(
            [piece.slot_cosine_distance for piece in pieces], dim=0
        ),
        global_absolute_max=global_max,
    )


@torch.no_grad()
def collect_stage1b_v2_batch_single_equivalence(
    *,
    model: Stage1BV2GraphTokenModel,
    records,
    collator,
    device: torch.device,
    batch_size: int,
    epsilon: float = 1e-12,
) -> Stage1BV2ModelEquivalence:
    """Compare packed inference with single-molecule inference.

    Single-molecule output is the fixed reference direction.  Each returned
    value summarizes one complete `[16,H]` tensor, never individual elements.
    """

    model.to(device).eval()
    pieces = []
    global_max = 0.0
    for record_batch in _record_batches(records, batch_size):
        packed_batch = collator(record_batch)
        packed_batch.to(device)
        packed_output = model(
            packed_batch.hierarchy, packed_batch.relations
        ).tokens.detach().cpu()
        single_outputs = []
        for record in record_batch:
            single_batch = collator([record])
            single_batch.to(device)
            single_outputs.append(
                model(single_batch.hierarchy, single_batch.relations)
                .tokens[0]
                .detach()
                .cpu()
            )
        single_reference = torch.stack(single_outputs)
        metrics = molecule_equivalence_metrics(
            single_reference, packed_output, epsilon=epsilon
        )
        pieces.append(metrics)
        global_max = max(global_max, metrics.global_absolute_max)
    return Stage1BV2ModelEquivalence(
        comparison_name="batch_single",
        relative_frobenius=torch.cat(
            [piece.relative_frobenius for piece in pieces]
        ),
        absolute_frobenius=torch.cat(
            [piece.absolute_frobenius for piece in pieces]
        ),
        absolute_max=torch.cat([piece.absolute_max for piece in pieces]),
        whole_tensor_cosine_distance=torch.cat(
            [piece.whole_tensor_cosine_distance for piece in pieces]
        ),
        slot_cosine_distance=torch.cat(
            [piece.slot_cosine_distance for piece in pieces], dim=0
        ),
        global_absolute_max=global_max,
    )


@torch.no_grad()
def collect_stage1b_v2_token_hash(
    model: Stage1BV2GraphTokenModel,
    records,
    *,
    collator,
    device: torch.device,
    batch_size: int,
) -> str:
    """Stream a deterministic full-dataset token hash in fixed batch order."""

    model.to(device).eval()
    digest = hashlib.sha256()
    for record_batch in _record_batches(records, batch_size):
        batch = collator(record_batch)
        batch.to(device)
        output = model(batch.hierarchy, batch.relations)
        _update_token_digest(digest, output.molecule_ids, output.tokens)
    return digest.hexdigest()


def build_seed_gate_evidence(
    *,
    seed: int,
    structural: Stage1BV2StructuralEvidence,
    equivalence: Mapping[str, Stage1BV2ModelEquivalence],
    cold_start_hashes: tuple[str, str],
) -> SeedGateEvidence:
    if not equivalence:
        raise ValueError("seed gate evidence requires equivalence comparisons")
    molecule_count = len(structural.molecule_scaffold_ids)
    comparison_values = {}
    equivalence_diagnostics = {}
    for name, result in equivalence.items():
        if result.comparison_name != name:
            raise ValueError("equivalence key and comparison name disagree")
        if int(result.relative_frobenius.numel()) != molecule_count:
            raise ValueError("equivalence comparison molecule count differs")
        comparison_values[name] = result.relative_frobenius.detach().cpu()
        equivalence_diagnostics[name] = {
            "global_elementwise_absolute_max_diagnostic_only": float(
                result.global_absolute_max
            ),
            "absolute_frobenius_median": float(
                result.absolute_frobenius.detach().cpu().median().item()
            ),
            "per_molecule_absolute_max_p99": float(
                torch.quantile(
                    result.absolute_max.detach().cpu().double(),
                    0.99,
                    interpolation="linear",
                ).item()
            ),
            "whole_tensor_cosine_distance_p99": float(
                torch.quantile(
                    result.whole_tensor_cosine_distance.detach().cpu().double(),
                    0.99,
                    interpolation="linear",
                ).item()
            ),
            "slot_cosine_distance_p99": float(
                torch.quantile(
                    result.slot_cosine_distance.detach().cpu().double().flatten(),
                    0.99,
                    interpolation="linear",
                ).item()
            ),
            "global_max_used_for_pass_fail": False,
        }
    if len(cold_start_hashes) != 2 or any(
        value != structural.token_content_sha256 for value in cold_start_hashes
    ):
        raise ValueError(
            "independent cold-start hashes must both match structural evidence"
        )
    structural_metrics = dict(structural.structural_metrics)
    structural_metrics["equivalence_diagnostics"] = equivalence_diagnostics
    return SeedGateEvidence(
        seed=seed,
        dataset_role=structural.dataset_role,
        molecule_scaffold_ids=structural.molecule_scaffold_ids,
        equivalence_relative_frobenius=comparison_values,
        deletion_effects=structural.deletion_effects,
        deletion_scaffold_ids=structural.deletion_scaffold_ids,
        assignment_summary=structural.assignment_summary,
        structural_metrics=structural_metrics,
        same_process_bitwise_equal=structural.same_process_bitwise_equal,
        cold_start_hashes=cold_start_hashes,
        molecule_diagnostics=structural.molecule_diagnostics,
    )
