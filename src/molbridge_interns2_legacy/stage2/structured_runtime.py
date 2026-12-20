"""Schema-6 datasets, schedules, adapters, and checkpoint factories."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

from torch import Tensor
from torch.utils.data import Dataset

from .adapter import MolecularAdapter, build_structured_molecular_adapter
from .checkpoint import Stage2CheckpointManager
from .ddp_checkpoint import DistributedStage2CheckpointManager
from .ddp_training import PlannedSample, Stage2TrainingSample, render_task_question
from .hashing import is_sha256
from .optimization import Stage2LRSchedule
from .schemas import STRUCTURED_FACTS_EXECUTION_VERSION, STRUCTURED_FACTS_SCHEMA_VERSION
from .structured_cache import load_structured_token_cache
from .structured_facts import (
    MIXER_PARAMETER_COUNTS,
    PROXY_TOTAL_OPTIMIZER_STEPS,
    PROXY_WARMUP_STEPS,
    TOTAL_OPTIMIZER_STEPS,
    WARMUP_STEPS,
)
from .structured_task_artifacts import (
    load_structured_development_tasks,
    load_structured_proxy_task_epoch,
    load_structured_proxy_validation_tasks,
    load_structured_task_epoch,
)
from .templates import (
    load_structured_facts_evaluation_templates,
    load_structured_facts_train_templates,
)
from .token_cache import load_token_cache_shard


def build_structured_facts_schedule(*, proxy: bool) -> Stage2LRSchedule:
    total = PROXY_TOTAL_OPTIMIZER_STEPS if proxy else TOTAL_OPTIMIZER_STEPS
    expected_warmup = PROXY_WARMUP_STEPS if proxy else WARMUP_STEPS
    schedule = Stage2LRSchedule(total_optimizer_steps=total)
    if schedule.warmup_steps != expected_warmup:
        raise RuntimeError("structured-facts warmup schedule drifted")
    return schedule


def build_structured_adapter_for_depth(
    mixer_depth: int,
    *,
    output_dim: int = 5_120,
    seed: int = 42,
    dropout: float = 0.1,
) -> MolecularAdapter:
    if mixer_depth not in MIXER_PARAMETER_COUNTS:
        raise ValueError("structured adapter mixer depth is not registered")
    adapter = build_structured_molecular_adapter(
        output_dim=output_dim,
        mixer_depth=mixer_depth,
        seed=seed,
        dropout=dropout,
    )
    if output_dim == 5_120:
        actual = sum(parameter.numel() for parameter in adapter.parameters())
        if actual != MIXER_PARAMETER_COUNTS[mixer_depth]:
            raise RuntimeError("structured adapter parameter count drifted")
    return adapter


def build_fixed_structured_adapter(
    *,
    output_dim: int = 5_120,
    seed: int = 42,
    dropout: float = 0.1,
) -> MolecularAdapter:
    """Build the formal depth-zero adapter frozen for the v7 contract study."""

    return build_structured_adapter_for_depth(
        0,
        output_dim=output_dim,
        seed=seed,
        dropout=dropout,
    )


def build_structured_checkpoint_manager(
    run_dir: str | Path,
    *,
    provenance: Mapping,
    distributed: bool,
) -> Stage2CheckpointManager | DistributedStage2CheckpointManager:
    if "mixer_selection_sha256" in provenance:
        raise ValueError("fixed depth-zero checkpoints reject legacy selection provenance")
    if (
        provenance.get("adapter_architecture_version")
        != "molecular_adapter_depth0_v1"
        or provenance.get("mixer_depth") != 0
        or provenance.get("adapter_parameter_count") != MIXER_PARAMETER_COUNTS[0]
    ):
        raise ValueError("checkpoint provenance differs from the fixed depth-zero adapter")
    manager_type = (
        DistributedStage2CheckpointManager if distributed else Stage2CheckpointManager
    )
    return manager_type(
        run_dir,
        provenance=provenance,
        schema_version=STRUCTURED_FACTS_SCHEMA_VERSION,
        execution_version=STRUCTURED_FACTS_EXECUTION_VERSION,
    )


class StructuredFactsTaskCacheDataset(Dataset[Stage2TrainingSample]):
    """Join schema-7 task records to strict tensor-only molecular caches."""

    def __init__(
        self,
        records: Sequence[Mapping],
        *,
        cache_manifest_paths: Sequence[str | Path],
        template_registry=None,
        expected_roles: frozenset[str],
        require_formal: bool = True,
    ) -> None:
        from .facts import build_structure_fact_registry
        registry = build_structure_fact_registry()
        self.records = tuple(dict(record) for record in records)
        for record in self.records:
            if record.get("assigned_task_type") not in {"caption", "binary", "count", "local", "preference"} or any(
                registry.get(fid).group == "descriptor_proxy" for fid in record.get("fact_ids", ())
            ):
                raise ValueError("Descriptor is RDKit-only, not an adapter training/evaluation target")
        identities = [record.get("molecule_hash") for record in self.records]
        if (
            not identities
            or len(set(identities)) != len(identities)
            or any(not is_sha256(value) for value in identities)
        ):
            raise ValueError("structured-facts dataset identities are invalid")
        self.template_registry = (
            template_registry or load_structured_facts_train_templates()
        )
        self.questions = tuple(
            render_task_question(record, self.template_registry)
            for record in self.records
        )
        self._locations: dict[tuple[str, int], tuple[Path, int]] = {}
        self._shard_tokens: dict[Path, Tensor] = {}
        roles = set()
        for raw_path in cache_manifest_paths:
            manifest_path = Path(raw_path).expanduser().resolve()
            manifest = load_structured_token_cache(manifest_path)
            if require_formal and manifest.get("formal") is not True:
                raise ValueError("formal structured-facts dataset requires formal caches")
            roles.add(manifest.get("split_role"))
            for shard in manifest["shards"]:
                shard_path = (manifest_path.parent / shard["path"]).resolve()
                payload = load_token_cache_shard(shard_path, mmap=True)
                self._shard_tokens[shard_path] = payload["tokens"]
                for row, (hash_bytes, variant) in enumerate(
                    zip(payload["molecule_hash"], payload["variant_id"])
                ):
                    key = (bytes(hash_bytes.tolist()).hex(), int(variant))
                    if key in self._locations:
                        raise ValueError("structured caches contain duplicate molecule variants")
                    self._locations[key] = (shard_path, row)
        if roles != set(expected_roles):
            raise ValueError("structured dataset cache roles differ from its split")
        task_set = set(identities)
        correct = {identity for identity, variant in self._locations if variant == 0}
        if not task_set.issubset(correct):
            raise ValueError("structured task records are missing correct molecular tokens")
        for record in self.records:
            if record.get("preference_mask") is True and (
                record["molecule_hash"],
                1,
            ) not in self._locations:
                raise ValueError("structured preference is missing a corrupt token variant")

    def __len__(self) -> int:
        return len(self.records)

    def _tokens(self, identity: str, variant: int) -> Tensor:
        path, row = self._locations[(identity, variant)]
        return self._shard_tokens[path][row]

    def __getitem__(self, item: int | PlannedSample) -> Stage2TrainingSample:
        if isinstance(item, PlannedSample):
            index, weight = item.dataset_index, item.sample_weight
        else:
            index, weight = int(item), 1.0
        if weight not in {0.0, 1.0}:
            raise ValueError("structured planned sample weight must be zero or one")
        record = self.records[index]
        identity = record["molecule_hash"]
        preference = record.get("preference_mask") is True
        correct = self._tokens(identity, 0)
        task_type = (
            "caption"
            if record.get("answer_type") == "caption"
            else str(record["assigned_task_type"])
        )
        return Stage2TrainingSample(
            molecule_hash=identity,
            correct_tokens=correct,
            corrupted_tokens=self._tokens(identity, 1) if preference else correct,
            question=self.questions[index],
            answer=str(record["target"]),
            task_type=task_type,
            preference_mask=preference,
            sample_weight=weight,
        )


def load_structured_training_dataset(
    *,
    task_plan_manifest_path: str | Path,
    cache_manifest_paths: Sequence[str | Path],
    epoch: int,
) -> StructuredFactsTaskCacheDataset:
    manifest, records = load_structured_task_epoch(task_plan_manifest_path, epoch=epoch)
    templates = load_structured_facts_train_templates()
    if (
        manifest.get("formal") is not True
        or manifest.get("train_template_registry_sha256") != templates.registry_sha256
        or len(records) != 239_607
    ):
        raise ValueError("formal structured-facts task plan is invalid")
    return StructuredFactsTaskCacheDataset(
        records,
        cache_manifest_paths=cache_manifest_paths,
        expected_roles=frozenset({"zinc_train", "chembl_training"}),
    )


def load_structured_development_dataset(
    *,
    task_plan_manifest_path: str | Path,
    cache_manifest_path: str | Path,
) -> StructuredFactsTaskCacheDataset:
    manifest, records = load_structured_development_tasks(task_plan_manifest_path)
    templates = load_structured_facts_evaluation_templates()
    if (
        manifest.get("formal") is not True
        or manifest.get("evaluation_template_registry_sha256")
        != templates.registry_sha256
        or len(records) != 20_000
    ):
        raise ValueError("formal structured development task plan is invalid")
    return StructuredFactsTaskCacheDataset(
        records,
        cache_manifest_paths=[cache_manifest_path],
        template_registry=templates,
        expected_roles=frozenset({"chembl_development"}),
    )


def load_structured_proxy_training_dataset(
    *,
    task_plan_manifest_path: str | Path,
    cache_manifest_paths: Sequence[str | Path],
    epoch: int,
) -> StructuredFactsTaskCacheDataset:
    manifest, records = load_structured_proxy_task_epoch(
        task_plan_manifest_path, epoch=epoch
    )
    templates = load_structured_facts_train_templates()
    if (
        manifest.get("formal") is not True
        or manifest.get("train_template_registry_sha256") != templates.registry_sha256
        or len(records) != 120_000
    ):
        raise ValueError("formal structured proxy task plan is invalid")
    return StructuredFactsTaskCacheDataset(
        records,
        cache_manifest_paths=cache_manifest_paths,
        expected_roles=frozenset({"zinc_train", "chembl_training"}),
    )


def load_structured_proxy_validation_dataset(
    *,
    task_plan_manifest_path: str | Path,
    cache_manifest_path: str | Path,
) -> StructuredFactsTaskCacheDataset:
    manifest, records = load_structured_proxy_validation_tasks(task_plan_manifest_path)
    templates = load_structured_facts_evaluation_templates()
    if (
        manifest.get("formal") is not True
        or manifest.get("evaluation_template_registry_sha256")
        != templates.registry_sha256
        or len(records) != 20_000
    ):
        raise ValueError("formal structured proxy validation plan is invalid")
    return StructuredFactsTaskCacheDataset(
        records,
        cache_manifest_paths=[cache_manifest_path],
        template_registry=templates,
        expected_roles=frozenset({"chembl_training"}),
    )
