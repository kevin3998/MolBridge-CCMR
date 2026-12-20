"""Immutable schema-7 task-plan publication and strict loading."""

from __future__ import annotations

import json
import shutil
import tempfile
from collections import Counter
from pathlib import Path
from typing import Mapping, Sequence

from .facts import FactRegistry
from .hashing import canonical_json_sha256, is_sha256, sha256_file
from .provenance import CANDIDATE_ISOLATION_FIELDS, has_candidate_isolation_fields
from .schemas import (
    STRUCTURED_FACTS_CAPTION_REGISTRY_VERSION,
    STRUCTURED_FACTS_EXECUTION_VERSION,
    STRUCTURED_FACTS_PREFERENCE_CONTRACT_VERSION,
    STRUCTURED_FACTS_SCHEMA_VERSION,
)
from .structured_facts import RECORDS_PER_EPOCH
from .structured_tasks import StructuredTaskPlan, schedule_structured_epoch_tasks
from .tasks import MoleculeTaskSource
from .templates import TemplateRegistry


_RECORD_FIELDS = {
    "molecule_hash",
    "scaffold_hash",
    "token_reference",
    "assigned_task_type",
    "effective_task_type",
    "template_id",
    "fact_ids",
    "target",
    "answer_type",
    "preference_mask",
    "provenance_hashes",
}


def _write_records(
    root: Path, label: str, records: Sequence[dict], shard_size: int
) -> list[dict]:
    shards = []
    for index, start in enumerate(range(0, len(records), shard_size)):
        payload = list(records[start : start + shard_size])
        temporary = root / f".{label}-{index:05d}.tmp"
        temporary.write_text(
            json.dumps(payload, sort_keys=True, separators=(",", ":")),
            encoding="utf-8",
        )
        digest = sha256_file(temporary)
        destination = root / f"{label}-sha256-{digest}.json"
        temporary.replace(destination)
        shards.append(
            {
                "path": destination.name,
                "sha256": digest,
                "size_bytes": destination.stat().st_size,
                "record_count": len(payload),
            }
        )
    return shards


def _plan_summary(
    plan: StructuredTaskPlan,
    records: Sequence[dict],
    *,
    shards: Sequence[Mapping],
) -> dict:
    preference_types = Counter(
        record["answer_type"]
        for record in records
        if record["assigned_task_type"] == "preference"
        and record["preference_mask"] is True
    )
    return {
        "record_count": len(records),
        "task_quotas": dict(plan.task_quotas),
        "task_counts": dict(plan.task_counts),
        "count_fact_counts": dict(plan.count_fact_counts),
        "count_bin_counts": dict(plan.count_bin_counts),
        "descriptor_fact_counts": dict(plan.descriptor_fact_counts),
        "descriptor_quantile_counts": dict(plan.descriptor_quantile_counts),
        "caption_pattern_counts": dict(plan.caption_pattern_counts),
        "caption_fact_polarity_counts": dict(plan.caption_fact_polarity_counts),
        "caption_excluded_facts": dict(plan.caption_excluded_facts),
        "preference_answer_type_counts": dict(sorted(preference_types.items())),
        "preference_mask_count": sum(record["preference_mask"] for record in records),
        "task_plan_sha256": canonical_json_sha256(records),
        "shards": list(shards),
    }


def write_structured_task_plans(
    *,
    training_sources_by_epoch: Sequence[Sequence[MoleculeTaskSource]],
    development_sources: Sequence[MoleculeTaskSource],
    fact_registry: FactRegistry,
    train_templates: TemplateRegistry,
    evaluation_templates: TemplateRegistry,
    output_dir: str | Path,
    source_counts_by_epoch: Sequence[Mapping[str, int]],
    provenance_hashes: Mapping[str, str],
    formal: bool,
    shard_size: int = 4_096,
) -> dict:
    if len(training_sources_by_epoch) != 3 or len(source_counts_by_epoch) != 3:
        raise ValueError("structured task plan requires exactly three epochs")
    if shard_size <= 0 or any(not is_sha256(value) for value in provenance_hashes.values()):
        raise ValueError("structured task-plan inputs are invalid")
    if formal and (
        any(len(values) != RECORDS_PER_EPOCH for values in training_sources_by_epoch)
        or len(development_sources) != 20_000
    ):
        raise ValueError("formal structured task plan has incorrect record counts")
    output = Path(output_dir).expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"immutable structured task plan exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}.", dir=output.parent))
    try:
        epochs = {}
        plan_identity = None
        for epoch, sources in enumerate(training_sources_by_epoch):
            plan = schedule_structured_epoch_tasks(
                sources,
                epoch=epoch,
                fact_registry=fact_registry,
                template_registry=train_templates,
            )
            records = [task.to_training_record() for task in plan.tasks]
            if plan_identity is None:
                plan_identity = (
                    plan.caption_registry_sha256,
                    plan.numeric_serialization_sha256,
                    plan.scheduling_algorithm_sha256,
                )
            elif plan_identity != (
                plan.caption_registry_sha256,
                plan.numeric_serialization_sha256,
                plan.scheduling_algorithm_sha256,
            ):
                raise RuntimeError("structured scheduler identity drifted across epochs")
            summary = _plan_summary(
                plan,
                records,
                shards=_write_records(staging, f"epoch-{epoch:03d}", records, shard_size),
            )
            summary["source_counts"] = dict(source_counts_by_epoch[epoch])
            epochs[str(epoch)] = summary
        development_plan = schedule_structured_epoch_tasks(
            development_sources,
            epoch=0,
            fact_registry=fact_registry,
            template_registry=evaluation_templates,
            balance_numeric_bins=False,
        )
        development_records = [
            task.to_training_record() for task in development_plan.tasks
        ]
        development = _plan_summary(
            development_plan,
            development_records,
            shards=_write_records(staging, "development", development_records, shard_size),
        )
        manifest = {
            "schema_version": STRUCTURED_FACTS_SCHEMA_VERSION,
            "execution_version": STRUCTURED_FACTS_EXECUTION_VERSION,
            "artifact_type": "stage2_structured_facts_task_plans",
            "status": "pass",
            "formal": formal,
            "training_seed": 42,
            "epoch_count": 3,
            "epochs": epochs,
            "development": development,
            "fact_registry_sha256": fact_registry.registry_sha256,
            "train_template_registry_sha256": train_templates.registry_sha256,
            "evaluation_template_registry_sha256": evaluation_templates.registry_sha256,
            "caption_registry_version": STRUCTURED_FACTS_CAPTION_REGISTRY_VERSION,
            "caption_registry_sha256": development_plan.caption_registry_sha256,
            "preference_contract_version": STRUCTURED_FACTS_PREFERENCE_CONTRACT_VERSION,
            "numeric_serialization_sha256": development_plan.numeric_serialization_sha256,
            "scheduling_algorithm_sha256": development_plan.scheduling_algorithm_sha256,
            "provenance": dict(provenance_hashes),
            **CANDIDATE_ISOLATION_FIELDS,
            "sealed_data_accessed": False,
        }
        (staging / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        staging.replace(output)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return manifest


def write_structured_proxy_task_plans(
    *,
    training_sources_by_epoch: Sequence[Sequence[MoleculeTaskSource]],
    internal_validation_sources: Sequence[MoleculeTaskSource],
    fact_registry: FactRegistry,
    train_templates: TemplateRegistry,
    evaluation_templates: TemplateRegistry,
    output_dir: str | Path,
    provenance_hashes: Mapping[str, str],
    formal: bool,
    shard_size: int = 4_096,
) -> dict:
    if len(training_sources_by_epoch) != 2:
        raise ValueError("structured proxy task plan requires exactly two epochs")
    if any(not is_sha256(value) for value in provenance_hashes.values()) or shard_size <= 0:
        raise ValueError("structured proxy task-plan inputs are invalid")
    if formal and (
        any(len(values) != 120_000 for values in training_sources_by_epoch)
        or len(internal_validation_sources) != 20_000
    ):
        raise ValueError("formal structured proxy plan requires 120k/20k records")
    output = Path(output_dir).expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"immutable structured proxy task plan exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}.", dir=output.parent))
    try:
        epochs = {}
        for epoch, sources in enumerate(training_sources_by_epoch):
            plan = schedule_structured_epoch_tasks(
                sources,
                epoch=epoch,
                fact_registry=fact_registry,
                template_registry=train_templates,
            )
            records = [task.to_training_record() for task in plan.tasks]
            epochs[str(epoch)] = _plan_summary(
                plan,
                records,
                shards=_write_records(
                    staging, f"proxy-epoch-{epoch:03d}", records, shard_size
                ),
            )
        validation_plan = schedule_structured_epoch_tasks(
            internal_validation_sources,
            epoch=0,
            fact_registry=fact_registry,
            template_registry=evaluation_templates,
            balance_numeric_bins=False,
        )
        validation_records = [
            task.to_training_record() for task in validation_plan.tasks
        ]
        manifest = {
            "schema_version": STRUCTURED_FACTS_SCHEMA_VERSION,
            "execution_version": STRUCTURED_FACTS_EXECUTION_VERSION,
            "artifact_type": "stage2_structured_proxy_task_plans",
            "status": "pass",
            "formal": formal,
            "model_selection_only": True,
            "training_seed": 42,
            "epoch_count": 2,
            "epochs": epochs,
            "internal_validation": _plan_summary(
                validation_plan,
                validation_records,
                shards=_write_records(
                    staging,
                    "proxy-internal-validation",
                    validation_records,
                    shard_size,
                ),
            ),
            "fact_registry_sha256": fact_registry.registry_sha256,
            "train_template_registry_sha256": train_templates.registry_sha256,
            "evaluation_template_registry_sha256": evaluation_templates.registry_sha256,
            "caption_registry_version": STRUCTURED_FACTS_CAPTION_REGISTRY_VERSION,
            "caption_registry_sha256": validation_plan.caption_registry_sha256,
            "preference_contract_version": STRUCTURED_FACTS_PREFERENCE_CONTRACT_VERSION,
            "numeric_serialization_sha256": validation_plan.numeric_serialization_sha256,
            "scheduling_algorithm_sha256": validation_plan.scheduling_algorithm_sha256,
            "provenance": dict(provenance_hashes),
            **CANDIDATE_ISOLATION_FIELDS,
            "sealed_data_accessed": False,
        }
        (staging / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        staging.replace(output)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return manifest


def _read_manifest(path: Path) -> dict:
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError("structured task manifest is unreadable") from error
    if (
        not isinstance(manifest, dict)
        or manifest.get("schema_version") != STRUCTURED_FACTS_SCHEMA_VERSION
    ):
        raise ValueError("structured task loader requires schema 7")
    if (
        manifest.get("execution_version") != STRUCTURED_FACTS_EXECUTION_VERSION
        or manifest.get("artifact_type") != "stage2_structured_facts_task_plans"
        or manifest.get("status") != "pass"
        or manifest.get("epoch_count") != 3
        or manifest.get("caption_registry_version")
        != STRUCTURED_FACTS_CAPTION_REGISTRY_VERSION
        or manifest.get("preference_contract_version")
        != STRUCTURED_FACTS_PREFERENCE_CONTRACT_VERSION
        or not has_candidate_isolation_fields(manifest)
        or manifest.get("sealed_data_accessed") is not False
    ):
        raise ValueError("structured task manifest identity is invalid")
    return manifest


def _load_records(root: Path, summary: Mapping) -> tuple[dict, ...]:
    records = []
    for shard in summary.get("shards", []):
        relative = shard.get("path")
        path = (root / relative).resolve() if isinstance(relative, str) else root
        if (
            not isinstance(relative, str)
            or not path.is_relative_to(root)
            or not path.is_file()
            or path.stat().st_size != shard.get("size_bytes")
            or sha256_file(path) != shard.get("sha256")
        ):
            raise ValueError("structured task shard hash or path mismatch")
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as error:
            raise ValueError("structured task shard is unreadable") from error
        if not isinstance(payload, list) or len(payload) != shard.get("record_count"):
            raise ValueError("structured task shard count differs")
        for record in payload:
            if not isinstance(record, dict) or set(record) != _RECORD_FIELDS:
                raise ValueError("structured task record fields differ")
            if (
                record.get("assigned_task_type") == "caption"
                and (
                    record.get("answer_type") != "caption"
                    or len(record.get("fact_ids", ())) != 3
                )
            ):
                raise ValueError("structured caption record differs")
            if (
                record.get("assigned_task_type") == "preference"
                and record.get("preference_mask") is True
                and (
                    record.get("answer_type") == "preference"
                    or " is " in str(record.get("target", "")).casefold()
                )
            ):
                raise ValueError("structured preference record uses the legacy format")
            records.append(record)
    if (
        len(records) != summary.get("record_count")
        or canonical_json_sha256(records) != summary.get("task_plan_sha256")
        or len({record["molecule_hash"] for record in records}) != len(records)
    ):
        raise ValueError("structured task aggregate differs from its manifest")
    return tuple(records)


def load_structured_task_epoch(
    manifest_path: str | Path, *, epoch: int
) -> tuple[dict, tuple[dict, ...]]:
    path = Path(manifest_path).expanduser().resolve()
    manifest = _read_manifest(path)
    if epoch not in {0, 1, 2} or str(epoch) not in manifest.get("epochs", {}):
        raise ValueError("structured task epoch is invalid")
    return manifest, _load_records(path.parent, manifest["epochs"][str(epoch)])


def load_structured_development_tasks(
    manifest_path: str | Path,
) -> tuple[dict, tuple[dict, ...]]:
    path = Path(manifest_path).expanduser().resolve()
    manifest = _read_manifest(path)
    return manifest, _load_records(path.parent, manifest.get("development", {}))


def _read_proxy_manifest(path: Path) -> dict:
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError("structured proxy task manifest is unreadable") from error
    if (
        not isinstance(manifest, dict)
        or manifest.get("schema_version") != STRUCTURED_FACTS_SCHEMA_VERSION
        or manifest.get("execution_version") != STRUCTURED_FACTS_EXECUTION_VERSION
        or manifest.get("artifact_type") != "stage2_structured_proxy_task_plans"
        or manifest.get("status") != "pass"
        or manifest.get("model_selection_only") is not True
        or manifest.get("epoch_count") != 2
        or not has_candidate_isolation_fields(manifest)
        or manifest.get("sealed_data_accessed") is not False
    ):
        raise ValueError("structured proxy task manifest identity is invalid")
    return manifest


def load_structured_proxy_task_epoch(
    manifest_path: str | Path, *, epoch: int
) -> tuple[dict, tuple[dict, ...]]:
    path = Path(manifest_path).expanduser().resolve()
    manifest = _read_proxy_manifest(path)
    if epoch not in {0, 1}:
        raise ValueError("structured proxy task epoch is invalid")
    return manifest, _load_records(path.parent, manifest["epochs"][str(epoch)])


def load_structured_proxy_validation_tasks(
    manifest_path: str | Path,
) -> tuple[dict, tuple[dict, ...]]:
    path = Path(manifest_path).expanduser().resolve()
    manifest = _read_proxy_manifest(path)
    return manifest, _load_records(path.parent, manifest["internal_validation"])


def _prepare_formal_source_context(
    *,
    stage1b_root: str | Path,
    zinc_index_manifest_path: str | Path,
    chembl_training_manifest_path: str | Path,
    extra_provenance: Mapping[str, str] | None = None,
):
    from dataclasses import replace

    from ..graph_builder import build_molecular_graph
    from ..graph_corruption import generate_valid_graph_corruption
    from .formal_tasks import _load_stage1b_records, build_fact_supervision
    from .targeted_data import load_targeted_chembl_training_records
    from .targeted_task_artifacts import canonicalize_fact_targets
    from .templates import (
        load_structured_facts_evaluation_templates,
        load_structured_facts_train_templates,
    )

    stage1b_path = Path(stage1b_root).expanduser().resolve()
    zinc_path = Path(zinc_index_manifest_path).expanduser().resolve()
    chembl_path = Path(chembl_training_manifest_path).expanduser().resolve()
    _stage1b_manifest, zinc_sources, registry, _legacy_template_sha = _load_stage1b_records(
        stage1b_root=stage1b_path,
        zinc_manifest_path=zinc_path,
    )
    train_templates = load_structured_facts_train_templates()
    evaluation_templates = load_structured_facts_evaluation_templates()
    if not {
        item.template_id for item in train_templates.templates
    }.isdisjoint(
        {item.template_id for item in evaluation_templates.templates}
    ):
        raise ValueError("v7 train/evaluation template identifiers overlap")
    corruption_sha = canonical_json_sha256(
        {
            "algorithm": "generate_valid_graph_corruption",
            "max_attempts": 32,
            "rdkit_version": "2024.09.6",
        }
    )
    provenance = {
        "stage1b_data_manifest": sha256_file(stage1b_path / "manifest.json"),
        "zinc_index_manifest": sha256_file(zinc_path),
        "chembl_training_manifest": sha256_file(chembl_path),
        "fact_registry": registry.registry_sha256,
        "train_template_registry": train_templates.registry_sha256,
        "evaluation_template_registry": evaluation_templates.registry_sha256,
        "corruption_algorithm": corruption_sha,
        **dict(extra_provenance or {}),
    }
    normalized_zinc = [
        replace(
            source,
            fact_targets=canonicalize_fact_targets(source.fact_targets, registry),
            provenance_hashes=provenance,
        )
        for source in zinc_sources
    ]

    def prepare(record: Mapping, label: str) -> MoleculeTaskSource:
        canonical = record.get("canonical_smiles")
        graph = build_molecular_graph(canonical, molecule_id=label, max_atoms=256)
        if not graph.ok or graph.graph is None:
            raise ValueError(f"materialized {label} graph is not rebuildable")
        corruption = generate_valid_graph_corruption(graph.graph)
        corrupted = (
            corruption.corrupted_graph.canonical_smiles
            if corruption.ok and corruption.corrupted_graph is not None
            else None
        )
        supervision = build_fact_supervision(
            correct_canonical_smiles=canonical,
            corrupted_canonical_smiles=corrupted,
            fact_registry=registry,
        )
        return MoleculeTaskSource(
            molecule_hash=record["molecule_hash"],
            scaffold_hash=record["scaffold_hash"],
            token_reference=f"molecule_hash:{record['molecule_hash']}",
            fact_targets=canonicalize_fact_targets(
                supervision.correct_targets, registry
            ),
            preference_available=supervision.preference_available,
            preference_fact_ids=supervision.changed_fact_ids,
            provenance_hashes=provenance,
        )

    records = load_targeted_chembl_training_records(chembl_path)
    return (
        normalized_zinc,
        records,
        registry,
        train_templates,
        evaluation_templates,
        provenance,
        prepare,
    )


def build_formal_structured_task_plans(
    *,
    stage1b_root: str | Path,
    zinc_index_manifest_path: str | Path,
    chembl_training_manifest_path: str | Path,
    chembl_evaluation_manifest_path: str | Path,
    output_dir: str | Path,
    formal: bool = True,
    shard_size: int = 4_096,
) -> dict:
    from .formal_data import load_chembl_development_records
    from .targeted_data import chembl_epoch_window, order_chembl_training_identities

    evaluation_path = Path(chembl_evaluation_manifest_path).expanduser().resolve()
    context = _prepare_formal_source_context(
        stage1b_root=stage1b_root,
        zinc_index_manifest_path=zinc_index_manifest_path,
        chembl_training_manifest_path=chembl_training_manifest_path,
        extra_provenance={
            "chembl_evaluation_manifest": sha256_file(evaluation_path)
        },
    )
    (
        zinc_sources,
        records,
        registry,
        train_templates,
        evaluation_templates,
        provenance,
        prepare,
    ) = context
    chembl_by_hash = {
        record["molecule_hash"]: prepare(record, "chembl_training")
        for record in records
    }
    ordered = order_chembl_training_identities(tuple(chembl_by_hash))
    epoch_sources = [
        zinc_sources
        + [
            chembl_by_hash[identity]
            for identity in chembl_epoch_window(ordered, epoch=epoch)
        ]
        for epoch in range(3)
    ]
    development_sources = [
        prepare(record, "chembl_development")
        for record in load_chembl_development_records(evaluation_path)
    ]
    return write_structured_task_plans(
        training_sources_by_epoch=epoch_sources,
        development_sources=development_sources,
        fact_registry=registry,
        train_templates=train_templates,
        evaluation_templates=evaluation_templates,
        output_dir=output_dir,
        source_counts_by_epoch=[
            {
                "zinc_stage1b_train": len(zinc_sources),
                "chembl_37_structure_train": 60_000,
            }
            for _epoch in range(3)
        ],
        provenance_hashes=provenance,
        formal=formal,
        shard_size=shard_size,
    )


def build_formal_structured_proxy_task_plans(
    *,
    stage1b_root: str | Path,
    zinc_index_manifest_path: str | Path,
    chembl_training_manifest_path: str | Path,
    internal_selection_manifest_path: str | Path,
    output_dir: str | Path,
    formal: bool = True,
    shard_size: int = 4_096,
) -> dict:
    from .structured_selection import (
        load_internal_scaffold_selection,
        select_proxy_fitting_records,
    )

    selection_path = Path(internal_selection_manifest_path).expanduser().resolve()
    selection_manifest, validation, fitting = load_internal_scaffold_selection(
        selection_path
    )
    chembl_path = Path(chembl_training_manifest_path).expanduser().resolve()
    if selection_manifest.get("source_training_pool_manifest_sha256") != sha256_file(
        chembl_path
    ):
        raise ValueError("internal selection does not bind the ChEMBL training pool")
    context = _prepare_formal_source_context(
        stage1b_root=stage1b_root,
        zinc_index_manifest_path=zinc_index_manifest_path,
        chembl_training_manifest_path=chembl_path,
        extra_provenance={"internal_selection_manifest": sha256_file(selection_path)},
    )
    (
        zinc_sources,
        records,
        registry,
        train_templates,
        evaluation_templates,
        provenance,
        prepare,
    ) = context
    raw_by_hash = {record["molecule_hash"]: record for record in records}
    fitting_selection = select_proxy_fitting_records(
        [
            {
                "molecule_hash": source.molecule_hash,
                "scaffold_hash": source.scaffold_hash,
            }
            for source in zinc_sources
        ],
        fitting,
    )
    zinc_by_hash = {source.molecule_hash: source for source in zinc_sources}
    selected_chembl_ids = {
        record["molecule_hash"]
        for record in fitting_selection
        if record["source"] == "chembl"
    }
    prepared_chembl = {
        identity: prepare(raw_by_hash[identity], "chembl_proxy_training")
        for identity in selected_chembl_ids
    }
    training_sources = [
        (
            zinc_by_hash[record["molecule_hash"]]
            if record["source"] == "zinc"
            else prepared_chembl[record["molecule_hash"]]
        )
        for record in fitting_selection
    ]
    validation_sources = [
        prepare(raw_by_hash[record["molecule_hash"]], "chembl_proxy_validation")
        for record in validation
    ]
    return write_structured_proxy_task_plans(
        training_sources_by_epoch=[training_sources, training_sources],
        internal_validation_sources=validation_sources,
        fact_registry=registry,
        train_templates=train_templates,
        evaluation_templates=evaluation_templates,
        output_dir=output_dir,
        provenance_hashes=provenance,
        formal=formal,
        shard_size=shard_size,
    )
