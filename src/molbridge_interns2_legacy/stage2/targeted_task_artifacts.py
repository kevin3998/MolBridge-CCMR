"""Immutable task-plan publication for targeted-facts v5."""

from __future__ import annotations

import json
import shutil
import tempfile
from collections import Counter
from pathlib import Path
from dataclasses import replace
from typing import Mapping, Sequence

from .facts import FactRegistry
from .hashing import canonical_json_sha256, is_sha256, sha256_file
from .provenance import CANDIDATE_ISOLATION_FIELDS
from .schemas import TARGETED_FACTS_EXECUTION_VERSION, TARGETED_FACTS_SCHEMA_VERSION
from .targeted_facts import RECORDS_PER_EPOCH
from .targeted_facts import canonical_numeric_target
from .targeted_tasks import schedule_targeted_epoch_tasks
from .tasks import MoleculeTaskSource
from .templates import TemplateRegistry


def canonicalize_fact_targets(
    targets: Mapping[str, str],
    fact_registry: FactRegistry,
) -> dict[str, str]:
    canonical = {}
    for fact_id, raw in targets.items():
        fact = fact_registry.get(fact_id)
        if fact.answer_type == "binary":
            normalized = str(raw).strip().casefold()
            if normalized not in {"yes", "no", "present", "absent"}:
                raise ValueError("binary fact target is not canonicalizable")
            canonical[fact_id] = "yes" if normalized in {"yes", "present"} else "no"
        elif fact.answer_type in {"count", "integer", "signed_integer"}:
            canonical[fact_id] = canonical_numeric_target(fact_id, int(raw))
        else:
            canonical[fact_id] = canonical_numeric_target(fact_id, float(raw))
    return canonical


def _write_records(root: Path, label: str, records: Sequence[dict], shard_size: int) -> list[dict]:
    shards = []
    for index, start in enumerate(range(0, len(records), shard_size)):
        payload = list(records[start : start + shard_size])
        temporary = root / f".{label}-{index:05d}.tmp"
        temporary.write_text(json.dumps(payload, sort_keys=True, separators=(",", ":")), encoding="utf-8")
        digest = sha256_file(temporary)
        destination = root / f"{label}-sha256-{digest}.json"
        temporary.replace(destination)
        shards.append({"path": destination.name, "sha256": digest, "size_bytes": destination.stat().st_size, "record_count": len(payload)})
    return shards


def write_targeted_facts_task_plans(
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
        raise ValueError("targeted-facts task plan requires exactly three epochs")
    if shard_size <= 0 or any(not is_sha256(value) for value in provenance_hashes.values()):
        raise ValueError("targeted-facts task-plan inputs are invalid")
    if formal and (
        any(len(values) != RECORDS_PER_EPOCH for values in training_sources_by_epoch)
        or len(development_sources) != 20_000
    ):
        raise ValueError("formal targeted-facts task plan has incorrect record counts")
    output = Path(output_dir).expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"immutable targeted-facts task plan exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}.", dir=output.parent))
    try:
        epochs = {}
        for epoch, sources in enumerate(training_sources_by_epoch):
            plan = schedule_targeted_epoch_tasks(
                sources,
                epoch=epoch,
                fact_registry=fact_registry,
                template_registry=train_templates,
            )
            records = [task.to_training_record() for task in plan.tasks]
            epochs[str(epoch)] = {
                "record_count": len(records),
                "source_counts": dict(source_counts_by_epoch[epoch]),
                "task_quotas": dict(plan.task_quotas),
                "task_counts": dict(plan.task_counts),
                "count_fact_counts": dict(plan.count_fact_counts),
                "count_bin_counts": dict(plan.count_bin_counts),
                "descriptor_fact_counts": dict(plan.descriptor_fact_counts),
                "descriptor_quantile_counts": dict(plan.descriptor_quantile_counts),
                "preference_mask_count": sum(task.preference_mask for task in plan.tasks),
                "task_plan_sha256": canonical_json_sha256(records),
                "shards": _write_records(staging, f"epoch-{epoch:03d}", records, shard_size),
            }
        development_plan = schedule_targeted_epoch_tasks(
            development_sources,
            epoch=0,
            fact_registry=fact_registry,
            template_registry=evaluation_templates,
            balance_numeric_bins=False,
        )
        development_records = [task.to_training_record() for task in development_plan.tasks]
        manifest = {
            "schema_version": TARGETED_FACTS_SCHEMA_VERSION,
            "execution_version": TARGETED_FACTS_EXECUTION_VERSION,
            "artifact_type": "stage2_targeted_facts_task_plans",
            "status": "pass",
            "formal": formal,
            "training_seed": 42,
            "epoch_count": 3,
            "epochs": epochs,
            "development": {
                "record_count": len(development_records),
                "task_quotas": dict(development_plan.task_quotas),
                "task_counts": dict(development_plan.task_counts),
                "task_plan_sha256": canonical_json_sha256(development_records),
                "shards": _write_records(staging, "development", development_records, shard_size),
            },
            "fact_registry_sha256": fact_registry.registry_sha256,
            "train_template_registry_sha256": train_templates.registry_sha256,
            "evaluation_template_registry_sha256": evaluation_templates.registry_sha256,
            "numeric_serialization_sha256": development_plan.numeric_serialization_sha256,
            "scheduling_algorithm_sha256": development_plan.scheduling_algorithm_sha256,
            "provenance": dict(provenance_hashes),
            **CANDIDATE_ISOLATION_FIELDS,
            "sealed_data_accessed": False,
        }
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        staging.replace(output)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return manifest


def build_formal_targeted_facts_task_plans(
    *,
    stage1b_root: str | Path,
    zinc_index_manifest_path: str | Path,
    chembl_training_manifest_path: str | Path,
    chembl_evaluation_manifest_path: str | Path,
    output_dir: str | Path,
    formal: bool = True,
    shard_size: int = 4_096,
) -> dict:
    """Build the three combined epochs and fixed development plan."""

    from ..graph_builder import build_molecular_graph
    from ..graph_corruption import generate_valid_graph_corruption
    from .formal_data import load_chembl_development_records
    from .formal_tasks import _load_stage1b_records, build_fact_supervision
    from .targeted_data import (
        chembl_epoch_window,
        load_targeted_chembl_training_records,
        order_chembl_training_identities,
    )
    from .templates import (
        assert_template_registries_disjoint,
        load_targeted_facts_evaluation_templates,
        load_targeted_facts_train_templates,
    )

    stage1b_path = Path(stage1b_root).expanduser().resolve()
    zinc_path = Path(zinc_index_manifest_path).expanduser().resolve()
    chembl_train_path = Path(chembl_training_manifest_path).expanduser().resolve()
    chembl_eval_path = Path(chembl_evaluation_manifest_path).expanduser().resolve()
    _stage1b_manifest, zinc_sources, registry, _legacy_template_sha = _load_stage1b_records(
        stage1b_root=stage1b_path,
        zinc_manifest_path=zinc_path,
    )
    train_templates = load_targeted_facts_train_templates()
    evaluation_templates = load_targeted_facts_evaluation_templates()
    assert_template_registries_disjoint(train_templates, evaluation_templates)
    corruption_sha = canonical_json_sha256(
        {"algorithm": "generate_valid_graph_corruption", "max_attempts": 32, "rdkit_version": "2024.09.6"}
    )
    provenance = {
        "stage1b_data_manifest": sha256_file(stage1b_path / "manifest.json"),
        "zinc_index_manifest": sha256_file(zinc_path),
        "chembl_training_manifest": sha256_file(chembl_train_path),
        "chembl_evaluation_manifest": sha256_file(chembl_eval_path),
        "fact_registry": registry.registry_sha256,
        "train_template_registry": train_templates.registry_sha256,
        "evaluation_template_registry": evaluation_templates.registry_sha256,
        "corruption_algorithm": corruption_sha,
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
            fact_targets=canonicalize_fact_targets(supervision.correct_targets, registry),
            preference_available=supervision.preference_available,
            preference_fact_ids=supervision.changed_fact_ids,
            provenance_hashes=provenance,
        )

    chembl_records = load_targeted_chembl_training_records(chembl_train_path)
    chembl_by_hash = {
        record["molecule_hash"]: prepare(record, "chembl_training")
        for record in chembl_records
    }
    ordered = order_chembl_training_identities(tuple(chembl_by_hash))
    epoch_sources = [
        normalized_zinc
        + [chembl_by_hash[identity] for identity in chembl_epoch_window(ordered, epoch=epoch)]
        for epoch in range(3)
    ]
    development_sources = [
        prepare(record, "chembl_development")
        for record in load_chembl_development_records(chembl_eval_path)
    ]
    return write_targeted_facts_task_plans(
        training_sources_by_epoch=epoch_sources,
        development_sources=development_sources,
        fact_registry=registry,
        train_templates=train_templates,
        evaluation_templates=evaluation_templates,
        output_dir=output_dir,
        source_counts_by_epoch=[
            {"zinc_stage1b_train": len(normalized_zinc), "chembl_37_structure_train": 60_000}
            for _epoch in range(3)
        ],
        provenance_hashes=provenance,
        formal=formal,
        shard_size=shard_size,
    )
