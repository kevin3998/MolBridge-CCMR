"""Formal fact supervision and immutable Stage 2 task-plan artifacts."""

from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import torch
from rdkit import Chem

from .count_contract import COUNT_CONTRACT_SHA256, COUNT_CONTRACT_VERSION
from .conditional_entry import EXECUTION_VERSION, SCHEMA_VERSION
from .facts import FactRegistry, build_structure_fact_registry
from ..graph_builder import build_molecular_graph
from ..graph_corruption import generate_valid_graph_corruption
from .formal_data import load_chembl_development_records, load_zinc_train_index
from .hashing import canonical_json_sha256, is_sha256, sha256_file
from .parsing import PARSER_CONTRACT_SHA256
from .provenance import CANDIDATE_ISOLATION_FIELDS, has_candidate_isolation_fields
from .schemas import FIXED_DATA_SEED, PARSER_VERSION
from .tasks import MoleculeTaskSource, schedule_epoch_tasks
from .templates import (
    assert_template_registries_disjoint,
    load_default_train_templates,
    load_template_registry,
)


_TASK_RECORD_FIELDS = {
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


@dataclass(frozen=True)
class FactSupervision:
    correct_targets: Mapping[str, str]
    corrupted_targets: Mapping[str, str] | None
    changed_fact_ids: tuple[str, ...]
    preference_available: bool


def _canonical_molecule(smiles: str, *, label: str) -> Chem.Mol:
    if not isinstance(smiles, str) or not smiles:
        raise ValueError(f"{label} canonical structure is missing")
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None or len(Chem.GetMolFrags(molecule)) != 1:
        raise ValueError(f"{label} canonical structure is invalid")
    canonical = Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=True)
    # RDKit can flip only the directional bond markers (`/` and `\\`) when
    # round-tripping a valid canonical isomeric SMILES with complex E/Z
    # stereochemistry. Preserve the strict textual check for every other
    # non-canonical representation.
    directional_normalized = lambda value: value.replace("/", "").replace("\\", "")
    if canonical != smiles and directional_normalized(canonical) != directional_normalized(smiles):
        raise ValueError(f"{label} structure is not canonical isomeric SMILES")
    return molecule


def _format_fact_value(value: bool | int | float) -> str:
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, int):
        return str(value)
    rendered = f"{value:.6f}".rstrip("0").rstrip(".")
    return rendered if rendered not in {"", "-0"} else "0"


def _evaluate_all(molecule: Chem.Mol, registry: FactRegistry) -> dict[str, str]:
    return {
        fact_id: _format_fact_value(registry.evaluate(fact_id, molecule))
        for fact_id in registry.fact_ids
    }


def build_fact_supervision(
    *,
    correct_canonical_smiles: str,
    corrupted_canonical_smiles: str | None,
    fact_registry: FactRegistry | None = None,
) -> FactSupervision:
    registry = fact_registry or build_structure_fact_registry()
    correct = _canonical_molecule(correct_canonical_smiles, label="correct")
    correct_targets = _evaluate_all(correct, registry)
    if corrupted_canonical_smiles is None or corrupted_canonical_smiles == "":
        return FactSupervision(
            correct_targets=correct_targets,
            corrupted_targets=None,
            changed_fact_ids=(),
            preference_available=False,
        )
    corrupted = _canonical_molecule(corrupted_canonical_smiles, label="corrupted")
    correct_atoms = sorted(atom.GetAtomicNum() for atom in correct.GetAtoms())
    corrupted_atoms = sorted(atom.GetAtomicNum() for atom in corrupted.GetAtoms())
    if correct_atoms != corrupted_atoms:
        raise ValueError("corruption changed the molecular atom composition")
    corrupted_targets = _evaluate_all(corrupted, registry)
    changed = tuple(
        fact_id
        for fact_id in registry.fact_ids
        if correct_targets[fact_id] != corrupted_targets[fact_id]
    )
    return FactSupervision(
        correct_targets=correct_targets,
        corrupted_targets=corrupted_targets,
        changed_fact_ids=changed,
        preference_available=bool(changed),
    )


def _load_stage1b_records(
    *,
    stage1b_root: Path,
    zinc_manifest_path: Path,
) -> tuple[dict, list[MoleculeTaskSource], FactRegistry, str]:
    zinc = load_zinc_train_index(zinc_manifest_path)
    stage1b_manifest_path = stage1b_root / "manifest.json"
    if (
        not stage1b_manifest_path.is_file()
        or sha256_file(stage1b_manifest_path)
        != zinc.manifest.get("source_manifest_sha256")
    ):
        raise ValueError("ZINC index does not bind the supplied Stage 1B data")
    try:
        stage1b_manifest = json.loads(stage1b_manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError("Stage 1B data manifest is unreadable") from error
    source_shards = zinc.manifest.get("source_shards")
    if not isinstance(source_shards, list) or not source_shards:
        raise ValueError("ZINC index has no source-shard registry")
    registry = build_structure_fact_registry()
    template_registry = load_default_train_templates()
    plan_config_sha256 = canonical_json_sha256(
        {
            "schema_version": SCHEMA_VERSION,
            "execution_version": EXECUTION_VERSION,
            "fixed_data_seed": FIXED_DATA_SEED,
            "epochs": 3,
            "parser_version": PARSER_VERSION,
            "count_contract_version": COUNT_CONTRACT_VERSION,
            "count_contract_sha256": COUNT_CONTRACT_SHA256,
        }
    )
    provenance = {
        "stage1b_data_manifest": sha256_file(stage1b_manifest_path),
        "zinc_index_manifest": sha256_file(zinc_manifest_path),
        "fact_registry": registry.registry_sha256,
        "train_template_registry": template_registry.registry_sha256,
        "task_plan_config": plan_config_sha256,
        "count_contract": COUNT_CONTRACT_SHA256,
        "parser_contract": PARSER_CONTRACT_SHA256,
    }
    indexed_by_shard: dict[int, list] = {}
    for record in zinc.records:
        indexed_by_shard.setdefault(record.source_shard, []).append(record)
    sources = []
    for shard_index, indexed_records in sorted(indexed_by_shard.items()):
        if shard_index < 0 or shard_index >= len(source_shards):
            raise ValueError("ZINC index source-shard reference is out of range")
        shard_meta = source_shards[shard_index]
        shard_path = (stage1b_root / shard_meta.get("path", "")).resolve()
        if (
            not shard_path.is_relative_to(stage1b_root)
            or not shard_path.is_file()
            or sha256_file(shard_path) != shard_meta.get("sha256")
        ):
            raise ValueError("Stage 1B source shard changed after ZINC indexing")
        payload = torch.load(shard_path, map_location="cpu", weights_only=True)
        if not isinstance(payload, list) or len(payload) != shard_meta.get(
            "record_count"
        ):
            raise ValueError("Stage 1B source shard registry is invalid")
        for indexed in indexed_records:
            if indexed.source_row < 0 or indexed.source_row >= len(payload):
                raise ValueError("ZINC index source-row reference is out of range")
            record = payload[indexed.source_row]
            canonical = record.get("canonical_smiles")
            if (
                not isinstance(canonical, str)
                or hashlib.sha256(canonical.encode("utf-8")).hexdigest()
                != indexed.molecule_hash
                or bool(record.get("corruption_available"))
                != indexed.corruption_available
            ):
                raise ValueError("ZINC index no longer matches its Stage 1B record")
            corrupted = (
                record.get("corrupted_canonical_smiles")
                if indexed.corruption_available
                else None
            )
            supervision = build_fact_supervision(
                correct_canonical_smiles=canonical,
                corrupted_canonical_smiles=corrupted,
                fact_registry=registry,
            )
            sources.append(
                MoleculeTaskSource(
                    molecule_hash=indexed.molecule_hash,
                    scaffold_hash=indexed.scaffold_hash,
                    token_reference=f"molecule_hash:{indexed.molecule_hash}",
                    fact_targets=supervision.correct_targets,
                    preference_available=supervision.preference_available,
                    preference_fact_ids=supervision.changed_fact_ids,
                    provenance_hashes=provenance,
                )
            )
    if len(sources) != zinc.manifest.get("record_count"):
        raise ValueError("formal task sources do not match the ZINC index count")
    return stage1b_manifest, sources, registry, template_registry.registry_sha256


def _write_task_shards(
    staging: Path,
    *,
    epoch: int,
    records: Sequence[dict],
    shard_size: int,
) -> list[dict]:
    shards = []
    for shard_index, start in enumerate(range(0, len(records), shard_size)):
        payload = list(records[start : start + shard_size])
        temporary = staging / f".epoch-{epoch:03d}-{shard_index:05d}.tmp"
        temporary.write_text(
            json.dumps(payload, ensure_ascii=True, separators=(",", ":"), sort_keys=True),
            encoding="utf-8",
        )
        digest = sha256_file(temporary)
        destination = staging / f"epoch-{epoch:03d}-sha256-{digest}.json"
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


def build_zinc_training_task_plans(
    *,
    stage1b_root: str | Path,
    zinc_index_manifest_path: str | Path,
    output_dir: str | Path,
    epochs: int = 3,
    shard_size: int = 4_096,
) -> dict:
    if epochs != 3:
        raise ValueError("formal Stage 2 training requires exactly three epochs")
    if shard_size <= 0:
        raise ValueError("task shard_size must be positive")
    source_root = Path(stage1b_root).expanduser().resolve()
    zinc_path = Path(zinc_index_manifest_path).expanduser().resolve()
    stage1b_manifest, sources, fact_registry, template_sha256 = _load_stage1b_records(
        stage1b_root=source_root,
        zinc_manifest_path=zinc_path,
    )
    templates = load_default_train_templates()
    if templates.registry_sha256 != template_sha256:
        raise RuntimeError("train template registry changed during task planning")
    output = Path(output_dir).expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"immutable task-plan directory exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}.", dir=output.parent))
    try:
        epoch_manifests = {}
        for epoch in range(epochs):
            scheduled = schedule_epoch_tasks(
                sources,
                epoch=epoch,
                fact_registry=fact_registry,
                template_registry=templates,
                fixed_data_seed=FIXED_DATA_SEED,
            )
            records = [item.to_training_record() for item in scheduled]
            assigned_counts = dict(
                sorted(Counter(item.assigned_task_type for item in scheduled).items())
            )
            effective_counts = dict(
                sorted(Counter(item.effective_task_type for item in scheduled).items())
            )
            epoch_manifests[str(epoch)] = {
                "record_count": len(records),
                "assigned_task_counts": assigned_counts,
                "effective_task_counts": effective_counts,
                "preference_mask_count": sum(
                    bool(record["preference_mask"]) for record in records
                ),
                "task_plan_sha256": canonical_json_sha256(records),
                "shards": _write_task_shards(
                    staging,
                    epoch=epoch,
                    records=records,
                    shard_size=shard_size,
                ),
            }
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "execution_version": EXECUTION_VERSION,
            "artifact_type": "zinc_stage2_training_task_plans",
            "status": "pass",
            "training_seed": 42,
            "fixed_data_seed": FIXED_DATA_SEED,
            "epoch_count": epochs,
            "record_count_per_epoch": len(sources),
            "stage1b_data_manifest_sha256": sha256_file(
                source_root / "manifest.json"
            ),
            "stage1b_canonical_dataset_hash": stage1b_manifest[
                "canonical_dataset_hash"
            ],
            "stage1b_split_hash": stage1b_manifest["split_hash"],
            "zinc_index_manifest_sha256": sha256_file(zinc_path),
            "fact_registry_sha256": fact_registry.registry_sha256,
            "train_template_registry_sha256": template_sha256,
            "parser_version": PARSER_VERSION,
            "count_contract_version": COUNT_CONTRACT_VERSION,
            "count_contract_sha256": COUNT_CONTRACT_SHA256,
            "parser_contract_sha256": PARSER_CONTRACT_SHA256,
            "epochs": epoch_manifests,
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


def build_development_task_plan(
    *,
    chembl_manifest_path: str | Path,
    output_dir: str | Path,
    shard_size: int = 2_048,
) -> dict:
    if shard_size <= 0:
        raise ValueError("task shard_size must be positive")
    chembl_path = Path(chembl_manifest_path).expanduser().resolve()
    records = load_chembl_development_records(chembl_path)
    registry = build_structure_fact_registry()
    train_templates = load_default_train_templates()
    project_root = Path(__file__).resolve().parents[3]
    evaluation_templates = load_template_registry(
        project_root / "configs/molbridge/stage2/evaluation_templates_v1.yaml"
    )
    assert_template_registries_disjoint(train_templates, evaluation_templates)
    corruption_sha256 = canonical_json_sha256(
        {
            "algorithm": "generate_valid_graph_corruption",
            "max_attempts": 32,
            "rdkit_version": "2024.09.6",
        }
    )
    provenance = {
        "chembl_data_manifest": sha256_file(chembl_path),
        "fact_registry": registry.registry_sha256,
        "evaluation_template_registry": evaluation_templates.registry_sha256,
        "corruption_algorithm": corruption_sha256,
        "task_plan_config": canonical_json_sha256(
            {
                "schema_version": SCHEMA_VERSION,
                "execution_version": EXECUTION_VERSION,
                "split": "development",
                "fixed_data_seed": FIXED_DATA_SEED,
                "parser_version": PARSER_VERSION,
                "count_contract_version": COUNT_CONTRACT_VERSION,
                "count_contract_sha256": COUNT_CONTRACT_SHA256,
            }
        ),
        "count_contract": COUNT_CONTRACT_SHA256,
        "parser_contract": PARSER_CONTRACT_SHA256,
    }
    sources = []
    for record in records:
        canonical = record["canonical_smiles"]
        graph_result = build_molecular_graph(
            canonical, molecule_id="chembl_development", max_atoms=256
        )
        if not graph_result.ok or graph_result.graph is None:
            raise ValueError("materialized ChEMBL development graph is not rebuildable")
        corruption = generate_valid_graph_corruption(graph_result.graph)
        corrupted_smiles = (
            corruption.corrupted_graph.canonical_smiles
            if corruption.ok and corruption.corrupted_graph is not None
            else None
        )
        supervision = build_fact_supervision(
            correct_canonical_smiles=canonical,
            corrupted_canonical_smiles=corrupted_smiles,
            fact_registry=registry,
        )
        sources.append(
            MoleculeTaskSource(
                molecule_hash=record["molecule_hash"],
                scaffold_hash=record["scaffold_hash"],
                token_reference=f"molecule_hash:{record['molecule_hash']}",
                fact_targets=supervision.correct_targets,
                preference_available=supervision.preference_available,
                preference_fact_ids=supervision.changed_fact_ids,
                provenance_hashes=provenance,
            )
        )
    scheduled = schedule_epoch_tasks(
        sources,
        epoch=0,
        fact_registry=registry,
        template_registry=evaluation_templates,
        fixed_data_seed=FIXED_DATA_SEED,
    )
    task_records = [item.to_training_record() for item in scheduled]
    output = Path(output_dir).expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"immutable development task plan exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}.", dir=output.parent))
    try:
        shards = _write_task_shards(
            staging,
            epoch=0,
            records=task_records,
            shard_size=shard_size,
        )
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "execution_version": EXECUTION_VERSION,
            "artifact_type": "chembl_stage2_development_task_plan",
            "status": "pass",
            "split_role": "development_only",
            "fixed_data_seed": FIXED_DATA_SEED,
            "record_count": len(task_records),
            "assigned_task_counts": dict(
                sorted(Counter(item.assigned_task_type for item in scheduled).items())
            ),
            "effective_task_counts": dict(
                sorted(Counter(item.effective_task_type for item in scheduled).items())
            ),
            "preference_mask_count": sum(
                bool(record["preference_mask"]) for record in task_records
            ),
            "task_plan_sha256": canonical_json_sha256(task_records),
            "chembl_data_manifest_sha256": sha256_file(chembl_path),
            "fact_registry_sha256": registry.registry_sha256,
            "train_template_registry_sha256": train_templates.registry_sha256,
            "evaluation_template_registry_sha256": (
                evaluation_templates.registry_sha256
            ),
            "parser_version": PARSER_VERSION,
            "count_contract_version": COUNT_CONTRACT_VERSION,
            "count_contract_sha256": COUNT_CONTRACT_SHA256,
            "parser_contract_sha256": PARSER_CONTRACT_SHA256,
            "corruption_algorithm_sha256": corruption_sha256,
            "shards": shards,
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


def _validate_task_record(record: object) -> None:
    if not isinstance(record, dict) or set(record) != _TASK_RECORD_FIELDS:
        raise ValueError("formal task record field registry is invalid")
    provenance = record.get("provenance_hashes")
    if (
        not is_sha256(record.get("molecule_hash"))
        or not is_sha256(record.get("scaffold_hash"))
        or record.get("token_reference")
        != f"molecule_hash:{record.get('molecule_hash')}"
        or not isinstance(provenance, dict)
        or not provenance
        or any(not is_sha256(value) for value in provenance.values())
        or provenance.get("count_contract") != COUNT_CONTRACT_SHA256
        or provenance.get("parser_contract") != PARSER_CONTRACT_SHA256
    ):
        raise ValueError("formal task record identity or provenance is invalid")


def _load_task_shards(
    path: Path,
    *,
    shards: object,
    expected_count: int,
    expected_plan_sha256: str,
) -> tuple[dict, ...]:
    if not isinstance(shards, list):
        raise ValueError("formal task-plan shard registry is invalid")
    records = []
    for shard in shards:
        if not isinstance(shard, dict):
            raise ValueError("formal task-plan shard registry is invalid")
        shard_path = (path.parent / shard.get("path", "")).resolve()
        if (
            not shard_path.is_relative_to(path.parent)
            or not shard_path.is_file()
            or sha256_file(shard_path) != shard.get("sha256")
            or shard_path.stat().st_size != shard.get("size_bytes")
        ):
            raise ValueError("formal task-plan shard hash or size mismatch")
        try:
            payload = json.loads(shard_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as error:
            raise ValueError("formal task-plan shard is unreadable") from error
        if not isinstance(payload, list) or len(payload) != shard.get("record_count"):
            raise ValueError("formal task-plan shard count is invalid")
        for record in payload:
            _validate_task_record(record)
        records.extend(payload)
    if (
        len(records) != expected_count
        or canonical_json_sha256(records) != expected_plan_sha256
    ):
        raise ValueError("formal task-plan record count or hash mismatch")
    return tuple(records)


def load_formal_task_plan(
    manifest_path: str | Path,
    *,
    epoch: int,
) -> tuple[dict, ...]:
    path = Path(manifest_path).expanduser().resolve()
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError("formal task-plan manifest is unreadable") from error
    if (
        not isinstance(manifest, dict)
        or manifest.get("schema_version") != SCHEMA_VERSION
        or manifest.get("execution_version") != EXECUTION_VERSION
        or manifest.get("artifact_type") != "zinc_stage2_training_task_plans"
        or manifest.get("status") != "pass"
        or manifest.get("training_seed") != 42
        or manifest.get("epoch_count") != 3
        or manifest.get("parser_version") != PARSER_VERSION
        or manifest.get("count_contract_version") != COUNT_CONTRACT_VERSION
        or manifest.get("count_contract_sha256") != COUNT_CONTRACT_SHA256
        or manifest.get("parser_contract_sha256") != PARSER_CONTRACT_SHA256
        or not has_candidate_isolation_fields(manifest)
        or manifest.get("sealed_data_accessed") is not False
    ):
        raise ValueError("formal task-plan manifest identity is invalid")
    epoch_manifest = manifest.get("epochs", {}).get(str(epoch))
    if not isinstance(epoch_manifest, dict):
        raise ValueError("formal task-plan epoch is unavailable")
    if epoch_manifest.get("record_count") != manifest.get("record_count_per_epoch"):
        raise ValueError("formal task-plan epoch count is invalid")
    return _load_task_shards(
        path,
        shards=epoch_manifest.get("shards"),
        expected_count=epoch_manifest["record_count"],
        expected_plan_sha256=epoch_manifest.get("task_plan_sha256"),
    )


def load_development_task_plan(manifest_path: str | Path) -> tuple[dict, ...]:
    path = Path(manifest_path).expanduser().resolve()
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError("development task-plan manifest is unreadable") from error
    if (
        not isinstance(manifest, dict)
        or manifest.get("schema_version") != SCHEMA_VERSION
        or manifest.get("execution_version") != EXECUTION_VERSION
        or manifest.get("artifact_type")
        != "chembl_stage2_development_task_plan"
        or manifest.get("status") != "pass"
        or manifest.get("split_role") != "development_only"
        or manifest.get("parser_version") != PARSER_VERSION
        or manifest.get("count_contract_version") != COUNT_CONTRACT_VERSION
        or manifest.get("count_contract_sha256") != COUNT_CONTRACT_SHA256
        or manifest.get("parser_contract_sha256") != PARSER_CONTRACT_SHA256
        or not has_candidate_isolation_fields(manifest)
        or manifest.get("sealed_data_accessed") is not False
        or not is_sha256(manifest.get("evaluation_template_registry_sha256"))
    ):
        raise ValueError("development task-plan manifest identity is invalid")
    return _load_task_shards(
        path,
        shards=manifest.get("shards"),
        expected_count=manifest.get("record_count"),
        expected_plan_sha256=manifest.get("task_plan_sha256"),
    )
