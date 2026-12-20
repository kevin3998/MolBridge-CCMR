"""Task-independent schema-7 molecular-token cache attestations."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from collections import Counter
from pathlib import Path
from typing import Mapping, Sequence

from .hashing import canonical_json_sha256, is_sha256, sha256_file
from .provenance import CANDIDATE_ISOLATION_FIELDS, has_candidate_isolation_fields
from .schemas import STRUCTURED_FACTS_EXECUTION_VERSION, STRUCTURED_FACTS_SCHEMA_VERSION
from .token_cache import load_token_cache_shard, write_token_cache_shard


_STRUCTURE_PROVENANCE = {
    "stage1a_sha256",
    "stage1b_sha256",
    "structure_split_sha256",
    "corruption_plan_sha256",
}


def required_structured_corrupt_identities(
    task_records: Sequence[Mapping], *, pool_identities: set[str] | frozenset[str]
) -> frozenset[str]:
    pool = frozenset(pool_identities)
    if any(not is_sha256(identity) for identity in pool):
        raise ValueError("structured cache pool identities are invalid")
    required = {
        record.get("molecule_hash")
        for record in task_records
        if record.get("preference_mask") is True
        and record.get("molecule_hash") in pool
    }
    if any(not is_sha256(identity) for identity in required):
        raise ValueError("structured preference identity is invalid")
    return frozenset(required)


def load_structured_cache_task_records(
    *,
    formal_task_plan_manifest_path: str | Path,
    proxy_task_plan_manifest_path: str | Path | None = None,
) -> tuple[dict, ...]:
    """Collect every formal and model-selection task that can require a variant."""

    from .structured_task_artifacts import (
        load_structured_proxy_task_epoch,
        load_structured_proxy_validation_tasks,
        load_structured_task_epoch,
    )

    records: list[dict] = []
    for epoch in range(3):
        _manifest, epoch_records = load_structured_task_epoch(
            formal_task_plan_manifest_path, epoch=epoch
        )
        records.extend(epoch_records)
    if proxy_task_plan_manifest_path is not None:
        for epoch in range(2):
            _manifest, epoch_records = load_structured_proxy_task_epoch(
                proxy_task_plan_manifest_path, epoch=epoch
            )
            records.extend(epoch_records)
        _manifest, validation_records = load_structured_proxy_validation_tasks(
            proxy_task_plan_manifest_path
        )
        records.extend(validation_records)
    return tuple(records)


def _read(path: Path) -> dict:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError("structured token-cache manifest is unreadable") from error
    if not isinstance(payload, dict):
        raise ValueError("structured token-cache manifest must be one object")
    return payload


def _inspect_shards(
    root: Path, manifest: Mapping
) -> tuple[tuple[tuple[str, int], ...], Counter[str]]:
    identities = []
    counts: Counter[str] = Counter()
    for shard in manifest.get("shards", []):
        relative = shard.get("path")
        path = (root / relative).resolve() if isinstance(relative, str) else root
        if (
            not isinstance(relative, str)
            or not path.is_relative_to(root)
            or not path.is_file()
            or path.stat().st_size != shard.get("size_bytes")
            or sha256_file(path) != shard.get("sha256")
        ):
            raise ValueError("structured token-cache shard hash or size mismatch")
        payload = load_token_cache_shard(path)
        if payload["tokens"].shape[0] != shard.get("record_count"):
            raise ValueError("structured token-cache shard record count mismatch")
        for row, variant in zip(payload["molecule_hash"], payload["variant_id"]):
            identity = bytes(row.tolist()).hex()
            value = int(variant)
            identities.append((identity, value))
            counts[str(value)] += 1
    if len(set(identities)) != len(identities):
        raise ValueError("structured token cache contains duplicate variants")
    molecules = {identity for identity, _variant in identities}
    correct = {identity for identity, variant in identities if variant == 0}
    if molecules != correct:
        raise ValueError("structured token cache lacks a correct variant")
    return tuple(identities), counts


def load_structured_token_cache(manifest_path: str | Path) -> dict:
    path = Path(manifest_path).expanduser().resolve()
    manifest = _read(path)
    if manifest.get("schema_version") != STRUCTURED_FACTS_SCHEMA_VERSION:
        raise ValueError("structured token-cache loader requires schema 7")
    provenance = manifest.get("provenance")
    if (
        manifest.get("execution_version") != STRUCTURED_FACTS_EXECUTION_VERSION
        or manifest.get("artifact_type") != "stage2_structured_molecular_token_cache"
        or manifest.get("status") != "pass"
        or manifest.get("selected_seed") != 42
        or manifest.get("nonfinite_count") != 0
        or manifest.get("sealed_data_accessed") is not False
        or not has_candidate_isolation_fields(manifest)
        or not isinstance(provenance, dict)
        or set(provenance) != _STRUCTURE_PROVENANCE
        or any(not is_sha256(value) for value in provenance.values())
        or "task_plan" in json.dumps(manifest)
    ):
        raise ValueError("structured token-cache identity or provenance is invalid")
    identities, counts = _inspect_shards(path.parent, manifest)
    if (
        len(identities) != manifest.get("record_count")
        or len({identity for identity, _variant in identities})
        != manifest.get("molecule_count")
        or dict(sorted(counts.items())) != manifest.get("variant_counts")
        or canonical_json_sha256(identities) != manifest.get("identity_sha256")
    ):
        raise ValueError("structured token-cache aggregate counts are invalid")
    return manifest


def reattest_structured_token_cache(
    *, source_manifest_path: str | Path, output_dir: str | Path
) -> dict:
    source_path = Path(source_manifest_path).expanduser().resolve()
    source = _read(source_path)
    provenance = source.get("provenance")
    if (
        source.get("schema_version") not in {3, 5, 6}
        or source.get("sealed_data_accessed") is not False
        or source.get("nonfinite_count") != 0
        or not isinstance(provenance, dict)
    ):
        raise ValueError("source cache cannot be re-attested for structured facts")
    identities, counts = _inspect_shards(source_path.parent, source)
    source_sha256 = sha256_file(source_path)
    normalized_provenance = {
        "stage1a_sha256": provenance.get("stage1a_sha256")
        or provenance.get("stage1a_encoder_sha256"),
        "stage1b_sha256": provenance.get("stage1b_sha256")
        or provenance.get("selected_checkpoint_manifest_sha256"),
        "structure_split_sha256": provenance.get("structure_split_sha256")
        or provenance.get("zinc_index_manifest_sha256")
        or provenance.get("chembl_data_manifest_sha256"),
        "corruption_plan_sha256": provenance.get("corruption_plan_sha256")
        or provenance.get("corruption_algorithm_sha256")
        or canonical_json_sha256(
            {
                "source_cache_manifest_sha256": source_sha256,
                "corrupt_identities": sorted(
                    identity for identity, variant in identities if variant == 1
                ),
            }
        ),
    }
    if any(not is_sha256(value) for value in normalized_provenance.values()):
        raise ValueError("source cache lacks strict Stage 1/structure provenance")
    output = Path(output_dir).expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"immutable structured token cache exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}.", dir=output.parent))
    try:
        shards = []
        for shard in source.get("shards", []):
            source_shard = (source_path.parent / shard["path"]).resolve()
            destination = staging / shard["path"]
            destination.parent.mkdir(parents=True, exist_ok=True)
            os.link(source_shard, destination)
            shards.append(dict(shard))
        manifest = {
            "schema_version": STRUCTURED_FACTS_SCHEMA_VERSION,
            "execution_version": STRUCTURED_FACTS_EXECUTION_VERSION,
            "artifact_type": "stage2_structured_molecular_token_cache",
            "status": "pass",
            "formal": bool(source.get("formal", False)),
            "selected_seed": 42,
            "split_role": source.get("split_role"),
            "source_cache_manifest_sha256": source_sha256,
            "record_count": len(identities),
            "molecule_count": len({identity for identity, _variant in identities}),
            "variant_counts": dict(sorted(counts.items())),
            "identity_sha256": canonical_json_sha256(identities),
            "nonfinite_count": 0,
            "shards": shards,
            "provenance": {
                key: normalized_provenance[key] for key in sorted(_STRUCTURE_PROVENANCE)
            },
            **CANDIDATE_ISOLATION_FIELDS,
            "sealed_data_accessed": False,
        }
        (staging / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        load_structured_token_cache(staging / "manifest.json")
        staging.replace(output)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return manifest


def validate_structured_preference_variants(
    manifest_path: str | Path, task_records: Sequence[Mapping]
) -> None:
    path = Path(manifest_path).expanduser().resolve()
    manifest = load_structured_token_cache(path)
    identities, _counts = _inspect_shards(path.parent, manifest)
    corrupt = {identity for identity, variant in identities if variant == 1}
    required = {
        record.get("molecule_hash")
        for record in task_records
        if record.get("preference_mask") is True
    }
    if any(not is_sha256(value) for value in required) or not required.issubset(corrupt):
        raise ValueError("structured task plan has a missing corrupt cache variant")


def extend_structured_token_cache(
    *,
    base_manifest_path: str | Path,
    additional_shard_paths: Sequence[str | Path],
    required_corrupt_identities: set[str] | frozenset[str],
    output_dir: str | Path,
) -> dict:
    """Publish a cache that reuses a base and adds exactly its missing corrupt rows."""

    base_path = Path(base_manifest_path).expanduser().resolve()
    base = load_structured_token_cache(base_path)
    base_identities, base_counts = _inspect_shards(base_path.parent, base)
    required = frozenset(required_corrupt_identities)
    correct = {identity for identity, variant in base_identities if variant == 0}
    present_corrupt = {
        identity for identity, variant in base_identities if variant == 1
    }
    if (
        not required
        or any(not is_sha256(identity) for identity in required)
        or not required.issubset(correct)
    ):
        raise ValueError("structured cache extension required identities are invalid")
    missing = required - present_corrupt
    additions = []
    descriptors = []
    for raw_path in additional_shard_paths:
        path = Path(raw_path).expanduser().resolve()
        if not path.is_file():
            raise ValueError("structured cache extension shard is missing")
        payload = load_token_cache_shard(path)
        shard_identities = []
        for row, variant in zip(payload["molecule_hash"], payload["variant_id"]):
            identity = bytes(row.tolist()).hex()
            value = int(variant)
            if value != 1:
                raise ValueError("structured cache extension accepts corrupt variants only")
            shard_identities.append((identity, value))
        additions.extend(shard_identities)
        descriptors.append(
            {
                "path": path.name,
                "sha256": sha256_file(path),
                "size_bytes": path.stat().st_size,
                "record_count": len(shard_identities),
                "variant_counts": {"1": len(shard_identities)},
                "source_path": path,
            }
        )
    added_set = {identity for identity, _variant in additions}
    if len(added_set) != len(additions) or added_set != missing:
        raise ValueError(
            "structured cache extension must contain each missing-only corrupt variant"
        )

    output = Path(output_dir).expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"immutable structured token cache exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}.", dir=output.parent))
    try:
        shards = []
        for shard in base["shards"]:
            source = (base_path.parent / shard["path"]).resolve()
            destination = staging / shard["path"]
            if destination.exists():
                raise ValueError("structured base cache contains duplicate shard names")
            os.link(source, destination)
            shards.append(dict(shard))
        for descriptor in descriptors:
            destination = staging / descriptor["path"]
            if destination.exists():
                raise ValueError("structured extension shard collides with the base cache")
            os.link(descriptor["source_path"], destination)
            shards.append(
                {key: value for key, value in descriptor.items() if key != "source_path"}
            )
        identities = tuple(base_identities) + tuple(additions)
        counts = Counter(base_counts)
        counts.update({"1": len(additions)})
        provenance = dict(base["provenance"])
        provenance["corruption_plan_sha256"] = canonical_json_sha256(
            {
                "algorithm": "structured_missing_corrupt_extension_v1",
                "base_cache_manifest_sha256": sha256_file(base_path),
                "required_corrupt_identities": sorted(required),
            }
        )
        manifest = {
            "schema_version": STRUCTURED_FACTS_SCHEMA_VERSION,
            "execution_version": STRUCTURED_FACTS_EXECUTION_VERSION,
            "artifact_type": "stage2_structured_molecular_token_cache",
            "status": "pass",
            "formal": bool(base.get("formal", False)),
            "selected_seed": 42,
            "split_role": base["split_role"],
            "source_cache_manifest_sha256": sha256_file(base_path),
            "record_count": len(identities),
            "molecule_count": len(correct),
            "variant_counts": dict(sorted(counts.items())),
            "identity_sha256": canonical_json_sha256(identities),
            "nonfinite_count": 0,
            "shards": shards,
            "provenance": provenance,
            **CANDIDATE_ISOLATION_FIELDS,
            "sealed_data_accessed": False,
        }
        (staging / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        load_structured_token_cache(staging / "manifest.json")
        staging.replace(output)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return manifest


def build_structured_chembl_training_token_cache(
    *,
    config: Mapping,
    entry_manifest_path: str | Path,
    checkpoint_root: str | Path,
    chembl_training_manifest_path: str | Path,
    task_plan_manifest_path: str | Path,
    proxy_task_plan_manifest_path: str | Path | None = None,
    base_cache_manifest_path: str | Path,
    output_dir: str | Path,
    batch_size: int = 64,
    device: str = "cpu",
) -> dict:
    """Reuse 160k correct tokens and encode only newly scheduled corrupt variants."""

    import torch

    from ..graph_builder import build_molecular_graph
    from ..graph_corruption import generate_valid_graph_corruption
    from .formal_cache import _encode_graphs
    from .formal_tasks import build_fact_supervision
    from .stage1b_selected import load_conditional_stage1b_encoder
    from .targeted_data import load_targeted_chembl_training_records

    if batch_size <= 0:
        raise ValueError("structured cache batch size must be positive")
    base_path = Path(base_cache_manifest_path).expanduser().resolve()
    base = load_structured_token_cache(base_path)
    if (
        base.get("formal") is not True
        or base.get("split_role") != "chembl_training"
        or base.get("molecule_count") != 160_000
    ):
        raise ValueError("structured ChEMBL base cache is not formal 160k evidence")
    chembl_path = Path(chembl_training_manifest_path).expanduser().resolve()
    records = load_targeted_chembl_training_records(chembl_path)
    if len(records) != 160_000:
        raise ValueError("structured ChEMBL training pool must contain 160000 records")
    by_hash = {record["molecule_hash"]: record for record in records}
    if len(by_hash) != len(records):
        raise ValueError("structured ChEMBL pool contains duplicate identities")
    task_records = load_structured_cache_task_records(
        formal_task_plan_manifest_path=task_plan_manifest_path,
        proxy_task_plan_manifest_path=proxy_task_plan_manifest_path,
    )
    required = required_structured_corrupt_identities(
        task_records, pool_identities=set(by_hash)
    )
    base_identities, _counts = _inspect_shards(base_path.parent, base)
    present = {identity for identity, variant in base_identities if variant == 1}
    missing = sorted(required - present)
    output_parent = Path(output_dir).expanduser().resolve().parent
    output_parent.mkdir(parents=True, exist_ok=True)
    additional_root = Path(
        tempfile.mkdtemp(prefix=".structured-corrupt-shards.", dir=output_parent)
    )
    try:
        additional_shards = []
        if missing:
            selected = load_conditional_stage1b_encoder(
                config,
                entry_manifest_path=entry_manifest_path,
                checkpoint_root=checkpoint_root,
                device=device,
            )
            if selected.status != "pass":
                return {"status": "blocked", "reason": selected.reason}
            if (
                selected.attestation is None
                or selected.attestation.strict_loaded is not True
                or selected.selected_manifest is None
            ):
                raise ValueError("structured cache requires a strict-loaded Stage 1B encoder")
            entry = dict(selected.selected_manifest)
            candidate = entry.get("checkpoint_candidates", {}).get("42", {})
            common = entry.get("common_checkpoint_provenance", {})
            if (
                entry.get("selected_seed") != 42
                or base["provenance"].get("stage1a_sha256") != common.get("encoder_sha256")
                or base["provenance"].get("stage1b_sha256")
                != candidate.get("checkpoint_manifest_sha256")
            ):
                raise ValueError("structured base cache uses a different Stage 1 encoder")
            required_facts: dict[str, set[str]] = {}
            for task in task_records:
                identity = task.get("molecule_hash")
                if identity in missing and task.get("preference_mask") is True:
                    required_facts.setdefault(identity, set()).update(task["fact_ids"])
            prepared = []
            for identity in missing:
                record = by_hash[identity]
                graph_result = build_molecular_graph(
                    record["canonical_smiles"],
                    molecule_id="chembl_structured_training",
                    max_atoms=256,
                )
                if not graph_result.ok or graph_result.graph is None:
                    raise ValueError("structured ChEMBL graph cannot be rebuilt")
                corruption = generate_valid_graph_corruption(graph_result.graph)
                if not corruption.ok or corruption.corrupted_graph is None:
                    raise ValueError("scheduled structured preference lacks a corruption")
                supervision = build_fact_supervision(
                    correct_canonical_smiles=graph_result.graph.canonical_smiles,
                    corrupted_canonical_smiles=corruption.corrupted_graph.canonical_smiles,
                )
                if (
                    not supervision.preference_available
                    or not required_facts[identity].issubset(supervision.changed_fact_ids)
                ):
                    raise ValueError("scheduled structured preference fact is not changed")
                prepared.append((identity, corruption.corrupted_graph))
            for start in range(0, len(prepared), batch_size):
                batch = prepared[start : start + batch_size]
                tokens = _encode_graphs(
                    selected, [item[1] for item in batch], device=device
                ).to(dtype=torch.float32)
                shard = write_token_cache_shard(
                    additional_root,
                    tokens=tokens,
                    molecule_hashes=[item[0] for item in batch],
                    variant_ids=torch.ones(len(batch), dtype=torch.int8),
                )
                additional_shards.append(shard.path)
        result = extend_structured_token_cache(
            base_manifest_path=base_path,
            additional_shard_paths=additional_shards,
            required_corrupt_identities=required,
            output_dir=output_dir,
        )
        validate_structured_preference_variants(
            Path(output_dir).expanduser().resolve() / "manifest.json",
            [
                record
                for record in task_records
                if record.get("molecule_hash") in by_hash
            ],
        )
        return result
    finally:
        shutil.rmtree(additional_root, ignore_errors=True)
