from __future__ import annotations

import hashlib
import json
import os
import platform
from pathlib import Path
from typing import Any, Mapping

import torch

from .graph_encoder import sha256_file
from .stage1b_provenance import build_versions, source_git_commit
from .stage1b_v2_optimized_batch import Stage1BV2OptimizedCollator
from .stage1b_v2_optimized_data import Stage1BV2OptimizedShardDataset
from .stage1b_v2_evidence import (
    SealedStage1BShardDataset,
    build_seed_gate_evidence,
    collect_stage1b_v2_batch_single_equivalence,
    collect_stage1b_v2_model_equivalence,
    collect_stage1b_v2_structural_evidence,
    collect_stage1b_v2_token_hash,
    load_seed_gate_evidence,
    load_stage1b_v2_evaluation_model,
    save_seed_gate_evidence,
)
from .stage1b_v2_gate_protocol import (
    REGISTERED_SEEDS,
    calibrate_and_freeze_stage1b_v2_gates,
    evaluate_stage1b_v2_confirmatory_gates,
)
from .stage1b_v2_gates import configure_formal_determinism
from .stage1b_v2_training import _load_baseline


def _canonical_json(payload: Mapping[str, Any]) -> bytes:
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _config_sha256(config: Mapping[str, Any]) -> str:
    return hashlib.sha256(_canonical_json(config)).hexdigest()


def _environment(device: torch.device) -> dict[str, Any]:
    values = build_versions()
    values.update(
        {
            "cuda_runtime": str(torch.version.cuda),
            "device": (
                torch.cuda.get_device_name(device)
                if device.type == "cuda"
                else "cpu"
            ),
            "platform": platform.platform(),
        }
    )
    return values


def _development_dataset(config: Mapping[str, Any]) -> Stage1BV2OptimizedShardDataset:
    return Stage1BV2OptimizedShardDataset(
        config["data"]["processed_root"],
        split=config["data"]["calibration_split"],
    )


def _evaluation_inputs(
    config: Mapping[str, Any],
    *,
    dataset_role: str,
):
    development = _development_dataset(config)
    collator = Stage1BV2OptimizedCollator(
        development.descriptor_mean, development.descriptor_std
    )
    if dataset_role == "development_calibration_only":
        records = development
        manifest_path = development.root / "manifest.json"
    elif dataset_role == "sealed_confirmatory_only":
        records = SealedStage1BShardDataset(
            config["evaluation"]["sealed_data_root"]
        )
        manifest_path = records.root / "manifest.json"
    else:
        raise ValueError("unknown Stage 1B-v2 evaluation dataset role")
    return records, collator, manifest_path


def _constant_baseline(config: Mapping[str, Any]) -> dict[str, float]:
    root = Path(config["data"]["processed_root"])
    train = Stage1BV2OptimizedShardDataset(
        root, split=config["data"]["train_split"]
    )
    return _load_baseline(root, train.manifest)


def _formal_evidence_root(
    config: Mapping[str, Any], dataset_role: str
) -> Path:
    key = (
        "development_evidence_root"
        if dataset_role == "development_calibration_only"
        else "sealed_evidence_root"
        if dataset_role == "sealed_confirmatory_only"
        else None
    )
    if key is None:
        raise ValueError("unknown formal evidence role")
    return Path(config["evaluation"][key]).expanduser().resolve()


def _require_formal_output_path(
    config: Mapping[str, Any],
    *,
    dataset_role: str,
    seed: int,
    output_path: str | Path,
    artifact_kind: str,
) -> Path:
    root = _formal_evidence_root(config, dataset_role) / f"seed_{seed}"
    if artifact_kind == "evidence":
        expected = root / "evidence"
        allowed = {expected}
    elif artifact_kind == "cold_start":
        allowed = {root / "cold_start_1.json", root / "cold_start_2.json"}
    else:  # pragma: no cover - internal guard
        raise ValueError("unknown formal output artifact kind")
    destination = Path(output_path).expanduser().resolve()
    if destination not in allowed:
        choices = ", ".join(str(path) for path in sorted(allowed))
        raise ValueError(
            f"formal {artifact_kind} output path is locked; expected one of: {choices}"
        )
    return destination


def _write_content_addressed_json(path: Path, payload: Mapping[str, Any]) -> dict:
    if path.exists():
        raise FileExistsError(f"formal evaluation artifact already exists: {path}")
    base = dict(payload)
    base.pop("artifact_sha256", None)
    digest = hashlib.sha256(_canonical_json(base)).hexdigest()
    artifact = dict(base)
    artifact["artifact_sha256"] = digest
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(artifact, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)
    return artifact


def _read_content_addressed_json(path: str | Path) -> dict[str, Any]:
    source = Path(path).expanduser().resolve()
    artifact = json.loads(source.read_text(encoding="utf-8"))
    recorded = artifact.pop("artifact_sha256", None)
    actual = hashlib.sha256(_canonical_json(artifact)).hexdigest()
    if recorded != actual:
        raise ValueError(f"content-addressed artifact SHA256 mismatch: {source}")
    artifact["artifact_sha256"] = actual
    return artifact


def run_stage1b_v2_cold_start_hash(
    config: Mapping[str, Any],
    *,
    seed: int,
    dataset_role: str,
    output_path: str | Path,
    device: torch.device,
) -> dict[str, Any]:
    determinism = configure_formal_determinism()
    if str(config["evaluation"]["precision"]) != "float32":
        raise ValueError("formal evidence precision must be float32")
    records, collator, data_manifest_path = _evaluation_inputs(
        config, dataset_role=dataset_role
    )
    model, checkpoint_manifest, checkpoint_path = load_stage1b_v2_evaluation_model(
        config, seed=seed, device=device
    )
    token_hash = collect_stage1b_v2_token_hash(
        model.token_model,
        records,
        collator=collator,
        device=device,
        batch_size=int(config["evaluation"]["batch_size"]),
    )
    destination = _require_formal_output_path(
        config,
        dataset_role=dataset_role,
        seed=seed,
        output_path=output_path,
        artifact_kind="cold_start",
    )
    payload = {
        "schema_version": 1,
        "stage": "route_b_stage1b_v2_cold_start_token_hash",
        "seed": seed,
        "dataset_role": dataset_role,
        "sample_count": len(records),
        "token_content_sha256": token_hash,
        "checkpoint_manifest": str(checkpoint_path),
        "checkpoint_manifest_sha256": sha256_file(checkpoint_path),
        "bridge_sha256": checkpoint_manifest["bridge_sha256"],
        "data_manifest_sha256": sha256_file(data_manifest_path),
        "config_sha256": _config_sha256(config),
        "source_git_commit": source_git_commit(),
        "determinism": determinism,
        "environment": _environment(device),
    }
    return _write_content_addressed_json(destination, payload)


def _validated_hash_receipts(
    paths: tuple[str | Path, str | Path],
    *,
    seed: int,
    dataset_role: str,
    checkpoint_manifest_sha256: str,
    data_manifest_sha256: str,
    config_sha256: str,
    source_commit: str,
) -> tuple[str, str]:
    receipts = tuple(_read_content_addressed_json(path) for path in paths)
    hashes = []
    for receipt in receipts:
        if receipt.get("stage") != "route_b_stage1b_v2_cold_start_token_hash":
            raise ValueError("cold-start receipt has the wrong stage")
        expected = {
            "seed": seed,
            "dataset_role": dataset_role,
            "checkpoint_manifest_sha256": checkpoint_manifest_sha256,
            "data_manifest_sha256": data_manifest_sha256,
            "config_sha256": config_sha256,
            "source_git_commit": source_commit,
        }
        for key, value in expected.items():
            if receipt.get(key) != value:
                raise ValueError(f"cold-start receipt {key} mismatch")
        hashes.append(str(receipt["token_content_sha256"]))
    return hashes[0], hashes[1]


def run_stage1b_v2_seed_evidence(
    config: Mapping[str, Any],
    gate_config: Mapping[str, Any],
    *,
    seed: int,
    dataset_role: str,
    cold_start_receipts: tuple[str | Path, str | Path],
    output_dir: str | Path,
    device: torch.device,
) -> dict[str, Any]:
    if device.type != "cuda":
        raise RuntimeError("formal CPU-vs-CUDA evidence collection requires CUDA")
    determinism = configure_formal_determinism()
    records, collator, data_manifest_path = _evaluation_inputs(
        config, dataset_role=dataset_role
    )
    model, checkpoint_manifest, checkpoint_path = load_stage1b_v2_evaluation_model(
        config, seed=seed, device=device
    )
    checkpoint_manifest_sha256 = sha256_file(checkpoint_path)
    data_manifest_sha256 = sha256_file(data_manifest_path)
    config_sha256 = _config_sha256(config)
    current_source_commit = source_git_commit()
    cold_hashes = _validated_hash_receipts(
        cold_start_receipts,
        seed=seed,
        dataset_role=dataset_role,
        checkpoint_manifest_sha256=checkpoint_manifest_sha256,
        data_manifest_sha256=data_manifest_sha256,
        config_sha256=config_sha256,
        source_commit=current_source_commit,
    )
    structural = collect_stage1b_v2_structural_evidence(
        model,
        records,
        collator=collator,
        dataset_role=dataset_role,
        constant_baseline=_constant_baseline(config),
        device=device,
        batch_size=int(config["evaluation"]["batch_size"]),
        assignment_config=gate_config["assignment"],
        counterfactual_variant_batch_size=int(
            config["evaluation"]["counterfactual_variant_batch_size"]
        ),
        statistics_config=gate_config["statistics"],
    )
    batch_single = collect_stage1b_v2_batch_single_equivalence(
        model=model.token_model,
        records=records,
        collator=collator,
        device=device,
        batch_size=int(config["evaluation"]["batch_size"]),
        epsilon=float(gate_config["statistics"]["relative_error_epsilon"]),
    )
    cpu_model, cpu_manifest, cpu_checkpoint_path = load_stage1b_v2_evaluation_model(
        config, seed=seed, device=torch.device("cpu")
    )
    if sha256_file(cpu_checkpoint_path) != checkpoint_manifest_sha256 or (
        cpu_manifest["bridge_sha256"] != checkpoint_manifest["bridge_sha256"]
    ):
        raise RuntimeError("CPU and CUDA models do not share checkpoint provenance")
    cpu_cuda = collect_stage1b_v2_model_equivalence(
        reference_model=cpu_model.token_model,
        candidate_model=model.token_model,
        records=records,
        collator=collator,
        reference_device=torch.device("cpu"),
        candidate_device=device,
        batch_size=int(config["evaluation"]["batch_size"]),
        comparison_name="cpu_cuda",
        epsilon=float(gate_config["statistics"]["relative_error_epsilon"]),
    )
    evidence = build_seed_gate_evidence(
        seed=seed,
        structural=structural,
        equivalence={"cpu_cuda": cpu_cuda, "batch_single": batch_single},
        cold_start_hashes=cold_hashes,
    )
    destination = _require_formal_output_path(
        config,
        dataset_role=dataset_role,
        seed=seed,
        output_path=output_dir,
        artifact_kind="evidence",
    )
    artifact = save_seed_gate_evidence(
        destination,
        evidence,
        provenance={
            "checkpoint_manifest": str(checkpoint_path),
            "checkpoint_manifest_sha256": checkpoint_manifest_sha256,
            "bridge_sha256": checkpoint_manifest["bridge_sha256"],
            "heads_sha256": checkpoint_manifest["heads_sha256"],
            "data_manifest": str(data_manifest_path),
            "data_manifest_sha256": data_manifest_sha256,
            "config_sha256": config_sha256,
            "gate_config_sha256": _config_sha256(gate_config),
            "source_git_commit": current_source_commit,
            "determinism": determinism,
            "environment": _environment(device),
            "token_content_sha256": structural.token_content_sha256,
        },
    )
    return artifact.manifest


def freeze_stage1b_v2_calibration_gates(
    config: Mapping[str, Any],
    gate_config: Mapping[str, Any],
    *,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    root = Path(config["evaluation"]["development_evidence_root"])
    evidence = {}
    manifests = {}
    shared_provenance = None
    for seed in REGISTERED_SEEDS:
        item, manifest = load_seed_gate_evidence(
            root / f"seed_{seed}" / "evidence" / "manifest.json",
            expected_role="development_calibration_only",
            expected_seed=seed,
        )
        evidence[seed] = item
        seed_shared = {
            key: manifest["provenance"][key]
            for key in (
                "data_manifest_sha256",
                "config_sha256",
                "gate_config_sha256",
                "source_git_commit",
            )
        }
        if shared_provenance is None:
            shared_provenance = seed_shared
        elif seed_shared != shared_provenance:
            raise RuntimeError("calibration seed evidence provenance differs")
        manifests[str(seed)] = {
            "manifest_sha256": sha256_file(
                root / f"seed_{seed}" / "evidence" / "manifest.json"
            ),
            "checkpoint_manifest_sha256": manifest["provenance"][
                "checkpoint_manifest_sha256"
            ],
            "data_manifest_sha256": manifest["provenance"][
                "data_manifest_sha256"
            ],
        }
    destination = output_path or config["evaluation"]["frozen_gate_artifact"]
    return calibrate_and_freeze_stage1b_v2_gates(
        evidence,
        gate_config=gate_config,
        output_path=destination,
        provenance={
            "source_git_commit": source_git_commit(),
            "config_sha256": _config_sha256(config),
            "gate_config_sha256": _config_sha256(gate_config),
            "seed_evidence": manifests,
        },
    )


def assess_stage1b_v2_sealed_evidence(
    config: Mapping[str, Any],
    gate_config: Mapping[str, Any],
    *,
    gate_artifact_path: str | Path | None = None,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    root = Path(config["evaluation"]["sealed_evidence_root"])
    evidence = {}
    shared_provenance = None
    for seed in REGISTERED_SEEDS:
        item, manifest = load_seed_gate_evidence(
            root / f"seed_{seed}" / "evidence" / "manifest.json",
            expected_role="sealed_confirmatory_only",
            expected_seed=seed,
        )
        seed_shared = {
            key: manifest["provenance"][key]
            for key in (
                "data_manifest_sha256",
                "config_sha256",
                "gate_config_sha256",
                "source_git_commit",
            )
        }
        if shared_provenance is None:
            shared_provenance = seed_shared
        elif seed_shared != shared_provenance:
            raise RuntimeError("sealed seed evidence provenance differs")
        evidence[seed] = item
    gate_path = Path(
        gate_artifact_path or config["evaluation"]["frozen_gate_artifact"]
    )
    gate_artifact = json.loads(gate_path.read_text(encoding="utf-8"))
    report = evaluate_stage1b_v2_confirmatory_gates(
        evidence,
        frozen_gate_artifact=gate_path,
        expected_artifact_sha256=gate_artifact["artifact_sha256"],
        gate_config=gate_config,
    )
    report["source_git_commit"] = source_git_commit()
    report["config_sha256"] = _config_sha256(config)
    destination = Path(output_path or config["evaluation"]["sealed_report"])
    return _write_content_addressed_json(destination.resolve(), report)
