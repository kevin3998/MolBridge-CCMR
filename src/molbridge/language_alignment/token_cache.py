"""Strict tensor-only, content-addressed molecular token cache."""

from __future__ import annotations

import json
import re
import tempfile
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Sequence

import torch
from torch import Tensor

from .hashing import is_sha256, sha256_file
from .provenance import validate_stage1b_selected_manifest
from .schemas import EXECUTION_VERSION, STAGE2_SCHEMA_VERSION


_SHARD_PATTERN = re.compile(r"^sha256-([0-9a-f]{64})\.pt$")
_SHARD_KEYS = {"tokens", "molecule_hash", "variant_id"}


@dataclass(frozen=True)
class CacheProvenance:
    stage1a_encoder_sha256: str
    stage1b_selected_manifest_sha256: str
    stage1b_bridge_sha256: str
    stage1b_heads_sha256: str
    data_sha256: str
    split_sha256: str
    fact_registry_sha256: str
    train_template_sha256: str
    task_plan_sha256: str
    environment_sha256: str
    code_sha256: str
    rdkit_version: str
    ogb_version: str
    torch_version: str

    def validate(self) -> None:
        payload = asdict(self)
        for field, value in payload.items():
            if field.endswith("_sha256") and not is_sha256(value):
                raise ValueError(f"cache provenance {field} is not a SHA256")
        for field in ("rdkit_version", "ogb_version", "torch_version"):
            if not payload[field]:
                raise ValueError(f"cache provenance {field} is empty")


@dataclass(frozen=True)
class TokenCacheShard:
    path: Path
    sha256: str
    record_count: int
    variant_counts: dict[str, int]


@dataclass(frozen=True)
class Stage1BEncoderAttestation:
    selected_checkpoint_manifest: Path
    selected_checkpoint_manifest_sha256: str
    strict_loaded: bool


def _hash_tensor(hashes: Sequence[str]) -> Tensor:
    if any(not is_sha256(value) for value in hashes):
        raise ValueError("molecule hashes must be 64 hexadecimal characters")
    return torch.tensor(
        [list(bytes.fromhex(value)) for value in hashes],
        dtype=torch.uint8,
    )


def _validate_payload(payload: dict[str, Tensor]) -> None:
    if set(payload) != _SHARD_KEYS:
        raise ValueError(f"token cache shard keys must be exactly {sorted(_SHARD_KEYS)}")
    tokens = payload["tokens"]
    hashes = payload["molecule_hash"]
    variants = payload["variant_id"]
    if tokens.dtype != torch.float32:
        raise ValueError("token cache tokens must be float32")
    if tokens.ndim != 3 or tokens.shape[1:] != (16, 768):
        raise ValueError("token cache tokens must have shape [N,16,768]")
    if not torch.isfinite(tokens).all():
        raise ValueError("token cache tokens must be finite")
    if hashes.dtype != torch.uint8 or hashes.shape != (tokens.shape[0], 32):
        raise ValueError("token cache molecule_hash must be uint8 [N,32]")
    if variants.dtype != torch.int8 or variants.shape != (tokens.shape[0],):
        raise ValueError("token cache variant_id must be int8 [N]")
    if not torch.all((variants == 0) | (variants == 1)):
        raise ValueError("token cache variant IDs must be 0 or 1")


def write_token_cache_shard(
    output_dir: str | Path,
    *,
    tokens: Tensor,
    molecule_hashes: Sequence[str],
    variant_ids: Tensor,
) -> TokenCacheShard:
    hashes = _hash_tensor(molecule_hashes)
    payload = {
        "tokens": tokens.detach().cpu(),
        "molecule_hash": hashes,
        "variant_id": variant_ids.detach().cpu(),
    }
    _validate_payload(payload)
    if len(molecule_hashes) != tokens.shape[0]:
        raise ValueError("token cache hash count does not match token count")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=output,
        prefix=".stage2-shard-",
        suffix=".pt.tmp",
        delete=False,
    ) as handle:
        temporary = Path(handle.name)
    try:
        torch.save(payload, temporary)
        digest = sha256_file(temporary)
        final_path = output / f"sha256-{digest}.pt"
        if final_path.exists():
            if sha256_file(final_path) != digest:
                raise ValueError("existing content-addressed shard hash mismatch")
            temporary.unlink()
        else:
            temporary.replace(final_path)
    finally:
        if temporary.exists():
            temporary.unlink()
    counts = Counter(str(int(value)) for value in payload["variant_id"].tolist())
    return TokenCacheShard(
        path=final_path,
        sha256=digest,
        record_count=tokens.shape[0],
        variant_counts=dict(sorted(counts.items())),
    )


def load_token_cache_shard(
    path: str | Path,
    *,
    mmap: bool = False,
) -> dict[str, Tensor]:
    shard = Path(path)
    match = _SHARD_PATTERN.fullmatch(shard.name)
    if match is None or sha256_file(shard) != match.group(1):
        raise ValueError("token cache shard SHA256 does not match its filename")
    payload = torch.load(
        shard,
        map_location="cpu",
        weights_only=True,
        mmap=mmap,
    )
    if not isinstance(payload, dict) or not all(
        isinstance(value, Tensor) for value in payload.values()
    ):
        raise ValueError("token cache shard must contain only tensors")
    _validate_payload(payload)
    return payload


def _write_cache(
    output_dir: str | Path,
    *,
    batches: Iterable[tuple[Tensor, Sequence[str], Tensor]],
    provenance: CacheProvenance,
    formal: bool,
    source: str,
) -> dict:
    provenance.validate()
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    shards = []
    total_records = 0
    variant_counts: Counter[str] = Counter()
    for tokens, hashes, variants in batches:
        shard = write_token_cache_shard(
            output,
            tokens=tokens,
            molecule_hashes=hashes,
            variant_ids=variants,
        )
        shards.append(
            {
                "path": shard.path.name,
                "sha256": shard.sha256,
                "record_count": shard.record_count,
                "variant_counts": shard.variant_counts,
            }
        )
        total_records += shard.record_count
        variant_counts.update(shard.variant_counts)
    manifest = {
        "schema_version": STAGE2_SCHEMA_VERSION,
        "execution_version": EXECUTION_VERSION,
        "formal": formal,
        "source": source,
        "record_count": total_records,
        "variant_counts": dict(sorted(variant_counts.items())),
        "nonfinite_count": 0,
        "shards": shards,
        "provenance": asdict(provenance),
        "candidate_library_accessed": False,
        "sealed_data_accessed": False,
    }
    temporary = output / ".manifest.json.tmp"
    temporary.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(output / "manifest.json")
    return manifest


def write_synthetic_token_cache(
    output_dir: str | Path,
    *,
    batches: Iterable[tuple[Tensor, Sequence[str], Tensor]],
    provenance: CacheProvenance,
) -> dict:
    return _write_cache(
        output_dir,
        batches=batches,
        provenance=provenance,
        formal=False,
        source="synthetic_nonbenchmark",
    )


def build_formal_token_cache(
    output_dir: str | Path,
    *,
    selected_manifest_path: str | Path,
    batches: Iterable[tuple[Tensor, Sequence[str], Tensor]],
    provenance: CacheProvenance,
    encoder_attestation: Stage1BEncoderAttestation | None = None,
) -> dict:
    validation = validate_stage1b_selected_manifest(selected_manifest_path)
    if validation.status != "pass":
        return {"status": "blocked", "reason": validation.reason}
    if (
        encoder_attestation is None
        or encoder_attestation.strict_loaded is not True
        or encoder_attestation.selected_checkpoint_manifest
        != validation.selected_checkpoint_manifest
        or encoder_attestation.selected_checkpoint_manifest_sha256
        != validation.manifest["selected_checkpoint_manifest_sha256"]
    ):
        raise ValueError(
            "formal cache requires an attested strict-loaded Stage 1B selected encoder"
        )
    provenance.validate()
    selected_digest = sha256_file(Path(selected_manifest_path))
    if (
        provenance.stage1b_selected_manifest_sha256 != selected_digest
        or provenance.stage1b_bridge_sha256 != validation.manifest["bridge_sha256"]
        or provenance.stage1b_heads_sha256 != validation.manifest["heads_sha256"]
        or provenance.stage1a_encoder_sha256 != validation.manifest["encoder_sha256"]
    ):
        raise ValueError("formal cache provenance does not match selected Stage 1B")
    return _write_cache(
        output_dir,
        batches=batches,
        provenance=provenance,
        formal=True,
        source="stage1b_selected_checkpoint",
    )
