from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from .graph_encoder import sha256_file


ZINC250K_REPO_ID = "chao1224/MoleculeSTM"
ZINC250K_REVISION = "ff2de71fa6bb0533d5e740db6d88a0442a0d38e8"
ZINC250K_FILENAME = "ZINC250K_data/raw/250k_rndm_zinc_drugs_clean_3.csv"
EXPECTED_ZINC250K_SHA256 = (
    "35e3f1a52b1badc0697e373d73a18ad773f415936ff992f4c6baa2e067b3e6ae"
)
EXPECTED_ZINC250K_SIZE_BYTES = 22_606_589


@dataclass(frozen=True)
class Zinc250KProvisionResult:
    data_path: Path
    manifest_path: Path
    manifest: dict


def _default_downloader(**kwargs) -> str:
    from huggingface_hub import hf_hub_download

    return hf_hub_download(**kwargs)


def _default_revision_resolver(*, repo_id: str, revision: str) -> str:
    from huggingface_hub import HfApi

    return str(HfApi().dataset_info(repo_id=repo_id, revision=revision).sha)


def provision_zinc250k(
    artifact_dir: str | Path,
    *,
    repo_id: str = ZINC250K_REPO_ID,
    revision: str = ZINC250K_REVISION,
    filename: str = ZINC250K_FILENAME,
    expected_sha256: str = EXPECTED_ZINC250K_SHA256,
    expected_size_bytes: int = EXPECTED_ZINC250K_SIZE_BYTES,
    downloader: Callable[..., str] = _default_downloader,
    revision_resolver: Callable[..., str] = _default_revision_resolver,
    downloaded_at: str | None = None,
    source_path: str | Path | None = None,
    resolved_commit: str | None = None,
) -> Zinc250KProvisionResult:
    if source_path is None:
        downloaded_path = Path(
            downloader(
                repo_id=repo_id,
                repo_type="dataset",
                filename=filename,
                revision=revision,
                local_files_only=False,
            )
        ).resolve()
        provision_mode = "huggingface_download"
    else:
        downloaded_path = Path(source_path).expanduser().resolve()
        if not downloaded_path.is_file():
            raise FileNotFoundError(f"Offline ZINC250K source does not exist: {downloaded_path}")
        if not resolved_commit:
            raise ValueError("Offline ZINC250K provision requires resolved_commit.")
        provision_mode = "offline_verified_transfer"

    actual_sha256 = sha256_file(downloaded_path)
    if actual_sha256.lower() != expected_sha256.lower():
        raise ValueError(
            "ZINC250K SHA256 mismatch during provision: "
            f"expected {expected_sha256}, got {actual_sha256}."
        )
    actual_size = downloaded_path.stat().st_size
    if actual_size != expected_size_bytes:
        raise ValueError(
            f"ZINC250K file size mismatch: expected {expected_size_bytes}, got {actual_size}."
        )
    if resolved_commit is None:
        resolved_commit = revision_resolver(repo_id=repo_id, revision=revision)

    destination_dir = Path(artifact_dir).expanduser().resolve()
    destination_dir.mkdir(parents=True, exist_ok=True)
    data_path = destination_dir / Path(filename).name
    temporary_data = destination_dir / f".{data_path.name}.tmp"
    shutil.copyfile(downloaded_path, temporary_data)
    temporary_data.replace(data_path)

    timestamp = downloaded_at or datetime.now(timezone.utc).isoformat()
    manifest = {
        "schema_version": 1,
        "provision_mode": provision_mode,
        "repo_id": repo_id,
        "repo_type": "dataset",
        "source_url": f"https://huggingface.co/datasets/{repo_id}/blob/{revision}/{filename}",
        "requested_revision": revision,
        "resolved_commit": resolved_commit,
        "filename": filename,
        "local_path": str(data_path),
        "sha256": actual_sha256,
        "file_size_bytes": actual_size,
        "downloaded_at": timestamp,
        "intended_use": "academic non-commercial research",
        "redistribution": "not permitted by this project manifest",
        "license_note": (
            "Use only for this project's academic non-commercial research; "
            "review upstream ZINC and MoleculeSTM terms before any redistribution."
        ),
    }
    manifest_path = destination_dir / "manifest.json"
    temporary_manifest = destination_dir / ".manifest.json.tmp"
    temporary_manifest.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    temporary_manifest.replace(manifest_path)
    return Zinc250KProvisionResult(
        data_path=data_path,
        manifest_path=manifest_path,
        manifest=manifest,
    )
