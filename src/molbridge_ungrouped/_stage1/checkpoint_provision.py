from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Callable

from .graph_encoder import (
    EXPECTED_MOLECULESTM_SHA256,
    MOLECULESTM_FILENAME,
    MOLECULESTM_REPO_ID,
    MOLECULESTM_REVISION,
    sha256_file,
)


@dataclass(frozen=True)
class CheckpointProvisionResult:
    checkpoint_path: Path
    manifest_path: Path
    manifest: dict


def _default_downloader(**kwargs) -> str:
    from huggingface_hub import hf_hub_download

    return hf_hub_download(**kwargs)


def _default_revision_resolver(*, repo_id: str, revision: str) -> str:
    from huggingface_hub import HfApi

    return str(HfApi().model_info(repo_id=repo_id, revision=revision).sha)


def _package_version(package: str) -> str:
    try:
        return version(package)
    except PackageNotFoundError:
        return "unavailable"


def provision_moleculestm_checkpoint(
    artifact_dir: str | Path,
    *,
    repo_id: str = MOLECULESTM_REPO_ID,
    revision: str = MOLECULESTM_REVISION,
    filename: str = MOLECULESTM_FILENAME,
    expected_sha256: str = EXPECTED_MOLECULESTM_SHA256,
    downloader: Callable[..., str] = _default_downloader,
    revision_resolver: Callable[..., str] = _default_revision_resolver,
    downloaded_at: str | None = None,
    source_path: str | Path | None = None,
    resolved_commit: str | None = None,
) -> CheckpointProvisionResult:
    """Download once, verify first, then publish a local immutable artifact."""
    if source_path is None:
        downloaded_path = Path(
            downloader(
                repo_id=repo_id,
                filename=filename,
                revision=revision,
                local_files_only=False,
            )
        ).resolve()
        provision_mode = "huggingface_download"
    else:
        downloaded_path = Path(source_path).expanduser().resolve()
        if not downloaded_path.is_file():
            raise FileNotFoundError(f"Offline checkpoint source does not exist: {downloaded_path}")
        if not resolved_commit:
            raise ValueError("Offline checkpoint provision requires resolved_commit.")
        provision_mode = "offline_verified_transfer"
    actual_sha256 = sha256_file(downloaded_path)
    if actual_sha256.lower() != expected_sha256.lower():
        raise ValueError(
            "MoleculeSTM checkpoint SHA256 mismatch during provision: "
            f"expected {expected_sha256}, got {actual_sha256}."
        )

    if resolved_commit is None:
        resolved_commit = revision_resolver(repo_id=repo_id, revision=revision)
    destination_dir = Path(artifact_dir).expanduser().resolve()
    destination_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = destination_dir / "molecule_model.pth"
    temporary_checkpoint = destination_dir / ".molecule_model.pth.tmp"
    shutil.copyfile(downloaded_path, temporary_checkpoint)
    temporary_checkpoint.replace(checkpoint_path)

    timestamp = downloaded_at or datetime.now(timezone.utc).isoformat()
    manifest = {
        "schema_version": 1,
        "provision_mode": provision_mode,
        "repo_id": repo_id,
        "source_url": f"https://huggingface.co/{repo_id}/blob/{revision}/{filename}",
        "requested_revision": revision,
        "resolved_commit": resolved_commit,
        "filename": filename,
        "local_path": str(checkpoint_path),
        "sha256": actual_sha256,
        "file_size_bytes": checkpoint_path.stat().st_size,
        "moleculestm_source_revision": resolved_commit,
        "ogb_version": _package_version("ogb"),
        "huggingface_hub_version": _package_version("huggingface_hub"),
        "downloaded_at": timestamp,
        "intended_use": "academic non-commercial research",
        "license_note": (
            "Use is restricted to this project's academic non-commercial research; "
            "verify the upstream repository terms before redistribution."
        ),
    }
    manifest_path = destination_dir / "manifest.json"
    temporary_manifest = destination_dir / ".manifest.json.tmp"
    temporary_manifest.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary_manifest.replace(manifest_path)
    return CheckpointProvisionResult(
        checkpoint_path=checkpoint_path,
        manifest_path=manifest_path,
        manifest=manifest,
    )
