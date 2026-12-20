from __future__ import annotations

import json
import shutil
import tempfile
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from .graph_encoder import sha256_file


MOSES_REPO_ID = "molecularsets/moses"
MOSES_REVISION = "dd7ed6ab38e23afd3ef5371d67939a1760bd8599"
MOSES_FILENAME = "data/test_scaffolds.csv"
MOSES_SOURCE_SHA256 = "8bc942dd807147e07b506151fe8675f58780ed8e494801b705c4bdadb3df3440"
MOSES_SOURCE_SIZE = 9_195_363


@dataclass(frozen=True)
class MosesProvisionResult:
    source_path: Path
    manifest_path: Path
    manifest: dict


def _download_source(url: str) -> Path:
    temporary_dir = Path(tempfile.mkdtemp(prefix="moses_sealed_"))
    destination = temporary_dir / "test_scaffolds.csv"
    urllib.request.urlretrieve(url, destination)
    return destination


def provision_moses_sealed_source(
    artifact_dir: str | Path,
    *,
    source_path: str | Path | None = None,
    downloader: Callable[[str], Path] = _download_source,
    downloaded_at: str | None = None,
) -> MosesProvisionResult:
    """Provision and byte-verify MOSES without parsing or enumerating its rows."""

    source_url = (
        f"https://raw.githubusercontent.com/{MOSES_REPO_ID}/"
        f"{MOSES_REVISION}/{MOSES_FILENAME}"
    )
    if source_path is None:
        downloaded = Path(downloader(source_url)).expanduser().resolve()
        mode = "pinned_github_download"
    else:
        downloaded = Path(source_path).expanduser().resolve()
        mode = "offline_verified_transfer"
    if not downloaded.is_file():
        raise FileNotFoundError(f"MOSES sealed source is missing: {downloaded}")
    actual_hash = sha256_file(downloaded)
    if actual_hash.lower() != MOSES_SOURCE_SHA256.lower():
        raise ValueError(
            f"MOSES sealed source SHA256 mismatch: expected {MOSES_SOURCE_SHA256}, "
            f"got {actual_hash}"
        )
    actual_size = downloaded.stat().st_size
    if actual_size != MOSES_SOURCE_SIZE:
        raise ValueError(
            f"MOSES sealed source size mismatch: expected {MOSES_SOURCE_SIZE}, "
            f"got {actual_size}"
        )
    destination_dir = Path(artifact_dir).expanduser().resolve()
    destination_dir.mkdir(parents=True, exist_ok=True)
    destination = destination_dir / "test_scaffolds.csv"
    temporary = destination_dir / ".test_scaffolds.csv.tmp"
    shutil.copyfile(downloaded, temporary)
    temporary.replace(destination)
    manifest = {
        "schema_version": 1,
        "repo_id": MOSES_REPO_ID,
        "revision": MOSES_REVISION,
        "filename": MOSES_FILENAME,
        "source_url": source_url,
        "provision_mode": mode,
        "source_sha256": actual_hash,
        "source_size_bytes": actual_size,
        "local_path": str(destination),
        "downloaded_at": downloaded_at or datetime.now(timezone.utc).isoformat(),
        "dataset_parsed": False,
        "sealed_role": "unopened_external_confirmatory_pool",
        "intended_use": "academic non-commercial research",
        "license_note": "Review the pinned upstream MOSES license before redistribution.",
    }
    manifest_path = destination_dir / "manifest.json"
    manifest_temporary = destination_dir / ".manifest.json.tmp"
    manifest_temporary.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    manifest_temporary.replace(manifest_path)
    return MosesProvisionResult(destination, manifest_path, manifest)
