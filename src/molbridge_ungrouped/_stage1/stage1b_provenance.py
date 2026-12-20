from __future__ import annotations

import os
import platform
import re
import subprocess

import torch


def source_git_commit() -> str:
    override = os.environ.get("ROUTE_B_SOURCE_GIT_COMMIT")
    if override is not None:
        if not re.fullmatch(r"[0-9a-f]{40}", override):
            raise RuntimeError(
                "ROUTE_B_SOURCE_GIT_COMMIT must be a lowercase 40-character Git SHA."
            )
        return override
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        raise RuntimeError(
            "Source Git commit is unavailable; set ROUTE_B_SOURCE_GIT_COMMIT "
            "when running from a synchronized server directory."
        ) from None
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise RuntimeError("git rev-parse did not return a full lowercase commit SHA.")
    return commit


def build_versions() -> dict[str, str]:
    import ogb
    import rdkit

    return {
        "python": platform.python_version(),
        "pytorch": torch.__version__,
        "rdkit": rdkit.__version__,
        "ogb": ogb.__version__,
    }
