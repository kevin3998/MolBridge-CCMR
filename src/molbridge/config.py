from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import yaml


def deep_update(base: Dict[str, Any], update: Dict[str, Any]) -> Dict[str, Any]:
    result = dict(base)
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_update(result[key], value)
        else:
            result[key] = value
    return result


def load_config(path: str | Path) -> Dict[str, Any]:
    path = Path(path)
    with path.open() as f:
        config = yaml.safe_load(f) or {}
    if "defaults" in config:
        merged: Dict[str, Any] = {}
        for default in config.pop("defaults"):
            merged = deep_update(merged, load_config(path.parent / default))
        config = deep_update(merged, config)
    return config
