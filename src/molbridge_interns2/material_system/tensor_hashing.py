"""Small tensor-content hashing helper without model-stack imports."""

from __future__ import annotations

import hashlib
import json

import torch
from torch import Tensor


def tensor_content_sha256(tensor: Tensor) -> str:
    contiguous = tensor.detach().cpu().contiguous()
    metadata = json.dumps(
        {"dtype": str(contiguous.dtype), "shape": list(contiguous.shape)},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    digest = hashlib.sha256()
    digest.update(metadata)
    digest.update(b"\0")
    digest.update(contiguous.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()
