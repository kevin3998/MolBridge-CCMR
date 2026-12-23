"""Sequential input and adapter-output gradients for the same frozen margin."""
import argparse
import json
import os
from pathlib import Path
import tempfile
import time

import numpy as np

from .fixed_space import load_space
from .packets import sha256

FORMAT = "ccmr-dual-sequential-v1"
DEFAULT_SCENE = Path("scenarios/ncm811_li_high_voltage/definition/ncm811_wordings.json")


def signature(scene):
    return [(p["id"], p["context"]) for p in scene["paraphrases"]]


def write_bank(dest, **tensors):
    """Publish only a complete bank. A second writer cannot replace it."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=dest.parent, suffix=".partial") as f:
        np.savez_compressed(f, **tensors)
        f.flush()
        os.fsync(f.fileno())
        os.link(f.name, dest)


def extract(root, scene, dest):
    """Preserve both answer orders for each wording, allowing CPU-only resampling."""
    from .gradient_query import FrozenTarget
    from .backend import runtime_output

    center, space = load_space(root / "assets/molecular_space/fixed_space.npz")
    model = FrozenTarget(root)
    start = time.monotonic()
    raw = model.construct(center, scene, dual=True)
    x, margins = raw["orders"]
    kernel = next((m.causal_conv1d_fn for m in model.body.modules()
                   if hasattr(m, "causal_conv1d_fn")), None)
    info = dict(format=FORMAT, space=space["space_sha256"], scene=scene,
                causal_conv1d=getattr(kernel, "__module__", "torch"),
                backend=sha256(root / "configs/frozen_backend.json"),
                tokens=raw["wording_token_sha256"], seconds=time.monotonic() - start,
                runtime=runtime_output(root, model.model, model.started, model.load_seconds))
    write_bank(dest, metadata=json.dumps(info, ensure_ascii=False), x=x,
               z=raw["adapted_orders"], margins=margins)
    return info


def read_orders(path, scene, space, backend):
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(data["metadata"].item())
        if (meta["format"] != FORMAT or meta["space"] != space or meta["backend"] != backend
                or meta["scene"]["objective"] != scene["objective"]):
            raise ValueError("Wrong gradient format, space, backend or objective")
        saved, requested = signature(meta["scene"]), signature(scene)
        if (not requested or len(set(requested)) != len(requested)
                or len(set(saved)) != len(saved) or not set(requested).issubset(saved)):
            raise ValueError("Wording IDs and contexts must match the gradient bank")
        take = [saved.index(p) for p in requested]
        out = []
        for key, width in (("x", 768), ("z", 2048)):
            a = data[key]
            if (a.shape != (len(saved), 2, 16, width) or a.dtype != np.float32
                    or not np.isfinite(a).all()):
                raise ValueError(f"Invalid {key} gradient tensor")
            out.append(a[take])
    return tuple(out)


def consensus(orders):
    return orders.mean(axis=(0, 1), dtype=np.float64).astype(np.float32).reshape(-1)


def standardize(values):
    y = np.asarray(values, dtype=np.float64)
    y = y - y.mean()
    sd = np.sqrt(np.mean(y * y))
    if not np.isfinite(sd) or sd < 1e-12:
        raise ValueError("Non-finite or constant channel over the candidate library")
    return y / sd


def score(x, z, gx, gz):
    # The common origin and intercept cancel upon library-wide standardization.
    raw = standardize(x.reshape(len(x), -1) @ gx)
    adapted = standardize(z.reshape(len(z), -1) @ gz)
    return raw, adapted, standardize(raw + adapted)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", type=Path, default=DEFAULT_SCENE)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output path")
    extract(Path.cwd(), json.loads(args.scenario.read_text()), args.output)


if __name__ == "__main__":
    main()
