"""Recompute frozen electronic responses, retaining scaffold-held-out training scores."""
import argparse
import csv
from pathlib import Path

import numpy as np

from .library import verify
from .packets import sha256
from .properties import AXES, PropertyIndex


def rebuild(root, out):
    import joblib

    base = root / "assets/models/ccmr_v2"
    features = base / "features"
    expected = {}
    for line in (root / "configs/property_features.sha256").read_text().splitlines():
        digest, relative = line.split(maxsplit=1)
        expected[root / relative] = digest
    for file in (features / "structures.csv", features / "library.npz",
                 *(features / f"field_{k}.npz" for k in AXES)):
        if sha256(file) != expected[file]:
            raise ValueError(f"Invalid descriptor or calibration file {file}")

    with np.load(features / "library.npz", allow_pickle=False) as data:
        cid, x = data["cid"], data["X"].astype(float)
    x[~np.isfinite(x)] = np.nan
    if x.shape != (len(cid), 532) or len(np.unique(cid)) != len(cid):
        raise ValueError("Missing electronic descriptors or duplicated IDs")
    lookup = {int(c): i for i, c in enumerate(cid)}
    with (features / "structures.csv").open() as f:
        training = [lookup[int(r["cid"])] for r in csv.DictReader(f)]
    if len(training) != len(set(training)):
        raise ValueError("Duplicate training examples")
    predicted, targets, heldout = [], [], []
    for axis in AXES:
        weight_path = base / f"field_{axis}.joblib"
        # Never load unverified pickle inputs.
        verify(root, [weight_path])
        fill, trees, boost = joblib.load(weight_path)
        u = fill.transform(x)
        values = (trees.predict(u) + boost.predict(u)) / 2
        with np.load(features / f"field_{axis}.npz", allow_pickle=False) as calibration:
            targets.append(calibration["y"])
            heldout.append(calibration["oof"])
            values[training] = calibration["oof"]
        predicted.append(values)

    mu = np.column_stack(predicted)
    center = np.column_stack(heldout)
    y = np.column_stack(targets)
    ok = np.isfinite(y).all(axis=1)
    if not np.isfinite(mu).all() or not np.isfinite(center).all() or not ok.any():
        raise ValueError("Incomplete response predictions")
    with out.open("xb") as f:
        np.savez_compressed(f, cid=cid, mu=mu, center=center[ok], residual=(y-center)[ok],
                            axes=list(AXES))
    PropertyIndex(out)
    print(f"Predicted {len(cid)} molecules, {len(training)} out-of-fold replacements, "
          f"{int(ok.sum())} calibration vectors")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new field path")
    rebuild(Path.cwd(), args.output)


if __name__ == "__main__":
    main()
