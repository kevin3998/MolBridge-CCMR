"""Frozen candidate, adapter and electronic-property indices for the main screen."""
import csv
import gzip
import json

import numpy as np

from .fixed_space import load_space
from .packets import sha256
from .properties import PropertyIndex

# These arrays were built for one ordered library and one frozen adapter.
INDEX_SPACE = "ac668fa84f8ea481067956cd9e94191bb369baaab58da7f21e927efe19acb244"
INDEX_BACKEND = "86d161e984da5de30caee811a07921e2e6c9bbf58135c18947f7c89479cef32e"


def file_hashes(root):
    lines = (root / "configs/ccmr_v2.sha256").read_text().splitlines()
    return {name: digest for digest, name in (line.split(maxsplit=1) for line in lines)}


def verify(root, names):
    expected = file_hashes(root)
    for path in names:
        if sha256(path) != expected.get(str(path.relative_to(root))):
            raise ValueError(f"Frozen index mismatch: {path}")


def ordering(cid, values):
    if values.shape != cid.shape or not np.isfinite(values).all():
        raise ValueError("Need one finite score per candidate")
    return np.lexsort((cid, -values))


class Library:
    def __init__(self, root, check_large=False):
        base = root / "assets/molecular_space"
        self.folder = root / "assets/models/ccmr_v2"
        _, space = load_space(base / "fixed_space.npz")
        self.space = space["space_sha256"]
        self.backend = sha256(root / "configs/frozen_backend.json")
        if (self.space, self.backend) != (INDEX_SPACE, INDEX_BACKEND):
            raise ValueError("The dual-coordinate index requires its original space and backend")
        if check_large:
            verify(root, [self.folder / file for file in ("pack.npy", "embedding.npy")])
        verify(root, [self.folder / file for file in ("library.csv", "library_field.npz")])
        self.field = PropertyIndex(self.folder / "library_field.npz")
        self.cid = self.field.cid
        with (self.folder / "library.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        if (len(rows) != space["molecule_count"]
                or not np.array_equal(self.cid, [int(r["cid"]) for r in rows])):
            raise ValueError("Inconsistent molecular index and property order")
        self.smiles = [r["smiles"] for r in rows]
        universe = base / "candidate-universe.jsonl.gz"
        if sha256(universe) != space["universe_sha256"]:
            raise ValueError("Candidate universe does not match the frozen space")
        with gzip.open(universe, "rt") as f:
            catalog = {int(r["pubchem_cid"]): r for r in map(json.loads, f)}
        if len(catalog) != len(rows) or any(catalog[c]["canonical_smiles"] != s
                                            for c, s in zip(self.cid, self.smiles)):
            raise ValueError("Mismatched PubChem IDs or SMILES")
        self.ids = [catalog[c]["molecule_hash"] for c in self.cid]

    def matrices(self):
        def matrix(filename, width):
            a = np.load(self.folder / filename, mmap_mode="r", allow_pickle=False)
            if (a.dtype != np.float32 or a.shape[0] != len(self.cid)
                    or a.shape[1:] not in ((16, width), (16 * width,))):
                raise ValueError(f"Invalid embedding shape in {filename}")
            return a.reshape(len(self.cid), -1)
        return matrix("pack.npy", 768), matrix("embedding.npy", 2048)
