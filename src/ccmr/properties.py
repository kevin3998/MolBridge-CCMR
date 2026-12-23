"""Explicit constraints on frozen electronic response predictions (positive affinity)."""
import math

import numpy as np

AXES = "FLIAS"
VOCAB = {
    "FSI": ("F", "strong", "weak"),
    "lithium": ("L", "strong", "weak"),
    "ionization": ("I", "high", "low"),
    "electron_affinity": ("A", "high", "low"),
    "THF": ("S", "favorable", "unfavorable"),
}


def validate(code):
    if not isinstance(code, dict) or not code or not set(code) <= set(AXES):
        raise ValueError("Expected one or more of F, L, I, A, S")
    for key, spec in code.items():
        if not isinstance(spec, (list, tuple)) or len(spec) != 2:
            raise ValueError(f"{key}: expected [direction, threshold or null]")
        sign, target = spec
        if type(sign) is not int or sign not in (-1, 1):
            raise ValueError(f"{key}: direction must be +1 or -1")
        if target is not None and (type(target) not in (float, int) or not math.isfinite(target)):
            raise ValueError(f"{key}: threshold must be finite")
    return dict(sorted(code.items()))


def decode(text):
    code = {}
    for line in text.strip().splitlines():
        parts = line.split()
        if len(parts) not in (2, 3) or parts[0] not in VOCAB:
            raise ValueError(f"Unsupported constraint: {line}")
        key, high, low = VOCAB[parts[0]]
        if key in code or parts[1] not in (high, low):
            raise ValueError(f"Duplicate or conflicting constraint: {line}")
        code[key] = [1 if parts[1] == high else -1, float(parts[2]) if len(parts) == 3 else None]
    return validate(code)


class PropertyIndex:
    """The column order, out-of-fold residuals and kernel are frozen at indexing time."""

    def __init__(self, path):
        with np.load(path, allow_pickle=False) as data:
            if "".join(data["axes"]) != AXES:
                raise ValueError("Wrong property order")
            self.cid = data["cid"]
            self.mu = data["mu"]
            self.center = data["center"]
            self.error = data["residual"]
        if (self.cid.ndim != 1 or not len(self.cid) or self.cid.dtype.kind not in "iu"
                or len(np.unique(self.cid)) != len(self.cid)
                or self.mu.shape != (len(self.cid), len(AXES))
                or self.center.ndim != 2 or self.center.shape[1] != len(AXES)
                or not len(self.center) or self.error.shape != self.center.shape
                or not all(np.isfinite(t).all() for t in (self.mu, self.center, self.error))):
            raise ValueError("Invalid prediction or calibration arrays")
        self.spread = np.maximum(np.std(self.center, axis=0), 1e-6)
        mad = np.median(np.abs(self.error - np.median(self.error, axis=0)), axis=0)
        self.width = 0.22 * np.maximum(1.4826 * mad, 1e-5)

    def query(self, code, *, rows=None, reference=None, block=512):
        from scipy.spatial.distance import cdist
        from scipy.special import expit

        code = validate(code)
        cols = [AXES.index(k) for k in code]
        values = self.mu if rows is None else self.mu[rows]
        if not len(values) or block < 1:
            raise ValueError("Empty candidate selection or block")
        defaults = dict(zip(AXES, np.median(values, axis=0)))
        defaults.update(reference or {})
        thresholds = {k: float(defaults[k] if v is None else v) for k, (_, v) in code.items()}
        if not all(map(math.isfinite, thresholds.values())):
            raise ValueError("Non-finite property threshold")
        z = self.center / self.spread
        joint, independent = [], []
        for start in range(0, len(values), block):
            v = values[start:start + block]
            w = np.exp(-0.5 * cdist(v / self.spread, z, "sqeuclidean") / 1.5**2)
            w += 1e-12
            w /= w.sum(axis=1, keepdims=True)
            terms = []
            for k, col in zip(code, cols):
                delta = v[:, col, None] - thresholds[k] + self.error[:, col]
                terms.append(expit(code[k][0] * delta / self.width[col]))
            joint.append((np.prod(terms, axis=0) * w).sum(axis=1))
            marginals = np.column_stack([(term * w).sum(axis=1) for term in terms])
            independent.append(marginals.prod(axis=1))
        return np.concatenate(joint), np.concatenate(independent), thresholds


def mixed_score(semantic, joint):
    """Exploratory intersection. Applied only for an explicitly mixed request."""
    from scipy.stats import rankdata
    return rankdata(semantic) / (len(semantic) + 1) * joint
