"""Equal-weight consensus across answer orders and then across wordings."""

import numpy as np


def equal_weight_mean(values):
    """Average matching scalars or vectors with an FP64 accumulator."""
    return np.mean(values, axis=0, dtype=np.float64)
