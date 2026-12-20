"""Only old buffer IDs and current task train IDs enter buffer updates."""
import numpy as np
from .protocol import quotas


def update_buffer(old, current, labels, capacity, seen, rng):
    candidates = np.concatenate([np.asarray(old, dtype=np.int64), current])
    result = []
    for c, quota in enumerate(quotas(capacity, seen)):
        pool = candidates[labels[candidates] == c]
        result.extend(rng.choice(pool, min(quota, len(pool)), replace=False).tolist())
    return np.asarray(result, dtype=np.int64)
