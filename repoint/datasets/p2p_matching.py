"""Opt-in P2P-Bridge scene matching for offline target preparation."""
from __future__ import annotations

import numpy as np
from scipy.spatial.distance import cdist


def p2p_greedy_target_indices(clean: np.ndarray, source: np.ndarray, k: int = 128) -> np.ndarray:
    """Prefer unused KNN targets, falling back to the nearest occupied target.

    Matches P2P-Bridge's data/processing/utils.py optimize_assignments policy.
    Keep source order; never expand the candidate set or globally reassign.
    Exact squared Euclidean KNN replaces cuML, with canonical-index tie breaking.
    This does not guarantee a bijection and is never an inference transform.
    """
    clean, source = np.asarray(clean), np.asarray(source)
    for name, value in (("clean", clean), ("source", source)):
        if (value.ndim != 2 or value.shape[-1] != 3 or not len(value)
                or value.dtype.kind not in "fiu" or not np.isfinite(value).all()):
            raise ValueError(f"{name} must contain nonempty finite numeric [N,3] points")
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or not 1 <= k <= len(clean):
        raise ValueError("k must be an integer between 1 and the clean point count")
    candidates = np.argsort(cdist(source, clean, metric="sqeuclidean"),
                            axis=1, kind="stable")[:, :k]
    available = np.ones(len(clean), dtype=bool)
    selected = np.empty(len(source), dtype=np.int64)
    for i, neighbors in enumerate(candidates):
        free = neighbors[available[neighbors]]
        index = free[0] if len(free) else neighbors[0]
        selected[i] = index
        available[index] = False
    return selected
