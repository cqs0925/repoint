"""Validated sparse vertex correspondences for a different sampling topology."""
from pathlib import Path

import numpy as np

from unipoint.modules.body_sampling import sha256_file


def load_sampling_projection(descriptor):
    path = Path(descriptor["path"])
    if sha256_file(path) != descriptor["sha256"]:
        raise ValueError("Sampling projection asset identity changed")
    with np.load(path, allow_pickle=False) as data:
        indices, weights = np.array(data["indices"]), np.array(data["weights"])
    expected = descriptor["output_vertex_count"]
    if (indices.ndim != 2 or indices.shape != weights.shape or indices.shape[0] != expected
            or indices.dtype.kind not in "iu" or indices.min() < 0
            or indices.max() >= descriptor["input_vertex_count"]
            or not np.isfinite(weights).all() or weights.min() < -1e-10
            or not np.allclose(weights.sum(1), 1, atol=1e-12, rtol=0)):
        raise ValueError("Invalid affine sampling projection")
    return indices.astype(np.int64), weights.astype(np.float64)


def project_numpy(vertices, indices, weights):
    """Preserve translations and units through fixed affine correspondences."""
    return (np.asarray(vertices)[:, indices] * weights[None, :, :, None]).sum(axis=2)
