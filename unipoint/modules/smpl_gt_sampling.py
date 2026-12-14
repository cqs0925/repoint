"""Metric SMPL-topology GT sampling with the existing full-native-mesh frame."""
import numpy as np


def sample_smpl_gt(vertices, vertex_ids, model_type, projection_indices=None, projection_weights=None):
    """Return metric points300, full-native-mesh centers and radii.

    SMPL-H already shares SMPL vertex topology. SMPL-X is transferred through
    the same affine correspondences used by M4Human. No parameters are refit.
    The native full mesh supplies the normalization reference, as in existing
    BEHAVE/SMPL-H and M4Human/SMPL-X clean caches.
    """
    count = {"smpl": 6890, "smplh": 6890, "smplx": 10475}.get(model_type)
    full = np.asarray(vertices, dtype=np.float64)
    ids = np.asarray(vertex_ids)
    if full.ndim != 3 or full.shape[1:] != (count, 3) or not np.isfinite(full).all():
        raise ValueError("Expected finite full native mesh batches")
    if (ids.shape != (300,) or ids.dtype.kind not in "iu" or len(np.unique(ids)) != 300
            or ids.min() < 0 or ids.max() >= 6890):
        raise ValueError("Expected 300 distinct SMPL vertex IDs")
    if model_type == "smplx":
        if projection_indices is None or projection_weights is None:
            raise ValueError("SMPL-X requires the verified SMPL topology transfer")
        pi, pw = np.asarray(projection_indices)[ids], np.asarray(projection_weights)[ids]
        if (pi.ndim != 2 or pi.shape != pw.shape or pi.dtype.kind not in "iu"
                or pi.min() < 0 or pi.max() >= count or not np.isfinite(pw).all()
                or np.any(pw < -1e-10) or not np.allclose(pw.sum(1), 1., rtol=0, atol=1e-12)):
            raise ValueError("Invalid affine vertex correspondences")
        points = (full[:, pi] * pw[None, :, :, None]).sum(2)
    else:
        points = full[:, ids]
    centers = full.mean(1)
    delta = full - centers[:, None]
    radii = np.sqrt(np.einsum("bvi,bvi->bv", delta, delta).max(1))
    if not np.isfinite(radii).all() or np.any(radii <= 1e-8):
        raise ValueError("Degenerate native body mesh")
    return points.astype(np.float32), centers, radii
