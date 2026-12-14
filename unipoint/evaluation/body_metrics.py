"""Paired SMPL-H body errors for the normalized BEHAVE evaluation.

Use the 24 BEHAVE joints (SMPL-H indices 0..22 and 37) and corresponding
vertices of the full 6890-vertex mesh. Joint zero is the pelvis. MPJPE and MVE
remove each body's own pelvis translation; PA-MPJPE additionally fits a proper
rotation and a uniform, nonnegative scale. This root-aligned MVE differs from
the unaligned PVE reported by the generic SS-HMR benchmark.

These errors require predictions paired with a particular test body. An
unconditional sample from pure Gaussian noise has no corresponding GT body.
"""

from __future__ import annotations

import torch


def _check_geometry(
    pred_vertices: torch.Tensor,
    pred_joints: torch.Tensor,
    gt_vertices: torch.Tensor,
    gt_joints: torch.Tensor,
    expected_joints: int | None = 24,
) -> None:
    tensors = (pred_vertices, pred_joints, gt_vertices, gt_joints)
    if not all(isinstance(value, torch.Tensor) for value in tensors):
        raise TypeError("Vertices and joints must be torch tensors")
    if (pred_joints.ndim != 3 or pred_joints.shape[-1] != 3 or pred_joints.shape[1] < 2
            or (expected_joints is not None and pred_joints.shape[1] != expected_joints)):
        raise ValueError(f"Joint predictions must have shape [B,{expected_joints or 'J'},3]")
    if gt_joints.shape != pred_joints.shape:
        raise ValueError("Predicted and GT joints must have matching [B,24,3] shapes")
    if pred_vertices.ndim != 3 or pred_vertices.shape[-1] != 3:
        raise ValueError("Vertex predictions must have shape [B,V,3]")
    if gt_vertices.shape != pred_vertices.shape:
        raise ValueError("Predicted and GT meshes must have matching vertex correspondence")
    if pred_vertices.shape[0] != pred_joints.shape[0]:
        raise ValueError("Meshes and joints must have the same batch size")
    if pred_joints.shape[0] == 0 or pred_vertices.shape[1] == 0:
        raise ValueError("Body evaluation requires a nonempty batch and mesh")
    if any(value.device != pred_joints.device for value in tensors):
        raise ValueError("All vertices and joints must be on the same device")
    if not all(value.is_floating_point() for value in tensors):
        raise ValueError("Body coordinates must use a real floating-point dtype")
    if not all(bool(torch.isfinite(value).all()) for value in tensors):
        raise ValueError("Vertices and joints must contain only finite coordinates")


def _pa_error_per_sample(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Fit least-squares SO(3) similarity, including collapsed predictions.

    Both arguments are float64. Normalizing the centered prediction before the
    3x3 SVD avoids division by a tiny prediction variance when the point cloud
    contracts. A fully collapsed prediction is mapped to the GT centroid and
    retains its nonzero residual rather than being excluded from the mean.
    """
    x = pred - pred.mean(dim=1, keepdim=True)
    target_mean = target.mean(dim=1, keepdim=True)
    y = target - target_mean
    max_abs = x.abs().amax(dim=(1, 2), keepdim=True)
    x_scaled = x / max_abs.clamp_min(torch.finfo(x.dtype).tiny)
    norm = torch.linalg.vector_norm(x_scaled, dim=(1, 2), keepdim=True)
    x_unit = x_scaled / norm.clamp_min(torch.finfo(x.dtype).tiny)

    u, singular_values, vh = torch.linalg.svd(x_unit.transpose(1, 2) @ y)
    correction = torch.ones_like(singular_values)
    correction[:, -1] = torch.where(torch.linalg.det(u @ vh) < 0, -1.0, 1.0)
    rotation = (u * correction[:, None, :]) @ vh
    scale_for_unit_x = (singular_values * correction).sum(dim=1).clamp_min(0)
    aligned = scale_for_unit_x[:, None, None] * (x_unit @ rotation) + target_mean
    return torch.linalg.vector_norm(aligned - target, dim=-1).mean(dim=1)


@torch.no_grad()
def body_errors(
    pred_vertices: torch.Tensor,
    pred_joints: torch.Tensor,
    gt_vertices: torch.Tensor,
    gt_joints: torch.Tensor,
    radii_m: torch.Tensor | None = None,
    *,
    expected_joints: int | None = 24,
) -> dict[str, torch.Tensor]:
    """Return per-sample ``mpjpe_mm``, ``pa_mpjpe_mm``, and ``mve_mm``.

    Coordinates must either be in meters (``radii_m=None``), or share the
    canonical normalization used by the point-cloud dataset. In the latter
    case, pass the GT *full-mesh* normalization radius in meters for every
    sample, with shape [B] or [B,1,1]. Both predicted and GT coordinates are
    multiplied by that radius. This uses known GT scale as an explicit
    evaluation protocol; the point cloud alone has lost its physical scale.
    It does not replace any predicted shape or pose with GT parameters.

    MPJPE averages all 24 Euclidean joint errors, including the root's zero
    residual. MVE averages Euclidean errors at corresponding mesh vertices;
    evaluation callers should supply all 6890 SMPL-H vertices, not nearest
    neighbors or only the sampled input vertices. Returned [B] tensors are
    float64 on the input device, and each sample remains in the denominator
    even if its prediction collapses. Aggregate them by sample count.
    """
    _check_geometry(pred_vertices, pred_joints, gt_vertices, gt_joints, expected_joints)
    pv, pj, gv, gj = (
        value.to(dtype=torch.float64)
        for value in (pred_vertices, pred_joints, gt_vertices, gt_joints)
    )
    if radii_m is not None:
        radius = torch.as_tensor(radii_m, device=pj.device, dtype=torch.float64)
        batch = pj.shape[0]
        if radius.shape not in ((batch,), (batch, 1, 1)):
            raise ValueError("GT normalization radii must have shape [B] or [B,1,1]")
        if not bool(torch.isfinite(radius).all()) or not bool((radius > 0).all()):
            raise ValueError("GT normalization radii must be finite and strictly positive")
        radius = radius.reshape(batch, 1, 1)
        pv, pj, gv, gj = (value * radius for value in (pv, pj, gv, gj))
        if not all(bool(torch.isfinite(value).all()) for value in (pv, pj, gv, gj)):
            raise ValueError("Rescaling body coordinates produced non-finite values")

    pred_root, gt_root = pj[:, :1], gj[:, :1]
    pred_joint_local, gt_joint_local = pj - pred_root, gj - gt_root
    pred_vertex_local, gt_vertex_local = pv - pred_root, gv - gt_root
    return {
        "mpjpe_mm": torch.linalg.vector_norm(
            pred_joint_local - gt_joint_local, dim=-1
        ).mean(dim=1) * 1000,
        "pa_mpjpe_mm": _pa_error_per_sample(pred_joint_local, gt_joint_local) * 1000,
        "mve_mm": torch.linalg.vector_norm(
            pred_vertex_local - gt_vertex_local, dim=-1
        ).mean(dim=1) * 1000,
    }
