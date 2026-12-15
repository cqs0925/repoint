"""Alternative supervised endpoint matching for controlled bridge ablations."""
from __future__ import annotations

import math

import numpy as np
import torch


def random_target_permutation(count: int, seed: int) -> np.ndarray:
    """Return a reproducible target permutation without using source geometry."""
    if type(count) is not int or count < 1 or type(seed) is not int or seed < 0:
        raise ValueError("count must be positive and seed must be nonnegative")
    return np.random.default_rng(seed).permutation(count).astype(np.int64)


@torch.no_grad()
def sinkhorn_barycentric_target(
    source: torch.Tensor,
    target: torch.Tensor,
    *,
    epsilon: float = 0.05,
    iterations: int = 32,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Map targets through a balanced entropic-OT plan.

    Both inputs are ``[B,N,3]``. Uniform source/target masses are balanced in
    log space. The returned point at each source row is the row-conditional
    barycenter of the target under the Sinkhorn plan. This deliberately keeps
    the soft OT solution: exact bijective rounding would recover the original
    squared-distance Hungarian assignment.
    """
    if (
        not isinstance(source, torch.Tensor)
        or not isinstance(target, torch.Tensor)
        or source.ndim != 3
        or source.shape != target.shape
        or source.shape[-1] != 3
        or source.shape[1] < 1
        or not source.is_floating_point()
        or not target.is_floating_point()
    ):
        raise ValueError("source and target must be floating tensors with identical [B,N,3] shape")
    if source.device != target.device:
        raise ValueError("source and target must share a device")
    if not bool(torch.isfinite(source).all()) or not bool(torch.isfinite(target).all()):
        raise ValueError("source and target must be finite")
    if isinstance(epsilon, bool) or not isinstance(epsilon, (int, float)) or not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be positive and finite")
    if type(iterations) is not int or iterations < 1:
        raise ValueError("iterations must be a positive integer")

    # Float32 is stable in log space and matches the published cache dtype.
    source32, target32 = source.float(), target.float()
    cost = torch.cdist(source32, target32).square()
    log_kernel = -cost / float(epsilon)
    log_u = torch.zeros(cost.shape[:2], device=cost.device, dtype=cost.dtype)
    log_v = torch.zeros_like(log_u)
    for _ in range(iterations):
        log_u = -torch.logsumexp(log_kernel + log_v[:, None, :], dim=2)
        log_v = -torch.logsumexp(log_kernel + log_u[:, :, None], dim=1)
    log_plan = log_u[:, :, None] + log_kernel + log_v[:, None, :]
    plan = torch.exp(log_plan)
    row_mass, column_mass = plan.sum(2), plan.sum(1)
    conditional = plan / row_mass.clamp_min(torch.finfo(plan.dtype).tiny)[:, :, None]
    barycentric = conditional @ target32
    entropy = -(conditional * conditional.clamp_min(torch.finfo(plan.dtype).tiny).log()).sum(2).mean(1)
    transport_cost = (conditional * cost).sum(2).mean(1)
    diagnostics = {
        "row_marginal_max_error": (row_mass - 1).abs().amax(1),
        "column_marginal_max_error": (column_mass - 1).abs().amax(1),
        "mean_row_entropy": entropy,
        "mean_squared_transport_cost": transport_cost,
    }
    if not bool(torch.isfinite(barycentric).all()) or any(
        not bool(torch.isfinite(value).all()) for value in diagnostics.values()
    ):
        raise RuntimeError("Sinkhorn matching produced nonfinite output")
    return barycentric.to(target.dtype), diagnostics
