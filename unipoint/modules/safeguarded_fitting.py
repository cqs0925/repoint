"""Trust-region unordered fitting initialized by an archived regressor.

The optimizer is deliberately conservative: it starts from the regressor body,
keeps unobserved hand/face rotations fixed, projects every update into a small
parameter trust region, remembers the lowest input-only OT objective, and
returns the exact initial body unless a hard acceptance gate passes.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math

import numpy as np
import torch
from torch import nn

from unipoint.modules.chamfer_fitting import _check_cloud, _num_pose_joints
from unipoint.modules.unordered_fitting import _robust_ot_data, _sampling_vertices


@dataclass(frozen=True)
class SafeguardedFittingConfig:
    iterations: int = 40
    learning_rate: float = 0.005
    sinkhorn_iterations: int = 8
    sinkhorn_relaxation: float = 0.9
    epsilon: float = 0.008
    robust_delta: float = 0.06
    max_pose_delta_degrees: float = 5.0
    max_beta_delta_l2: float = 0.5
    max_scale_relative_delta: float = 0.03
    max_translation_m: float = 0.020
    min_relative_data_improvement: float = 0.05
    max_mean_vertex_movement_m: float = 0.020
    max_p95_vertex_movement_m: float = 0.050
    min_scale: float = 1e-4

    def __post_init__(self):
        for name in ("iterations", "sinkhorn_iterations"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in (
            "learning_rate", "epsilon", "robust_delta", "max_pose_delta_degrees",
            "max_beta_delta_l2", "max_scale_relative_delta", "max_translation_m",
            "min_relative_data_improvement", "max_mean_vertex_movement_m",
            "max_p95_vertex_movement_m", "min_scale",
        ):
            value = getattr(self, name)
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if not 0 < self.sinkhorn_relaxation <= 1:
            raise ValueError("sinkhorn_relaxation must be in (0,1]")
        if self.max_scale_relative_delta >= 1:
            raise ValueError("max_scale_relative_delta must be below one")
        if self.min_relative_data_improvement >= 1:
            raise ValueError("min_relative_data_improvement must be below one")
        if self.max_p95_vertex_movement_m < self.max_mean_vertex_movement_m:
            raise ValueError("p95 movement limit must not be below mean movement limit")


def _validated_initial(initial, points, num_pose_joints, min_scale):
    batch = len(points)
    shapes = {
        "pose_axis_angle": (batch, num_pose_joints, 3),
        "betas": (batch, 10),
        "trans": (batch, 3),
        "scale": (batch,),
    }
    if not isinstance(initial, Mapping) or set(initial) != set(shapes):
        raise ValueError("initial parameters must contain pose_axis_angle, betas, trans and scale")
    result = {}
    for name, shape in shapes.items():
        value = initial[name]
        if (not isinstance(value, torch.Tensor) or value.shape != shape
                or not value.is_floating_point() or not bool(torch.isfinite(value).all())):
            raise ValueError(f"Initial {name} must be finite floating-point {shape}")
        result[name] = value.detach().to(device=points.device, dtype=points.dtype).clone()
    if not bool((result["scale"] >= min_scale).all()):
        raise ValueError("Initial scale is below the configured minimum")
    return result


@torch.no_grad()
def _clamp_vector_delta_(value, origin, maximum):
    delta = value - origin
    norm = torch.linalg.vector_norm(delta.flatten(1), dim=1)
    factor = torch.clamp(maximum / norm.clamp_min(1e-12), max=1.0)
    value.copy_(origin + delta * factor.reshape((-1,) + (1,) * (delta.ndim - 1)))


def fit_safeguarded_body(points_m: torch.Tensor, genders, decoder, vertex_indices,
                         initial_parameters: Mapping[str, torch.Tensor],
                         pose_prior_dim: int,
                         config: SafeguardedFittingConfig | None = None):
    """Refine a regressor body with unordered OT and an input-only rollback gate."""
    config = config or SafeguardedFittingConfig()
    _check_cloud(points_m, "points_m")
    num_pose_joints = _num_pose_joints(decoder)
    if (not isinstance(pose_prior_dim, int) or pose_prior_dim < 3
            or pose_prior_dim % 3 or pose_prior_dim > (num_pose_joints - 1) * 3):
        raise ValueError("pose_prior_dim disagrees with decoder body rotations")
    active_pose_joints = 1 + pose_prior_dim // 3
    max_pose_delta_rad = math.radians(config.max_pose_delta_degrees)

    with torch.inference_mode(False), torch.enable_grad():
        points = points_m.detach().to(dtype=torch.float32).clone()
        low, high = points.amin(1), points.amax(1)
        center = (low + high) * 0.5
        normalization_scale = (high - low).amax(1)
        normalization_scale = torch.where(
            normalization_scale > 0, normalization_scale, torch.ones_like(normalization_scale),
        )
        normalized = (points - center[:, None]) / normalization_scale[:, None, None]
        initial = _validated_initial(initial_parameters, points, num_pose_joints, config.min_scale)
        pose0, betas0 = initial["pose_axis_angle"], initial["betas"]
        trans0, scale0 = initial["trans"], initial["scale"]
        pose = nn.Parameter(pose0.clone())
        betas = nn.Parameter(betas0.clone())
        trans = nn.Parameter(trans0.clone())
        scale = nn.Parameter(scale0.clone())

        def decode():
            decoded = decoder.from_parameters(pose, betas, genders)
            sampled = (_sampling_vertices(decoded, vertex_indices) + trans[:, None]) * scale[:, None, None]
            data, _, _ = _robust_ot_data(
                normalized, sampled, epsilon=config.epsilon,
                delta=config.robust_delta, config=config,
            )
            return data, decoded

        def physical(decoded):
            vertices = ((decoded["raw_vertices"] + trans[:, None]) * scale[:, None, None]
                        * normalization_scale[:, None, None] + center[:, None])
            joints = ((decoded["raw_joints"] + trans[:, None]) * scale[:, None, None]
                      * normalization_scale[:, None, None] + center[:, None])
            return vertices, joints

        with torch.no_grad():
            initial_data, initial_decoded = decode()
            initial_vertices, initial_joints = physical(initial_decoded)
            best_data = initial_data.clone()
            best_pose, best_betas = pose0.clone(), betas0.clone()
            best_trans, best_scale = trans0.clone(), scale0.clone()

        optimizer = torch.optim.Adam((pose, betas, trans, scale), lr=config.learning_rate)
        for iteration in range(config.iterations):
            data, _ = decode()
            if not bool(torch.isfinite(data).all()):
                raise RuntimeError(f"Non-finite safeguarded fitting loss at iteration {iteration}")
            optimizer.zero_grad(set_to_none=True)
            data.sum().backward()
            pose.grad[:, active_pose_joints:].zero_()
            optimizer.step()
            with torch.no_grad():
                pose[:, active_pose_joints:].copy_(pose0[:, active_pose_joints:])
                delta = pose[:, :active_pose_joints] - pose0[:, :active_pose_joints]
                norm = torch.linalg.vector_norm(delta, dim=2, keepdim=True)
                factor = torch.clamp(max_pose_delta_rad / norm.clamp_min(1e-12), max=1.0)
                pose[:, :active_pose_joints].copy_(pose0[:, :active_pose_joints] + delta * factor)
                _clamp_vector_delta_(betas, betas0, config.max_beta_delta_l2)
                maximum_trans = config.max_translation_m / (
                    scale0 * normalization_scale
                ).clamp_min(1e-8)
                _clamp_vector_delta_(trans, trans0, maximum_trans)
                scale.copy_(torch.maximum(
                    torch.minimum(scale, scale0 * (1 + config.max_scale_relative_delta)),
                    scale0 * (1 - config.max_scale_relative_delta),
                ))
                scale.clamp_(min=config.min_scale)
                candidate_data, _ = decode()
                better = candidate_data < best_data
                best_data = torch.where(better, candidate_data, best_data)
                best_pose = torch.where(better[:, None, None], pose, best_pose)
                best_betas = torch.where(better[:, None], betas, best_betas)
                best_trans = torch.where(better[:, None], trans, best_trans)
                best_scale = torch.where(better, scale, best_scale)
            for group in optimizer.param_groups:
                group["lr"] = config.learning_rate * (config.iterations - iteration) / config.iterations

        with torch.no_grad():
            pose.copy_(best_pose)
            betas.copy_(best_betas)
            trans.copy_(best_trans)
            scale.copy_(best_scale)
            _, candidate_decoded = decode()
            candidate_vertices, candidate_joints = physical(candidate_decoded)
            movement = torch.linalg.vector_norm(candidate_vertices - initial_vertices, dim=2)
            candidate_mean_movement = movement.mean(1)
            candidate_p95_movement = torch.quantile(movement, 0.95, dim=1)
            relative_improvement = (initial_data - best_data) / initial_data.clamp_min(1e-12)
            accepted = (
                (relative_improvement >= config.min_relative_data_improvement)
                & (candidate_mean_movement <= config.max_mean_vertex_movement_m)
                & (candidate_p95_movement <= config.max_p95_vertex_movement_m)
            )
            final_pose = torch.where(accepted[:, None, None], best_pose, pose0)
            final_betas = torch.where(accepted[:, None], best_betas, betas0)
            final_trans = torch.where(accepted[:, None], best_trans, trans0)
            final_scale = torch.where(accepted, best_scale, scale0)
            final_vertices = torch.where(
                accepted[:, None, None], candidate_vertices, initial_vertices,
            )
            final_joints = torch.where(accepted[:, None, None], candidate_joints, initial_joints)
            final_data = torch.where(accepted, best_data, initial_data)
            final_mean_movement = torch.where(
                accepted, candidate_mean_movement, torch.zeros_like(candidate_mean_movement),
            )
            final_p95_movement = torch.where(
                accepted, candidate_p95_movement, torch.zeros_like(candidate_p95_movement),
            )
            final_relative_improvement = torch.where(
                accepted, relative_improvement, torch.zeros_like(relative_improvement),
            )
            result = {
                "pose_axis_angle": final_pose,
                "betas": final_betas,
                "trans": final_trans,
                "scale": final_scale,
                "vertices": final_vertices,
                "joints": final_joints,
                "initial_vertices": initial_vertices,
                "initial_joints": initial_joints,
                "initial_data_loss": initial_data,
                "candidate_data_loss": best_data,
                "data_loss": final_data,
                "accepted": accepted,
                "candidate_relative_data_improvement": relative_improvement,
                "relative_data_improvement": final_relative_improvement,
                "candidate_mean_vertex_movement_m": candidate_mean_movement,
                "candidate_p95_vertex_movement_m": candidate_p95_movement,
                "mean_vertex_movement_m": final_mean_movement,
                "p95_vertex_movement_m": final_p95_movement,
                "normalization_center_m": center,
                "normalization_scale_m": normalization_scale,
            }
            numeric = [value for value in result.values()
                       if isinstance(value, torch.Tensor) and value.dtype != torch.bool]
            if not all(bool(torch.isfinite(value).all()) for value in numeric):
                raise RuntimeError("Non-finite final safeguarded fit")
            if bool((final_data > initial_data + 1e-8).any()):
                raise RuntimeError("Safeguarded output increased its geometry objective")
            return {name: value.detach().clone() for name, value in result.items()}
