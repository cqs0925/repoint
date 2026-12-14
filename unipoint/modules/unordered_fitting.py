"""Regressor-free articulated fitting for unordered body point sets.

The fitter never assumes a point order.  It selects an input-derived start
from fixed pose-prior means and yaw rotations, then alternates a detached
unbalanced Sinkhorn correspondence step with gradient updates of SMPL-family
parameters.  Face and hand rotations stay fixed because the UniPoint body FPS
clouds do not observe them reliably.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import torch
from torch import nn

from unipoint.modules.chamfer_fitting import _check_cloud, _num_pose_joints


@dataclass(frozen=True)
class UnorderedFittingConfig:
    rigid_iterations: int = 12
    pose_iterations: int = 32
    shape_iterations: int = 16
    rigid_lr: float = 0.04
    pose_lr: float = 0.02
    shape_lr: float = 0.01
    yaw_starts: int = 4
    sinkhorn_iterations: int = 8
    sinkhorn_relaxation: float = 0.9
    epsilon_start: float = 0.04
    epsilon_end: float = 0.008
    robust_delta_start: float = 0.20
    robust_delta_end: float = 0.06
    pose_prior_weight: float = 2e-4
    beta_weight: float = 2e-3
    min_scale: float = 1e-3

    def __post_init__(self):
        for name in ("rigid_iterations", "pose_iterations", "shape_iterations",
                     "yaw_starts", "sinkhorn_iterations"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("rigid_lr", "pose_lr", "shape_lr", "epsilon_start",
                     "epsilon_end", "robust_delta_start", "robust_delta_end",
                     "min_scale"):
            value = getattr(self, name)
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        for name in ("pose_prior_weight", "beta_weight"):
            value = getattr(self, name)
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if not 0 < self.sinkhorn_relaxation <= 1:
            raise ValueError("sinkhorn_relaxation must be in (0,1]")
        if self.epsilon_end > self.epsilon_start:
            raise ValueError("epsilon must anneal from large to small")
        if self.robust_delta_end > self.robust_delta_start:
            raise ValueError("robust delta must anneal from large to small")


def _sampling_vertices(decoded, vertex_indices):
    vertices = decoded.get("sampling_raw_vertices", decoded["raw_vertices"])
    ids = torch.as_tensor(vertex_indices, device=vertices.device, dtype=torch.long)
    if (ids.ndim != 1 or not len(ids) or int(ids.min()) < 0
            or int(ids.max()) >= vertices.shape[1]):
        raise ValueError("Invalid fixed body sampling vertex IDs")
    return vertices[:, ids]


def _repeat_genders(genders, repeats):
    if isinstance(genders, torch.Tensor):
        return genders.repeat_interleave(repeats)
    return [gender for gender in genders for _ in range(repeats)]


def _pairwise_squared(x, y):
    difference = x[:, :, None] - y[:, None]
    return difference.square().sum(-1)


@torch.no_grad()
def _unbalanced_sinkhorn_plan(cost, epsilon, iterations, relaxation):
    """Return a normalized soft plan while relaxing both set marginals."""
    if cost.ndim != 3 or not bool(torch.isfinite(cost).all()):
        raise ValueError("Sinkhorn cost must be finite [B,N,M]")
    batch, rows, cols = cost.shape
    log_kernel = -cost / epsilon
    log_a = cost.new_full((batch, rows), -math.log(rows))
    log_b = cost.new_full((batch, cols), -math.log(cols))
    log_u = torch.zeros_like(log_a)
    log_v = torch.zeros_like(log_b)
    for _ in range(iterations):
        log_u = relaxation * (log_a - torch.logsumexp(log_kernel + log_v[:, None], dim=2))
        log_v = relaxation * (log_b - torch.logsumexp(log_kernel + log_u[:, :, None], dim=1))
    log_plan = log_kernel + log_u[:, :, None] + log_v[:, None]
    log_plan = log_plan - torch.logsumexp(log_plan.flatten(1), dim=1)[:, None, None]
    plan = log_plan.exp()
    if plan.shape != cost.shape or not bool(torch.isfinite(plan).all()):
        raise RuntimeError("Non-finite unbalanced Sinkhorn plan")
    return plan


def _robust_ot_data(points, model_points, *, epsilon, delta, config):
    cost = _pairwise_squared(points, model_points)
    plan = _unbalanced_sinkhorn_plan(
        cost.detach(), epsilon, config.sinkhorn_iterations, config.sinkhorn_relaxation,
    )
    delta2 = delta * delta
    # Pseudo-Huber has bounded influence without killing coarse-stage gradients.
    robust = delta2 * (torch.sqrt(1 + cost / delta2) - 1)
    return (plan * robust).sum(dim=(1, 2)), cost, plan


@torch.no_grad()
def _candidate_initialization(points, genders, decoder, prior, vertex_indices,
                              config, num_pose_joints):
    """Select one geometry-only start per sample; no predicted or GT parameters."""
    batch = len(points)
    pose_prior_dim = int(getattr(prior, "pose_dim", 63))
    local_joints = min(pose_prior_dim // 3, num_pose_joints - 1)
    local_candidates = [points.new_zeros(local_joints, 3)]
    means = getattr(prior, "means", None)
    if means is not None:
        local_candidates.extend(means[:, :local_joints * 3].reshape(-1, local_joints, 3))
    yaws = torch.linspace(0, 2 * math.pi, config.yaw_starts + 1,
                          device=points.device, dtype=points.dtype)[:-1]
    best_score = points.new_full((batch,), float("inf"))
    best_pose = points.new_zeros(batch, num_pose_joints, 3)
    best_trans = points.new_zeros(batch, 3)
    best_scale = points.new_ones(batch)
    for local in local_candidates:
        for yaw in yaws:
            pose = points.new_zeros(batch, num_pose_joints, 3)
            pose[:, 0, 1] = yaw
            pose[:, 1:1 + local_joints] = local
            decoded = decoder.from_parameters(pose, points.new_zeros(batch, 10), genders)
            sampled = _sampling_vertices(decoded, vertex_indices)
            low, high = sampled.amin(1), sampled.amax(1)
            model_center = (low + high) * 0.5
            model_side = (high - low).amax(1).clamp_min(config.min_scale)
            scale = model_side.reciprocal()
            trans = -model_center
            aligned = (sampled + trans[:, None]) * scale[:, None, None]
            distances = _pairwise_squared(points, aligned)
            # Symmetric set score is used only to choose an input-derived start.
            score = 0.5 * (distances.amin(2).mean(1) + distances.amin(1).mean(1))
            replace = score < best_score
            best_score = torch.where(replace, score, best_score)
            best_pose = torch.where(replace[:, None, None], pose, best_pose)
            best_trans = torch.where(replace[:, None], trans, best_trans)
            best_scale = torch.where(replace, scale, best_scale)
    return {"pose_axis_angle": best_pose, "betas": points.new_zeros(batch, 10),
            "trans": best_trans, "scale": best_scale, "candidate_score": best_score}


def fit_unordered_body(points_m: torch.Tensor, genders, decoder, prior,
                       vertex_indices, config: UnorderedFittingConfig | None = None):
    """Fit a SMPL-family body to an unordered cloud without a learned regressor."""
    config = config or UnorderedFittingConfig()
    _check_cloud(points_m, "points_m")
    if prior is None:
        raise ValueError("A fixed body pose prior is required for regressor-free fitting")
    num_pose_joints = _num_pose_joints(decoder)
    pose_prior_dim = int(getattr(prior, "pose_dim", 63))
    active_pose_joints = 1 + min(pose_prior_dim // 3, num_pose_joints - 1)
    total_iterations = config.rigid_iterations + config.pose_iterations + config.shape_iterations
    with torch.inference_mode(False), torch.enable_grad():
        points = points_m.detach().to(dtype=torch.float32).clone()
        low, high = points.amin(1), points.amax(1)
        center = (low + high) * 0.5
        normalization_scale = (high - low).amax(1)
        normalization_scale = torch.where(normalization_scale > 0, normalization_scale,
                                          torch.ones_like(normalization_scale))
        normalized = (points - center[:, None]) / normalization_scale[:, None, None]
        initial = _candidate_initialization(normalized, genders, decoder, prior,
                                            vertex_indices, config, num_pose_joints)
        pose = nn.Parameter(initial["pose_axis_angle"].clone())
        betas = nn.Parameter(initial["betas"].clone())
        trans = nn.Parameter(initial["trans"].clone())
        scale = nn.Parameter(initial["scale"].clone())

        def objective(progress):
            decoded = decoder.from_parameters(pose, betas, genders)
            sampled = (_sampling_vertices(decoded, vertex_indices) + trans[:, None]) * scale[:, None, None]
            epsilon = config.epsilon_start * ((config.epsilon_end / config.epsilon_start) ** progress)
            delta = config.robust_delta_start * ((config.robust_delta_end / config.robust_delta_start) ** progress)
            data, _, _ = _robust_ot_data(normalized, sampled, epsilon=epsilon, delta=delta, config=config)
            body = pose[:, 1:1 + pose_prior_dim // 3].reshape(len(points), pose_prior_dim)
            pose_loss = prior(body) / pose_prior_dim
            loss = data + config.pose_prior_weight * pose_loss
            loss = loss + config.beta_weight * betas.square().mean(1)
            return loss, data, decoded, sampled

        with torch.no_grad():
            initial_loss, initial_data, initial_decoded, initial_sampled = objective(0.0)
            initial_vertices = ((initial_decoded["raw_vertices"] + trans[:, None])
                                * scale[:, None, None] * normalization_scale[:, None, None]
                                + center[:, None])
            initial_joints = ((initial_decoded["raw_joints"] + trans[:, None])
                              * scale[:, None, None] * normalization_scale[:, None, None]
                              + center[:, None])

        completed = 0
        stages = (("rigid", config.rigid_iterations, config.rigid_lr),
                  ("pose", config.pose_iterations, config.pose_lr),
                  ("shape", config.shape_iterations, config.shape_lr))
        for stage, iterations, learning_rate in stages:
            optimizer = torch.optim.Adam((pose, betas, trans, scale), lr=learning_rate)
            for step in range(iterations):
                progress = completed / max(total_iterations - 1, 1)
                loss, data, _, _ = objective(progress)
                if not bool(torch.isfinite(loss).all()):
                    raise RuntimeError(f"Non-finite unordered fitting loss in {stage} step {step}")
                optimizer.zero_grad(set_to_none=True)
                loss.sum().backward()
                if stage == "rigid":
                    pose.grad[:, 1:].zero_()
                    betas.grad.zero_()
                else:
                    pose.grad[:, active_pose_joints:].zero_()
                    if stage != "shape":
                        betas.grad.zero_()
                optimizer.step()
                with torch.no_grad():
                    scale.clamp_(min=config.min_scale, max=10.0)
                    betas.clamp_(min=-5.0, max=5.0)
                completed += 1
                for group in optimizer.param_groups:
                    group["lr"] = learning_rate * (iterations - step) / iterations

        with torch.no_grad():
            loss, data, decoded, sampled = objective(1.0)
            vertices = ((decoded["raw_vertices"] + trans[:, None]) * scale[:, None, None]
                        * normalization_scale[:, None, None] + center[:, None])
            joints = ((decoded["raw_joints"] + trans[:, None]) * scale[:, None, None]
                      * normalization_scale[:, None, None] + center[:, None])
            result = {
                "pose_axis_angle": pose, "betas": betas, "trans": trans, "scale": scale,
                "vertices": vertices, "joints": joints, "loss": loss, "data_loss": data,
                "initial_loss": initial_loss, "initial_data_loss": initial_data,
                "initial_vertices": initial_vertices, "initial_joints": initial_joints,
                "candidate_score": initial["candidate_score"],
                "normalization_center_m": center,
                "normalization_scale_m": normalization_scale,
            }
            if not all(bool(torch.isfinite(value).all()) for value in result.values()):
                raise RuntimeError("Non-finite final unordered fit")
            return {name: value.detach().clone() for name, value in result.items()}
