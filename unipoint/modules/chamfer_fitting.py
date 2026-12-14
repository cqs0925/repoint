"""NICP-style Chamfer fitting with the existing SMPL/SMPL-H decoders.

Preserves root-sum-squared nearest-vertex distances and the Adam schedule.
SMPL uses 24 rotations and the complete 69D local-pose GMM; SMPL-H uses
52 rotations and its 63D common-body marginal. Both retain ten shape betas.
Unlike NICP, scale is projected positive to prevent reflections.
"""
from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Mapping
from pathlib import Path
import pickle

import numpy as np
import torch
from torch import nn


@dataclass(frozen=True)
class ChamferFittingConfig:
    iterations: int = 500
    learning_rate: float = 0.02
    beta_weight: float = 0.2
    pose_prior_weight: float = 1e-8
    bidir: int = 0
    nn_chunk_size: int = 1024
    min_scale: float = 1e-4

    def __post_init__(self):
        for name in ("iterations", "nn_chunk_size"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("learning_rate", "min_scale"):
            value = getattr(self, name)
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        for name in ("beta_weight", "pose_prior_weight"):
            value = getattr(self, name)
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if self.bidir not in (-1, 0, 1):
            raise ValueError("bidir must be 0 (both), 1 (cloud to mesh), or -1 (mesh to cloud)")


class MaxMixtureBodyPrior(nn.Module):
    """Frozen SMPL GMM: 63D body marginal by default, or complete 69D SMPL.

    Only load a trusted local prior. Gaussian marginalization selects the
    covariance submatrix before inversion, never a precision submatrix.
    The 63D option discards SMPL's two terminal hand rotations for SMPL-H.
    """

    def __init__(self, prior_path: str | Path, pose_dim: int = 63):
        super().__init__()
        if isinstance(pose_dim, bool) or pose_dim not in (63, 69):
            raise ValueError("pose_dim must be 63 (SMPL-H body) or 69 (complete SMPL)")
        self.pose_dim = int(pose_dim)
        self.prior_path = Path(prior_path).expanduser().resolve()
        with self.prior_path.open("rb") as handle:
            gmm = pickle.load(handle, encoding="latin1")
        if not isinstance(gmm, dict):
            raise ValueError("Expected a dictionary GMM prior with means/covars/weights")
        means = np.asarray(gmm["means"], dtype=np.float64)
        covariances = np.asarray(gmm["covars"], dtype=np.float64)
        weights = np.asarray(gmm["weights"], dtype=np.float64)
        if (means.ndim != 2 or means.shape[1] != 69
                or covariances.shape != (len(means), 69, 69)
                or weights.shape != (len(means),) or len(means) < 1
                or not all(np.isfinite(x).all() for x in (means, covariances, weights))
                or not (weights > 0).all()):
            raise ValueError("Expected finite 69-dimensional SMPL mixture parameters")
        covariance = covariances[:, :self.pose_dim, :self.pose_dim]
        cholesky = np.linalg.cholesky(covariance)
        log_determinant = 2 * np.log(np.diagonal(cholesky, axis1=1, axis2=2)).sum(axis=1)
        precision = np.linalg.inv(covariance)
        # Original max-mixture convention in the requested pose dimension.
        log_offsets = (0.5 * self.pose_dim * np.log(2 * np.pi)
                       + 0.5 * (log_determinant - log_determinant.min())
                       - np.log(weights))
        self.register_buffer("means", torch.tensor(means[:, :self.pose_dim], dtype=torch.float32))
        self.register_buffer("precisions", torch.tensor(precision, dtype=torch.float32))
        self.register_buffer("log_offsets", torch.tensor(log_offsets, dtype=torch.float32))

    def forward(self, body_pose: torch.Tensor) -> torch.Tensor:
        if body_pose.ndim != 2 or body_pose.shape[1] != self.pose_dim:
            raise ValueError(f"Body prior requires [B,{self.pose_dim}] local axis-angle coordinates")
        difference = body_pose[:, None] - self.means
        quadratic = torch.einsum("bki,kij,bkj->bk", difference, self.precisions, difference)
        return (0.5 * quadratic + self.log_offsets).amin(dim=1)


def _check_cloud(points: torch.Tensor, name: str) -> None:
    if (not isinstance(points, torch.Tensor) or points.ndim != 3
            or points.shape[-1] != 3 or not points.shape[0] or not points.shape[1]
            or not points.is_floating_point() or not bool(torch.isfinite(points).all())):
        raise ValueError(f"{name} must be finite floating-point [B,N,3], with B,N positive")


def _num_pose_joints(decoder):
    # The existing BEHAVE SMPLHDecoder predates this native-decoder property.
    joints = getattr(decoder, "num_pose_joints", 52)
    if isinstance(joints, bool) or not isinstance(joints, int) or joints < 2:
        raise ValueError("decoder.num_pose_joints must be an integer >= 2")
    return joints


def chamfer_root_sum(points: torch.Tensor, vertices: torch.Tensor, *,
                     bidir: int = 0, chunk_size: int = 1024) -> torch.Tensor:
    """Per-sample sqrt(sum squared NN residuals), retaining exact gradients.

    Discrete nearest identities are computed without a graph. Gathered
    residuals retain gradients to both sets. Chunking bounds memory without
    changing the reduction or the scope of nearest-neighbor searches.
    Squared XYZ residuals avoid the expensive D=3 cdist reduction kernel
    and the near-coincidence cancellation of norm-minus-dot products.
    """
    _check_cloud(points, "points")
    _check_cloud(vertices, "vertices")
    if (points.shape[0] != vertices.shape[0] or points.device != vertices.device
            or points.dtype != vertices.dtype):
        raise ValueError("Both point sets must share batch size, device and dtype")
    if (bidir not in (-1, 0, 1) or isinstance(chunk_size, bool)
            or not isinstance(chunk_size, int) or chunk_size < 1):
        raise ValueError("Invalid Chamfer direction or chunk size")
    batch, count = points.shape[:2]
    with torch.no_grad():
        point_indices = []
        vertex_indices = torch.zeros(batch, vertices.shape[1], device=points.device, dtype=torch.long)
        vertex_distances = torch.full((batch, vertices.shape[1]), float("inf"),
                                      device=points.device, dtype=points.dtype)
        for start in range(0, count, chunk_size):
            query = points[:, start:start + chunk_size]
            # Direct squared distances preserve precision near coincident
            # vertices. One reusable scratch bounds memory at two matrices.
            distances = query[:, :, 0, None] - vertices[:, None, :, 0]
            distances.square_()
            scratch = torch.empty_like(distances)
            for axis in (1, 2):
                torch.sub(query[:, :, axis, None], vertices[:, None, :, axis], out=scratch)
                distances.addcmul_(scratch, scratch)
            del scratch
            if bidir != -1:
                point_indices.append(distances.argmin(dim=2))
            if bidir != 1:
                nearest, ids = distances.min(dim=1)
                replace = nearest < vertex_distances
                vertex_indices = torch.where(replace, ids + start, vertex_indices)
                vertex_distances = torch.minimum(vertex_distances, nearest)
    result = points.new_zeros(batch)
    # A tiny clamp defines zero gradient for the exactly coincident case.
    floor = torch.finfo(points.dtype).tiny
    if bidir != -1:
        ids = torch.cat(point_indices, dim=1)
        residuals = points - vertices.gather(1, ids[..., None].expand(-1, -1, 3))
        result = result + residuals.square().sum(dim=(1, 2)).clamp_min(floor).sqrt()
    if bidir != 1:
        residuals = vertices - points.gather(1, vertex_indices[..., None].expand(-1, -1, 3))
        result = result + residuals.square().sum(dim=(1, 2)).clamp_min(floor).sqrt()
    return result



@torch.no_grad()
def regressor_chamfer_initialization(points_m: torch.Tensor, pose6d: torch.Tensor,
                                     betas: torch.Tensor, genders, decoder,
                                     vertex_indices) -> dict[str, torch.Tensor]:
    """Convert saved regressor parameters into the identical physical fit start.

    Reconstruct body size with the existing own-cloud/subset-radius protocol,
    then express its physical similarity transform in the fitter's bounding-box
    frame. No regressor network or GT is accessed here. SciPy's robust rotation
    conversion handles identity and near-pi rotations without a singular trace
    formula. Returned parameters are detached copies in float32 on the input
    device. A collapsed cloud has zero physical scale and cannot be preserved
    exactly with the fitter's positive-scale constraint, so it is rejected.
    """
    from scipy.spatial.transform import Rotation
    from unipoint.models.smplh_regressor import rotation_6d_to_matrix
    from unipoint.modules.geometry import body_from_cloud

    _check_cloud(points_m, "points_m")
    batch = len(points_m)
    num_pose_joints = _num_pose_joints(decoder)
    for name, value, shape in (("pose6d", pose6d, (batch, num_pose_joints, 6)),
                               ("betas", betas, (batch, 10))):
        if (not isinstance(value, torch.Tensor) or value.shape != shape
                or not value.is_floating_point() or not bool(torch.isfinite(value).all())):
            raise ValueError(f"{name} must be finite floating-point {shape}")
    points = points_m.detach().to(dtype=torch.float32)
    rotations = rotation_6d_to_matrix(pose6d.detach().to(device=points.device, dtype=torch.float32))
    copied_betas = betas.detach().to(device=points.device, dtype=torch.float32).clone()
    rotvec = Rotation.from_matrix(rotations.detach().cpu().double().numpy().reshape(-1, 3, 3)).as_rotvec()
    pose = torch.as_tensor(rotvec.reshape(batch, num_pose_joints, 3), device=points.device, dtype=torch.float32)
    decoded = decoder.from_rotations(rotations, copied_betas, genders)
    physical = body_from_cloud(decoded, points, points.new_ones(batch), vertex_indices)
    physical_scale = physical["scale"]
    if not bool((physical_scale > 0).all()):
        raise ValueError("Collapsed clouds cannot preserve a regressor body with positive fitting scale")
    low, high = points.amin(dim=1), points.amax(dim=1)
    center = (low + high) * 0.5
    side = (high - low).amax(dim=1)
    normalization_scale = torch.where(side > 0, side, torch.ones_like(side))
    ids = torch.as_tensor(vertex_indices, device=points.device, dtype=torch.long)
    sampling_vertices = decoded.get("sampling_raw_vertices", decoded["raw_vertices"])
    subset_center = sampling_vertices.double()[:, ids].mean(dim=1)
    physical_translation = physical["cloud_center_m"] - subset_center * physical_scale[:, None]
    # s_fit * (raw + t_fit) * side + center = s_physical * raw + T_physical.
    initial = {
        "pose_axis_angle": pose,
        "betas": copied_betas,
        "trans": (physical_translation - center.double()) / physical_scale[:, None],
        "scale": physical_scale / normalization_scale.double(),
    }
    if not all(bool(torch.isfinite(value).all()) for value in initial.values()):
        raise ValueError("Regressor initialization produced non-finite fitting parameters")
    return {key: value.detach().to(dtype=torch.float32).clone() for key, value in initial.items()}


def _initial_parameters(initial, points, config, num_pose_joints):
    batch = len(points)
    shapes = {"pose_axis_angle": (batch, num_pose_joints, 3), "betas": (batch, 10),
              "trans": (batch, 3), "scale": (batch,)}
    if initial is None:
        return {key: (points.new_ones(shape) if key == "scale" else points.new_zeros(shape))
                for key, shape in shapes.items()}
    if not isinstance(initial, Mapping) or set(initial) != set(shapes):
        raise ValueError("initial_parameters requires exactly pose_axis_angle, betas, trans and scale")
    result = {}
    for key, shape in shapes.items():
        value = initial[key]
        if (not isinstance(value, torch.Tensor) or value.shape != shape
                or not value.is_floating_point() or not bool(torch.isfinite(value).all())):
            raise ValueError(f"Initial {key} must be finite floating-point {shape}")
        result[key] = value.detach().to(device=points.device, dtype=points.dtype).clone()
    if not bool((result["scale"] >= config.min_scale).all()):
        raise ValueError("Initial scale must be at least min_scale; it is never silently clamped")
    return result


def fit_chamfer_body(points_m: torch.Tensor, genders, decoder,
                      prior: nn.Module | None = None,
                      config: ChamferFittingConfig | None = None, *,
                      initial_parameters: Mapping[str, torch.Tensor] | None = None) -> dict[str, torch.Tensor]:
    """Fit independently without GT or known vertex correspondences.

    The decoder supplies num_pose_joints; existing SMPL-H decoders default
    to 52. Native decoder coordinate transforms are used exactly once.
    Normalize by the input bounding-box midpoint and longest side. The
    inverse transform restores meters after optimizing s * (decoded body + t).
    Collapsed clouds use a one-meter divisor and remain in evaluation.
    The default starts at zero pose/shape/translation and unit scale; optional
    initial_parameters supply a copied start in this same fitting frame. Returned
    trans/scale describe the fitting frame; vertices/joints are physical
    meters and must not undergo subsequent GT-dependent scale correction.
    """
    config = config or ChamferFittingConfig()
    _check_cloud(points_m, "points_m")
    num_pose_joints = _num_pose_joints(decoder)
    pose_prior_dim = getattr(prior, "pose_dim", 63)
    if config.pose_prior_weight and (not isinstance(pose_prior_dim, int)
            or pose_prior_dim < 3 or pose_prior_dim % 3
            or pose_prior_dim > (num_pose_joints - 1) * 3):
        raise ValueError("Pose prior dimension exceeds or disagrees with decoder local rotations")
    if prior is None and config.pose_prior_weight:
        raise ValueError("A fixed pose prior is required when pose_prior_weight is positive")
    with torch.inference_mode(False), torch.enable_grad():
        points = points_m.detach().to(dtype=torch.float32).clone()
        low, high = points.amin(dim=1), points.amax(dim=1)
        center = (low + high) * 0.5
        side = (high - low).amax(dim=1)
        normalization_scale = torch.where(side > 0, side, torch.ones_like(side))
        normalized = (points - center[:, None]) / normalization_scale[:, None, None]
        batch = len(points)
        initial = _initial_parameters(initial_parameters, points, config, num_pose_joints)
        pose = nn.Parameter(initial["pose_axis_angle"])
        betas = nn.Parameter(initial["betas"])
        trans = nn.Parameter(initial["trans"])
        scale = nn.Parameter(initial["scale"])
        optimizer = torch.optim.Adam((pose, betas, trans, scale), lr=config.learning_rate)

        def objective():
            decoded = decoder.from_parameters(pose, betas, genders)
            vertices = (decoded["raw_vertices"] + trans[:, None]) * scale[:, None, None]
            data = chamfer_root_sum(normalized, vertices, bidir=config.bidir,
                                    chunk_size=config.nn_chunk_size)
            loss = data + config.beta_weight * betas.square().mean(dim=1)
            if config.pose_prior_weight:
                prior_loss = prior(pose[:, 1:1 + pose_prior_dim // 3].reshape(batch, pose_prior_dim))
                if prior_loss.shape != (batch,):
                    raise ValueError("Pose prior must return one loss per sample")
                loss = loss + config.pose_prior_weight * prior_loss
            return loss, data, decoded, vertices

        initial_loss = initial_data = initial_vertices = initial_joints = None
        for iteration in range(config.iterations):
            loss, data, decoded, vertices = objective()
            if not bool(torch.isfinite(loss).all()):
                raise RuntimeError(f"Non-finite Chamfer fitting loss at iteration {iteration}")
            if iteration == 0:
                initial_loss, initial_data = loss.detach().clone(), data.detach().clone()
                with torch.no_grad():
                    initial_vertices = vertices.detach() * normalization_scale[:, None, None] + center[:, None]
                    joint_start = (decoded["raw_joints"].detach() + trans[:, None]) * scale[:, None, None]
                    initial_joints = joint_start * normalization_scale[:, None, None] + center[:, None]
            optimizer.zero_grad(set_to_none=True)
            # Summation makes each sample's Adam gradients independent of B.
            loss.sum().backward()
            optimizer.step()
            with torch.no_grad():
                scale.clamp_(min=config.min_scale)
            for group in optimizer.param_groups:
                group["lr"] = config.learning_rate * (config.iterations - iteration) / config.iterations

        with torch.no_grad():
            loss, data, decoded, vertices = objective()
            joints = (decoded["raw_joints"] + trans[:, None]) * scale[:, None, None]
            vertices_m = vertices * normalization_scale[:, None, None] + center[:, None]
            joints_m = joints * normalization_scale[:, None, None] + center[:, None]
            result = {
                "pose_axis_angle": pose, "betas": betas, "trans": trans, "scale": scale,
                "vertices": vertices_m, "joints": joints_m,
                "loss": loss, "data_loss": data,
                "initial_loss": initial_loss, "initial_data_loss": initial_data,
                "initial_vertices": initial_vertices, "initial_joints": initial_joints,
                "normalization_center_m": center, "normalization_scale_m": normalization_scale,
            }
            if not all(bool(torch.isfinite(value).all()) for value in result.values()):
                raise RuntimeError("Non-finite final Chamfer fit")
            return {name: value.detach().clone() for name, value in result.items()}



def fit_chamfer_smplh(points_m: torch.Tensor, genders, decoder,
                      prior: nn.Module | None = None,
                      config: ChamferFittingConfig | None = None, *,
                      initial_parameters: Mapping[str, torch.Tensor] | None = None) -> dict[str, torch.Tensor]:
    """Compatibility entry point for BEHAVE's unchanged SMPL-H fitting path."""
    return fit_chamfer_body(points_m, genders, decoder, prior, config,
                            initial_parameters=initial_parameters)
