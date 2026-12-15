"""Inference-only coordinate conversion for source-frame bridge endpoints.

The bridge output remains in the measured input's coordinate frame. The frozen
clean-cloud regressor receives an independently canonicalized cloud, and its
decoded body is fitted to that cloud's physical size using the same fixed
vertex subset used to train the point model. Ground-truth geometry is never an
argument to either conversion.
"""
from __future__ import annotations

from collections.abc import Mapping

import torch


SOURCE_FRAME_V1 = "source_frame_v1"
PHYSICAL_SIZE_PROTOCOL = "own_cloud_same_vertex_subset_radius_v1"


def bridge_endpoint_frame(checkpoint: Mapping) -> str:
    """Require the explicit measured-source endpoint coordinate protocol."""
    config = checkpoint.get("bridge_config")
    if not isinstance(config, Mapping) or config.get("endpoint_frame") != SOURCE_FRAME_V1:
        raise ValueError("Bridge checkpoint requires explicit source_frame_v1 endpoint_frame")
    return SOURCE_FRAME_V1


def prepare_regressor_cloud(points: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return own-mean/max-radius canonical points, center [B,3], radius [B].

    A collapsed prediction remains a finite zero cloud; its true zero radius
    is retained so reconstruction and metrics cannot silently hide collapse.
    """
    if (points.ndim != 3 or points.shape[-1] != 3 or points.shape[0] < 1
            or points.shape[1] < 1 or not points.is_floating_point()
            or not bool(torch.isfinite(points).all())):
        raise ValueError("Regressor cloud must contain finite floating-point [B,N,3] points")
    value = points.float() if points.dtype in (torch.float16, torch.bfloat16) else points
    center = value.mean(dim=1)
    centered = value - center[:, None, :]
    radius = torch.linalg.vector_norm(centered, dim=-1).amax(dim=1)
    divisor = torch.where(radius > 0, radius, torch.ones_like(radius))
    return centered / divisor[:, None, None], center, radius


def regressor_input_normalization(config: Mapping) -> str:
    """Read the clean-body regressor input policy."""
    policy = config.get("regressor_input_normalization", "full_mesh")
    if policy not in ("full_mesh", "own_cloud"):
        raise ValueError(f"Unsupported regressor_input_normalization: {policy}")
    nested = config.get("config", config.get("training_config"))
    if isinstance(nested, Mapping) and regressor_input_normalization(nested) != policy:
        raise ValueError("Regressor checkpoint and training config normalization disagree")
    return policy


def regressor_training_cloud(points: torch.Tensor, policy: str = "full_mesh") -> torch.Tensor:
    """Normalize only the network input, retaining original target geometry."""
    regressor_input_normalization({"regressor_input_normalization": policy})
    return prepare_regressor_cloud(points)[0] if policy == "own_cloud" else points


def regressor_evaluation_cloud(points: torch.Tensor, policy: str = "full_mesh", *,
                               clean: bool) -> torch.Tensor:
    """Apply the saved clean-body input policy to source-frame observations."""
    regressor_input_normalization({"regressor_input_normalization": policy})
    if policy == "own_cloud" or not clean:
        return prepare_regressor_cloud(points)[0]
    return points


def body_from_cloud(decoded: Mapping[str, torch.Tensor], cloud: torch.Tensor,
                    input_radius_m: torch.Tensor, vertex_indices: torch.Tensor,
                    input_center_m: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
    """Recover a predicted body in meters from its input cloud, without GT.

    ``cloud`` is source-frame XYZ; ``input_radius_m`` is the measured source
    normalization radius, or the known clean-input radius for the clean floor.
    The estimated body scale equals the cloud's centered radius in meters
    divided by the centered radius of the decoder's *same fixed vertex subset*.
    The subset centroid is translated onto the cloud centroid. Optional source
    center places both in world meters; pelvis-aligned metrics do not need it.
    A sampling topology transfer uses ``sampling_raw_vertices`` for the subset
    moments while returning the original native mesh and joints in meters.
    """
    _, cloud_center, cloud_radius = prepare_regressor_cloud(cloud.double())
    vertices, joints = decoded["raw_vertices"].double(), decoded["raw_joints"].double()
    if (vertices.ndim != 3 or vertices.shape[-1] != 3 or joints.ndim != 3
            or joints.shape[-1] != 3 or vertices.shape[0] != cloud.shape[0]
            or joints.shape[0] != cloud.shape[0] or vertices.device != cloud.device
            or joints.device != cloud.device or not bool(torch.isfinite(vertices).all())
            or not bool(torch.isfinite(joints).all())):
        raise ValueError("Decoded raw geometry must match the finite cloud batch and device")
    ids = torch.as_tensor(vertex_indices, device=vertices.device, dtype=torch.long)
    sampling_vertices = decoded.get("sampling_raw_vertices", vertices).double()
    if (sampling_vertices.ndim != 3 or sampling_vertices.shape[0] != vertices.shape[0]
            or sampling_vertices.shape[-1] != 3 or sampling_vertices.device != vertices.device
            or not bool(torch.isfinite(sampling_vertices).all())):
        raise ValueError("Invalid decoded sampling topology")
    if (ids.ndim != 1 or ids.numel() != cloud.shape[1] or ids.numel() < 1
            or bool((ids < 0).any()) or bool((ids >= sampling_vertices.shape[1]).any())
            or ids.unique().numel() != ids.numel()):
        raise ValueError("Point subset must contain one distinct valid vertex ID per cloud point")
    _, subset_center, subset_radius = prepare_regressor_cloud(sampling_vertices[:, ids])
    if not bool((subset_radius > 0).all()):
        raise ValueError("Predicted body subset has zero physical radius")
    input_radius = torch.as_tensor(input_radius_m, device=cloud.device, dtype=torch.float64).reshape(-1)
    if (input_radius.shape != (cloud.shape[0],) or not bool(torch.isfinite(input_radius).all())
            or not bool((input_radius > 0).all())):
        raise ValueError("Input normalization radii must be positive meters for every cloud")
    cloud_center_m = cloud_center * input_radius[:, None]
    if input_center_m is not None:
        origin = torch.as_tensor(input_center_m, device=cloud.device, dtype=torch.float64)
        if origin.shape != cloud_center_m.shape or not bool(torch.isfinite(origin).all()):
            raise ValueError("Input centers must be finite [B,3] meters")
        cloud_center_m = cloud_center_m + origin
    cloud_radius_m = cloud_radius * input_radius
    scale = cloud_radius_m / subset_radius
    translation = cloud_center_m - subset_center * scale[:, None]
    return {
        "vertices": vertices * scale[:, None, None] + translation[:, None, :],
        "joints": joints * scale[:, None, None] + translation[:, None, :],
        "scale": scale,
        "cloud_center_m": cloud_center_m,
        "cloud_radius_m": cloud_radius_m,
        "predicted_subset_radius_m": subset_radius,
    }


def source_frame_metric_protocol(policy: str = "full_mesh") -> dict[str, str]:
    """Describe reconstruction from each input cloud and its vertex subset."""
    regressor_input_normalization({"regressor_input_normalization": policy})
    result = {
        "coordinate_protocol": SOURCE_FRAME_V1,
        "physical_size_protocol": PHYSICAL_SIZE_PROTOCOL,
        "physical_scale": (
            "Each predicted raw body is scaled by the input cloud's own centered radius in meters "
            "divided by its predicted same fixed vertex subset radius. Original and bridge use only "
            "measured source radius; clean floor uses known clean-input radius. GT geometry never rescales "
            "original or bridge predictions."
        ),
        "prediction_normalization": (
            "Clean floor keeps its prepared full-mesh canonical regressor input. Original and bridge "
            "regressor inputs use their own cloud mean and max radius; completed bridge clouds remain "
            "in source coordinates for physical reconstruction."
        ),
    }

    if policy == "own_cloud":
        result["regressor_input_normalization"] = policy
        result["prediction_normalization"] = (
            "Regressor training, clean, raw sensory input and diffusion inputs all use their own "
            "cloud mean and max radius. Original physical clouds remain unchanged for body-size "
            "reconstruction; no ground-truth geometry normalizes sensory predictions."
        )
    return result
