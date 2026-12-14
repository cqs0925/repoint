"""Differentiable, point-count-independent Chamfer distance for body training."""
from __future__ import annotations

import torch

from unipoint.modules.geometry import prepare_regressor_cloud


def symmetric_squared_chamfer(first, second):
    """Half the sum of directional mean squared Euclidean nearest distances.

    Discrete nearest-neighbour selection needs no autograd graph. Gathering
    the selected points retains the exact piecewise gradients to both clouds,
    including at coincident points, without differentiating through sqrt(0).
    """
    if (first.ndim != 3 or second.ndim != 3 or first.shape[-1] != 3
            or second.shape[-1] != 3 or first.shape[0] != second.shape[0]
            or min(first.shape[:2]) < 1 or second.shape[1] < 1):
        raise ValueError("Chamfer requires nonempty [B,N,3] and [B,M,3] clouds")
    with torch.no_grad():
        distances = torch.cdist(first.detach(), second.detach())
        nearest_second = distances.argmin(dim=2)
        nearest_first = distances.argmin(dim=1)
    paired_second = second.gather(1, nearest_second[..., None].expand(-1, -1, 3))
    paired_first = first.gather(1, nearest_first[..., None].expand(-1, -1, 3))
    return 0.5 * ((first - paired_second).square().sum(-1).mean()
                  + (second - paired_first).square().sum(-1).mean())


def body_cloud_chamfer(decoded, input_points, vertex_indices):
    """Fit the predicted fixed body FPS to its own-cloud-normalized input.

    Both point sets use their own subset centroid and max radius, exactly as
    body_from_cloud's inference reconstruction expressed in input-radius units.
    No GT geometry/size or pelvis alignment enters this term. Native SMPL-X
    predictions use their cache's SMPL sampling projection where applicable.
    """
    vertices = decoded.get("sampling_raw_vertices", decoded["raw_vertices"])
    predicted = prepare_regressor_cloud(vertices[:, vertex_indices].float())[0]
    observed = prepare_regressor_cloud(input_points.float())[0]
    return symmetric_squared_chamfer(predicted, observed)
