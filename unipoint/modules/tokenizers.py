"""Point encoders and decoders for the UniPoint transformer.

Grouped encoders use deterministic farthest-point sampling (FPS), KNN patches,
and a shared PointNet with local/global aggregation, as in OmniFit's point
encoders. The decoder restores the original point order through three-neighbor
feature propagation and learned point skip features. No point IDs are learned.

``torch`` is the portable reference geometry backend. ``auto`` optionally uses
``pointnet2_ops`` for CUDA FPS; KNN and interpolation use PyTorch in either case.
All geometry and interpolation arithmetic stays float32 under mixed precision.
FPS uses the reference path for cases the upstream CUDA kernel mishandles:
near-origin coordinates, very large extents, or repeated sampled indices.
"""

from dataclasses import dataclass
from functools import lru_cache
from typing import Tuple

import torch
from torch import Tensor, nn


@dataclass
class TokenizerOutput:
    tokens: Tensor                 # [B, G, D], or [B, N, D] for the MLP
    positions: Tensor              # [B, G, 3]
    point_features: Tensor         # [B, N, D] point skip features
    points: Tensor                 # [B, N, 3], in the original input order
    # PointNet++ retains intermediate abstraction levels for its decoder.
    hierarchy: Tuple[Tuple[Tensor, Tensor], ...] = ()


def _positive_integer(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def _check_points(points: Tensor) -> None:
    if not isinstance(points, Tensor) or points.ndim != 3 or points.shape[-1] != 3:
        raise ValueError("points must have shape [B, N, 3]")
    if points.shape[0] == 0 or points.shape[1] == 0:
        raise ValueError("batch size and point count must be positive")
    if not points.is_floating_point():
        raise ValueError("point coordinates must be floating point")
    if not torch.isfinite(points).all():
        raise ValueError("point coordinates must be finite")


def _point_mlp(input_dim: int, dim: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(input_dim, dim), nn.GELU(), nn.Linear(dim, dim))


def _gather(points: Tensor, indices: Tensor) -> Tensor:
    """Batched indexing for either [B, G] or [B, G, K] indices."""
    batch = torch.arange(points.shape[0], device=points.device)
    batch = batch.reshape((-1,) + (1,) * (indices.ndim - 1))
    return points[batch, indices]


@lru_cache(maxsize=1)
def _cuda_fps():
    try:
        from pointnet2_ops.pointnet2_utils import furthest_point_sample
    except (ImportError, OSError, RuntimeError):
        return None
    return furthest_point_sample


def _try_accelerated_fps(coordinates: Tensor, start: Tensor, count: int, accelerated):
    """Use the optional kernel only when its results satisfy reference semantics.

    Upstream pointnet2_ops skips squared norms <= 1e-3, caps its initial
    distances at 1e10, and can return duplicate indices for coincident points.
    Returning None selects the portable reference implementation instead.
    """
    extent = coordinates.amax(dim=1) - coordinates.amin(dim=1)
    if (coordinates.square().sum(-1) <= 1e-3).any() or (extent.square().sum(-1) >= 1e10).any():
        return None
    # pointnet2_ops starts FPS at index zero. Swap our geometric start into that
    # position, then map its results back to original indices.
    order = torch.arange(coordinates.shape[1], device=coordinates.device).expand(coordinates.shape[0], -1).clone()
    batch = torch.arange(coordinates.shape[0], device=coordinates.device)
    order[batch, start] = 0
    order[:, 0] = start
    sampled = accelerated(_gather(coordinates, order).contiguous(), count).long()
    if (sampled.sort(dim=-1).values.diff(dim=-1) == 0).any():
        return None
    return order.gather(1, sampled)


def _farthest_point_indices(points: Tensor, count: int, backend: str) -> Tensor:
    """FPS begins at the point farthest from the cloud centroid.

    The selected sequence depends on geometry, rather than input indices, except
    when exact distance ties require a choice. Sampling itself is not autograd;
    gathering the selected coordinates later still preserves their gradients.
    """
    count = min(count, points.shape[1])
    with torch.no_grad(), torch.autocast(device_type=points.device.type, enabled=False):
        coordinates = points.detach().float()
        start = ((coordinates - coordinates.mean(dim=1, keepdim=True)) ** 2).sum(-1).argmax(-1)
        accelerated = None
        if backend == "cuda":
            if not points.is_cuda:
                raise RuntimeError("the cuda tokenizer backend requires CUDA point tensors")
            accelerated = _cuda_fps()
            if accelerated is None:
                raise RuntimeError("the cuda tokenizer backend requires compiled pointnet2_ops")
        elif backend == "auto" and points.is_cuda:
            accelerated = _cuda_fps()

        if accelerated is not None:
            sampled = _try_accelerated_fps(coordinates, start, count, accelerated)
            if sampled is not None:
                return sampled

        batch = torch.arange(points.shape[0], device=points.device)
        selected = torch.empty(points.shape[0], count, dtype=torch.long, device=points.device)
        minimum_distance = torch.full(coordinates.shape[:2], float("inf"), device=points.device)
        used = torch.zeros(coordinates.shape[:2], dtype=torch.bool, device=points.device)
        farthest = start
        for index in range(count):
            selected[:, index] = farthest
            used[batch, farthest] = True
            center = coordinates[batch, farthest, None]
            squared_distance = ((coordinates - center) ** 2).sum(-1)
            minimum_distance = torch.minimum(minimum_distance, squared_distance)
            # Do not repeat indices when a cloud contains coincident points.
            farthest = minimum_distance.masked_fill(used, -1).argmax(-1)
        return selected


def _knn_indices(points: Tensor, centers: Tensor, count: int) -> Tensor:
    with torch.no_grad(), torch.autocast(device_type=points.device.type, enabled=False):
        distances = torch.cdist(
            centers.float(), points.float(), compute_mode="donot_use_mm_for_euclid_dist"
        )
        return distances.topk(min(count, points.shape[1]), dim=-1, largest=False).indices


def _interpolate(points: Tensor, centers: Tensor, features: Tensor) -> Tensor:
    """Three-neighbor inverse Euclidean-distance feature interpolation."""
    with torch.autocast(device_type=points.device.type, enabled=False):
        if centers.shape[1] == 1:
            return features.float().expand(-1, points.shape[1], -1).to(features.dtype)
        distances = torch.cdist(
            points.float(), centers.float(), compute_mode="donot_use_mm_for_euclid_dist"
        )
        distances, indices = distances.topk(min(3, centers.shape[1]), dim=-1, largest=False)
        inverse = distances.clamp_min(1e-8).reciprocal()
        weights = inverse / inverse.sum(dim=-1, keepdim=True)
        interpolated = (_gather(features.float(), indices) * weights[..., None]).sum(dim=-2)
        return interpolated.to(features.dtype)


class _SharedPointNet(nn.Module):
    """Shared patch MLP, max aggregate, local/global fusion, max aggregate."""

    def __init__(self, input_dim: int, dim: int):
        super().__init__()
        self.first_mlp = _point_mlp(input_dim, dim)
        self.second_mlp = _point_mlp(2 * dim, dim)

    def forward(self, neighborhoods: Tensor) -> Tensor:
        local = self.first_mlp(neighborhoods.to(self.first_mlp[0].weight.dtype))
        global_feature = local.amax(dim=-2, keepdim=True).expand_as(local)
        return self.second_mlp(torch.cat((local, global_feature), dim=-1)).amax(dim=-2)

    def forward_partitioned(self, relative: Tensor, assignments: Tensor, count: int) -> Tensor:
        """Mean-pool a non-overlapping all-point partition into ``count`` tokens."""
        local = self.first_mlp(relative.to(self.first_mlp[0].weight.dtype))
        global_feature = _partition_mean(local, assignments, count)
        contextual = self.second_mlp(torch.cat(
            (local, _gather(global_feature, assignments)), dim=-1))
        return _partition_mean(contextual, assignments, count)


def _partition_mean(features: Tensor, assignments: Tensor, count: int) -> Tensor:
    """Differentiable per-partition mean for [B,N,D] features."""
    if (features.ndim != 3 or assignments.shape != features.shape[:2]
            or assignments.dtype != torch.long or count < 1):
        raise ValueError("partition pooling requires [B,N,D] features and long [B,N] assignments")
    indices = assignments[..., None].expand_as(features)
    pooled = features.new_zeros(features.shape[0], count, features.shape[2])
    pooled.scatter_add_(1, indices, features)
    totals = features.new_zeros(features.shape[0], count, 1)
    totals.scatter_add_(1, assignments[..., None], features.new_ones((*assignments.shape, 1)))
    if (totals == 0).any():
        raise ValueError("all FPS Voronoi partitions must contain their center")
    return pooled / totals


class _Tokenizer(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        _positive_integer("dim", dim)
        self.dim = dim

    def _check_decode(self, tokens: Tensor, encoding: TokenizerOutput) -> None:
        if not isinstance(encoding, TokenizerOutput):
            raise ValueError("encoding must be a TokenizerOutput")
        if not isinstance(tokens, Tensor) or tokens.shape != encoding.tokens.shape:
            raise ValueError("transformed tokens must have the same [B, G, D] shape as encoding.tokens")
        if tokens.ndim != 3 or tokens.shape[-1] != self.dim or not tokens.is_floating_point():
            raise ValueError("transformed tokens must be floating point with the tokenizer feature dimension")
        if tokens.device != encoding.points.device:
            raise ValueError("transformed tokens and encoding must be on the same device")


class MLPTokenizer(_Tokenizer):
    """A pointwise 3 -> D -> D embedding with one token per input point."""

    def __init__(self, dim: int):
        super().__init__(dim)
        self.point_mlp = _point_mlp(3, dim)

    def forward(self, points: Tensor) -> TokenizerOutput:
        _check_points(points)
        tokens = self.point_mlp(points.to(self.point_mlp[0].weight.dtype))
        return TokenizerOutput(tokens, points.float(), tokens, points)

    def decode(self, transformed_tokens: Tensor, encoding: TokenizerOutput) -> Tensor:
        self._check_decode(transformed_tokens, encoding)
        return transformed_tokens


class PointNetGroupTokenizer(_Tokenizer):
    """One FPS/KNN abstraction level followed by point feature propagation."""

    def __init__(self, dim: int, num_groups: int = 128, group_size: int = 32, backend: str = "auto"):
        super().__init__(dim)
        _positive_integer("num_groups", num_groups)
        _positive_integer("group_size", group_size)
        if backend not in ("auto", "torch", "cuda"):
            raise ValueError("backend must be auto, torch or cuda")
        self.num_groups = num_groups
        self.group_size = group_size
        self.backend = backend
        self.patch_encoder = _SharedPointNet(3, dim)
        self.center_mlp = _point_mlp(3, dim)
        self.point_mlp = _point_mlp(3, dim)
        self.fusion = _point_mlp(2 * dim, dim)

    def _group(self, points: Tensor, count: int):
        positions = _gather(points.float(), _farthest_point_indices(points, count, self.backend))
        neighbors = _knn_indices(points, positions, self.group_size)
        with torch.autocast(device_type=points.device.type, enabled=False):
            relative = _gather(points.float(), neighbors) - positions[:, :, None]
        return positions, neighbors, relative

    def forward(self, points: Tensor) -> TokenizerOutput:
        _check_points(points)
        positions, _, relative = self._group(points, self.num_groups)
        tokens = self.patch_encoder(relative) + self.center_mlp(positions.to(self.center_mlp[0].weight.dtype))
        skip = self.point_mlp(points.to(self.point_mlp[0].weight.dtype))
        return TokenizerOutput(tokens, positions, skip, points)

    def decode(self, transformed_tokens: Tensor, encoding: TokenizerOutput) -> Tensor:
        self._check_decode(transformed_tokens, encoding)
        features = _interpolate(encoding.points, encoding.positions, transformed_tokens)
        return self.fusion(torch.cat((features, encoding.point_features.to(features.dtype)), dim=-1))


class FPSVoronoiTokenizer(PointNetGroupTokenizer):
    """FPS anchors with an all-point nearest-anchor partition and mean pooling.

    Every input point belongs to exactly one token. ``group_size`` is retained
    only so the learned module/state-dict structure stays exactly compatible
    with ``PointNetGroupTokenizer`` checkpoints; it does not truncate a group.
    """

    def _partition(self, points: Tensor, count: int):
        center_indices = _farthest_point_indices(points, count, self.backend)
        positions = _gather(points.float(), center_indices)
        with torch.no_grad(), torch.autocast(device_type=points.device.type, enabled=False):
            distances = torch.cdist(
                positions.float(), points.float(), compute_mode="donot_use_mm_for_euclid_dist"
            )
            assignments = distances.argmin(dim=1)
            groups = torch.arange(positions.shape[1], device=points.device).expand(points.shape[0], -1)
            # Exact coordinate ties must not leave a sampled partition empty.
            assignments.scatter_(1, center_indices, groups)
        with torch.autocast(device_type=points.device.type, enabled=False):
            relative = points.float() - _gather(positions, assignments)
        return positions, center_indices, assignments, relative

    def forward(self, points: Tensor) -> TokenizerOutput:
        _check_points(points)
        positions, _, assignments, relative = self._partition(points, min(self.num_groups, points.shape[1]))
        tokens = self.patch_encoder.forward_partitioned(
            relative, assignments, positions.shape[1])
        tokens = tokens + self.center_mlp(positions.to(self.center_mlp[0].weight.dtype))
        skip = self.point_mlp(points.to(self.point_mlp[0].weight.dtype))
        return TokenizerOutput(tokens, positions, skip, points)


class PointNet2Tokenizer(PointNetGroupTokenizer):
    """Two PointNet++ abstraction levels with hierarchical propagation.

    Level one retains up to 4G centers; level two produces up to G transformer
    tokens. Each level groups its own input set, and the second encoder consumes
    both relative coordinates and the learned first-level features. Decoding
    interpolates G -> 4G -> N and fuses a learned skip at each resolution.
    """

    def __init__(self, dim: int, num_groups: int = 128, group_size: int = 32, backend: str = "auto"):
        super().__init__(dim, num_groups, group_size, backend)
        self.second_patch_encoder = _SharedPointNet(3 + dim, dim)
        self.second_center_mlp = _point_mlp(3, dim)
        self.level_fusion = _point_mlp(2 * dim, dim)

    def forward(self, points: Tensor) -> TokenizerOutput:
        _check_points(points)
        first_positions, _, relative = self._group(points, 4 * self.num_groups)
        first_features = self.patch_encoder(relative) + self.center_mlp(
            first_positions.to(self.center_mlp[0].weight.dtype)
        )
        positions, neighbors, second_relative = self._group(first_positions, self.num_groups)
        neighborhoods = torch.cat((second_relative.to(first_features.dtype), _gather(first_features, neighbors)), dim=-1)
        tokens = self.second_patch_encoder(neighborhoods) + self.second_center_mlp(
            positions.to(self.second_center_mlp[0].weight.dtype)
        )
        skip = self.point_mlp(points.to(self.point_mlp[0].weight.dtype))
        return TokenizerOutput(tokens, positions, skip, points, ((first_positions, first_features),))

    def decode(self, transformed_tokens: Tensor, encoding: TokenizerOutput) -> Tensor:
        self._check_decode(transformed_tokens, encoding)
        if len(encoding.hierarchy) != 1:
            raise ValueError("pointnet2 decoding requires its first-level encoding")
        first_positions, first_features = encoding.hierarchy[0]
        features = _interpolate(first_positions, encoding.positions, transformed_tokens)
        features = self.level_fusion(torch.cat((features, first_features.to(features.dtype)), dim=-1))
        features = _interpolate(encoding.points, first_positions, features)
        return self.fusion(torch.cat((features, encoding.point_features.to(features.dtype)), dim=-1))


def build_tokenizer(kind: str, dim: int, num_groups: int = 128, group_size: int = 32, backend: str = "auto") -> _Tokenizer:
    """Build a learned tokenizer; linear projection lives in models/transformer.py."""
    _positive_integer("dim", dim)
    _positive_integer("num_groups", num_groups)
    _positive_integer("group_size", group_size)
    if backend not in ("auto", "torch", "cuda"):
        raise ValueError("backend must be auto, torch or cuda")
    if kind == "mlp":
        return MLPTokenizer(dim)
    if kind == "pointnet_group":
        return PointNetGroupTokenizer(dim, num_groups, group_size, backend)
    if kind == "fps_voronoi":
        return FPSVoronoiTokenizer(dim, num_groups, group_size, backend)
    if kind == "pointnet2":
        return PointNet2Tokenizer(dim, num_groups, group_size, backend)
    raise ValueError("kind must be mlp, pointnet_group, fps_voronoi or pointnet2")
