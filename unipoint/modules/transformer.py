"""Reusable time embedding, point checks, and conditioned Transformer blocks."""

import math
from typing import Union

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def batch_time(time: Union[float, Tensor], points: Tensor) -> Tensor:
    """Return float32 [B] time; accept a scalar or one value per sample."""
    time = torch.as_tensor(time, device=points.device, dtype=torch.float32)
    if time.ndim == 0:
        time = time.expand(points.shape[0])
    if time.shape != (points.shape[0],):
        raise ValueError("time must be a scalar or have shape [B]")
    if not torch.isfinite(time).all() or ((time < 0) | (time > 1)).any():
        raise ValueError("time must be finite and lie in [0, 1]")
    return time

def check_points(points: Tensor) -> None:
    if points.ndim != 3 or points.shape[-1] != 3:
        raise ValueError("points must have shape [B, N, 3]")
    if points.shape[0] == 0 or points.shape[1] == 0:
        raise ValueError("batch size and point count must be positive")
    if not points.is_floating_point():
        raise ValueError("point coordinates must be floating point")

def modulate(tokens: Tensor, shift: Tensor, scale: Tensor) -> Tensor:
    return tokens * (1 + scale[:, None]) + shift[:, None]

class TimeEmbedding(nn.Module):
    def __init__(self, hidden_dim: int, frequency_dim: int = 128):
        super().__init__()
        frequencies = torch.exp(
            -math.log(10000) * torch.arange(frequency_dim // 2).float()
            / (frequency_dim // 2)
        )
        self.register_buffer("frequencies", frequencies, persistent=False)
        self.mlp = nn.Sequential(
            nn.Linear(frequency_dim, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, time: Tensor) -> Tensor:
        angles = time[:, None] * self.frequencies[None]
        embedding = torch.cat([angles.cos(), angles.sin()], dim=-1)
        return self.mlp(embedding.to(self.mlp[0].weight.dtype))

class PointBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        dim = config.hidden_dim
        self.norm_attention = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.attention = nn.MultiheadAttention(
            dim, config.num_heads, dropout=config.dropout, batch_first=True,
        )
        self.point_rope = None
        if config.positional_encoding == "pointrope":
            from unipoint.modules.point_rope import PointRotaryEmbedding
            self.point_rope = PointRotaryEmbedding(dim // config.num_heads,
                base=config.point_rope_base, scale=config.point_rope_scale)
        self.norm_mlp = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.mlp = nn.Sequential(
            nn.Linear(dim, int(dim * config.mlp_ratio)), nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(int(dim * config.mlp_ratio), dim),
        )
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))

    def forward(self, tokens: Tensor, condition: Tensor, rotary=None) -> Tensor:
        shift_a, scale_a, gate_a, shift_m, scale_m, gate_m = (
            self.modulation(condition).chunk(6, dim=-1)
        )
        query = modulate(self.norm_attention(tokens), shift_a, scale_a)
        if self.point_rope is None:
            attended = self.attention(query, query, query, need_weights=False)[0]
        else:
            if rotary is None:
                raise ValueError("PointROPE attention requires token-coordinate phases")
            batch, count, dim = query.shape
            heads = self.attention.num_heads
            # Retain the same projection parameters and checkpoint keys as MHA.
            qkv = F.linear(query, self.attention.in_proj_weight, self.attention.in_proj_bias)
            q, k, v = qkv.reshape(batch, count, 3, heads, dim // heads).permute(2, 0, 3, 1, 4).unbind(0)
            q = self.point_rope.apply_rotary(q, rotary)
            k = self.point_rope.apply_rotary(k, rotary)
            attended = F.scaled_dot_product_attention(q, k, v,
                dropout_p=self.attention.dropout if self.training else 0.0)
            attended = attended.transpose(1, 2).reshape(batch, count, dim)
            attended = F.linear(attended, self.attention.out_proj.weight, self.attention.out_proj.bias)
        tokens = tokens + gate_a[:, None] * attended
        tokens = tokens + gate_m[:, None] * self.mlp(
            modulate(self.norm_mlp(tokens), shift_m, scale_m)
        )
        return tokens
