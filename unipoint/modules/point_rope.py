"""Continuous-coordinate PointROPE, adapted from LitePT's axial rotation.

Reference: inspiration/LitePT-main/libs/pointrope/pointrope_torch.py.
The original implementation indexes integer grid coordinates. Here angles use
the current continuous XYZ coordinates directly, including negative positions.
For a head width not divisible by six, the largest multiple-of-six prefix is
rotated equally across XYZ and the remaining channels pass through unchanged.

MIT License
Copyright (c) 2025 Photogrammetry and Remote Sensing Lab

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

import math

import torch
from torch import Tensor, nn


class PointRotaryEmbedding(nn.Module):
    """Rotate Q/K in [B,H,N,D] using the corresponding [B,N,3] coordinates."""

    def __init__(self, head_dim: int, base: float = 100.0, scale: float = 1.0):
        super().__init__()
        if isinstance(head_dim, bool) or not isinstance(head_dim, int) or head_dim < 6:
            raise ValueError("PointROPE head_dim must be an integer of at least 6")
        if not math.isfinite(base) or base <= 0:
            raise ValueError("PointROPE base must be positive and finite")
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError("PointROPE scale must be positive and finite")
        self.head_dim = head_dim
        self.axis_dim = 2 * (head_dim // 6)
        self.rotary_dim = 3 * self.axis_dim
        self.base, self.scale = float(base), float(scale)

    def prepare(self, positions: Tensor):
        """Compute FP32 phases once for reuse by every attention block."""
        if positions.ndim != 3 or positions.shape[-1] != 3 or not positions.is_floating_point():
            raise ValueError("PointROPE positions must be floating [B,N,3] coordinates")
        if not torch.isfinite(positions).all():
            raise ValueError("PointROPE positions must be finite")
        with torch.autocast(device_type=positions.device.type, enabled=False):
            powers = torch.arange(0, self.axis_dim, 2, device=positions.device, dtype=torch.float32) / self.axis_dim
            inv_freq = self.scale / (self.base ** powers)
            angles = positions.float()[..., None] * inv_freq
            # LitePT pairs the first and second halves of each axis subspace.
            angles = torch.cat((angles, angles), dim=-1)[:, None]
            return angles.cos(), angles.sin()

    def apply_rotary(self, tokens: Tensor, cos_sin):
        if tokens.ndim != 4 or tokens.shape[-1] != self.head_dim:
            raise ValueError("PointROPE tokens must have shape [B,H,N,head_dim]")
        cos, sin = cos_sin
        expected = (tokens.shape[0], 1, tokens.shape[2], 3, self.axis_dim)
        if cos.shape != expected or sin.shape != expected or cos.device != tokens.device or sin.device != tokens.device:
            raise ValueError("PointROPE phases differ from the token batch, positions or device")
        with torch.autocast(device_type=tokens.device.type, enabled=False):
            part = tokens[..., :self.rotary_dim].float().reshape(*tokens.shape[:-1], 3, self.axis_dim)
            first, second = part.chunk(2, dim=-1)
            rotated = (part * cos + torch.cat((-second, first), dim=-1) * sin).flatten(-2).to(tokens.dtype)
            return torch.cat((rotated, tokens[..., self.rotary_dim:]), dim=-1)

    def forward(self, tokens: Tensor, positions: Tensor) -> Tensor:
        return self.apply_rotary(tokens, self.prepare(positions))
