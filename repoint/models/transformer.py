"""Point tokens + time-conditioned Transformer -> absolute clean XYZ."""

import math
from dataclasses import asdict, dataclass
from typing import Union

import torch
from torch import Tensor, nn
from repoint.modules.transformer import TimeEmbedding, PointBlock, batch_time, check_points, modulate


@dataclass
class DenoiserConfig:
    hidden_dim: int = 128
    depth: int = 4
    num_heads: int = 4
    mlp_ratio: float = 4.0
    dropout: float = 0.0
    tokenizer: str = "linear"
    num_groups: int = 128
    group_size: int = 32
    tokenizer_backend: str = "auto"
    positional_encoding: str = "none"
    point_rope_base: float = 100.0
    point_rope_scale: float = 1.0

    def serialized(self) -> dict:
        """Keep checkpoint/config dictionaries exact when RoPE is off."""
        values = asdict(self)
        if self.positional_encoding == "none":
            for name in ("positional_encoding", "point_rope_base", "point_rope_scale"):
                values.pop(name)
        return values


MODEL_PRESETS = {
    "tiny": {"hidden_dim": 128, "depth": 4, "num_heads": 4},
    "small": {"hidden_dim": 256, "depth": 8, "num_heads": 8},
    "large": {"hidden_dim": 512, "depth": 16, "num_heads": 8},
    "huge": {"hidden_dim": 768, "depth": 24, "num_heads": 12},
}


def model_config_for_size(size: str = "large", **overrides) -> DenoiserConfig:
    """Named backbone sizes; explicit dimensions can override a preset."""
    if size not in MODEL_PRESETS:
        raise ValueError(f"Unknown model size {size!r}; choose {tuple(MODEL_PRESETS)}")
    values = dict(MODEL_PRESETS[size])
    values.update({name: value for name, value in overrides.items() if value is not None})
    return DenoiserConfig(**values)


class PointDenoiser(nn.Module):
    """Predict x directly from z_t [B,N,3] and time [B].

    Linear/MLP tokenizers preserve one point per token. Group tokenizers encode
    local patches, then interpolate their transformed features to the original
    N points before the clean XYZ head. No fixed point IDs are introduced.
    The output head always predicts absolute XYZ with the input point ordering.
    """

    def __init__(self, config: DenoiserConfig = None):
        super().__init__()
        self.config = config or DenoiserConfig()
        c = self.config
        if c.hidden_dim < 1 or c.depth < 1 or c.num_heads < 1:
            raise ValueError("hidden_dim, depth and num_heads must be positive")
        if c.hidden_dim % c.num_heads:
            raise ValueError("hidden_dim must be divisible by num_heads")
        if not math.isfinite(c.mlp_ratio) or int(c.hidden_dim * c.mlp_ratio) < 1:
            raise ValueError("mlp_ratio must give a positive MLP width")
        if not 0 <= c.dropout < 1:
            raise ValueError("dropout must lie in [0, 1)")
        if c.tokenizer not in ("linear", "mlp", "pointnet_group", "fps_voronoi", "pointnet2"):
            raise ValueError("tokenizer must be linear, mlp, pointnet_group, fps_voronoi or pointnet2")
        if c.num_groups < 1 or c.group_size < 1:
            raise ValueError("num_groups and group_size must be positive")
        if c.tokenizer_backend not in ("auto", "torch", "cuda"):
            raise ValueError("tokenizer_backend must be auto, torch or cuda")
        if c.positional_encoding not in ("none", "pointrope"):
            raise ValueError("positional_encoding must be none or pointrope")
        if not math.isfinite(c.point_rope_base) or c.point_rope_base <= 0:
            raise ValueError("point_rope_base must be positive and finite")
        if not math.isfinite(c.point_rope_scale) or c.point_rope_scale <= 0:
            raise ValueError("point_rope_scale must be positive and finite")
        self.tokenizer = None
        if c.tokenizer == "linear":
            # Preserve checkpoint keys and exact architecture.
            self.point_embed = nn.Linear(3, c.hidden_dim)
        else:
            from repoint.modules.tokenizers import build_tokenizer
            self.point_embed = nn.Identity()
            self.tokenizer = build_tokenizer(c.tokenizer, c.hidden_dim,
                num_groups=c.num_groups, group_size=c.group_size,
                backend=c.tokenizer_backend)
        self.time_embed = TimeEmbedding(c.hidden_dim)
        self.blocks = nn.ModuleList([PointBlock(c) for _ in range(c.depth)])
        self.final_norm = nn.LayerNorm(c.hidden_dim, elementwise_affine=False, eps=1e-6)
        self.final_modulation = nn.Sequential(
            nn.SiLU(), nn.Linear(c.hidden_dim, 2 * c.hidden_dim),
        )
        self.head = nn.Linear(c.hidden_dim, 3)
        self.initialize_weights()

    def initialize_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        for block in self.blocks:
            nn.init.zeros_(block.modulation[-1].weight)
            nn.init.zeros_(block.modulation[-1].bias)
        nn.init.normal_(self.time_embed.mlp[0].weight, std=0.02)
        nn.init.normal_(self.time_embed.mlp[2].weight, std=0.02)
        nn.init.zeros_(self.final_modulation[-1].weight)
        nn.init.zeros_(self.final_modulation[-1].bias)
        # Same adaLN-zero / zero clean-output initialization as the JiT source.
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, noisy_points: Tensor, time: Union[float, Tensor]) -> Tensor:
        check_points(noisy_points)
        time = batch_time(time, noisy_points)
        condition = self.time_embed(time)
        encoding = None
        if self.tokenizer is None:
            tokens = self.point_embed(noisy_points)
            positions = noisy_points
        else:
            encoding = self.tokenizer(noisy_points)
            tokens = encoding.tokens
            positions = encoding.positions
        rotary = (self.blocks[0].point_rope.prepare(positions)
                  if self.blocks[0].point_rope is not None else None)
        for block in self.blocks:
            tokens = block(tokens, condition, rotary)
        if encoding is not None:
            tokens = self.tokenizer.decode(tokens, encoding)
        shift, scale = self.final_modulation(condition).chunk(2, dim=-1)
        return self.head(modulate(self.final_norm(tokens), shift, scale))
