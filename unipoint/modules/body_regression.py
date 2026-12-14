"""Local point neighborhoods and attention for frozen body regression."""
import torch
from torch import nn
from unipoint.modules.tokenizers import (
    _SharedPointNet, _farthest_point_indices, _gather, _knn_indices,
)


class LocalPointAttentionEncoder(nn.Module):
    """Geometry-defined FPS/KNN patches with cross-patch self-attention."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        width = config.width
        self.patch_encoder = _SharedPointNet(3, width)
        self.position = nn.Sequential(nn.Linear(3, width), nn.GELU(), nn.Linear(width, width))
        # Construct separately so layers do not start with identical weights.
        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(width, config.num_heads, dim_feedforward=4 * width,
                                       dropout=config.dropout, activation="gelu",
                                       batch_first=True, norm_first=True)
            for _ in range(config.depth)
        ])
        self.norm = nn.LayerNorm(width)

    def forward(self, points):
        coordinates = points.float()
        centers = _gather(coordinates, _farthest_point_indices(
            coordinates, self.config.num_groups, self.config.tokenizer_backend))
        neighbors = _knn_indices(coordinates, centers, self.config.group_size)
        relative = _gather(coordinates, neighbors) - centers[:, :, None]
        tokens = self.patch_encoder(relative) + self.position(centers)
        for block in self.blocks:
            tokens = block(tokens)
        tokens = self.norm(tokens)
        return torch.cat((tokens.amax(dim=1), tokens.mean(dim=1)), dim=-1)
