"""Local attention encoder and learned iterative pose/shape updates.

The updates are a fixed feed-forward network, with no test-time optimization,
body fitting, or access to ground truth. Output conventions match the original
PointNet regressors so the frozen physical decoder/evaluation stay unchanged.
"""
import torch
from torch import nn
from torch.nn import functional as F
from unipoint.modules.body_regression import LocalPointAttentionEncoder


class LocalAttentionBodyRegressor(nn.Module):
    def __init__(self, config, num_joints, num_genders):
        super().__init__()
        self.num_joints, self.num_genders = num_joints, num_genders
        self.iterations = config.iterations
        self.encoder = LocalPointAttentionEncoder(config)
        hidden, state_dim = config.hidden_dim, num_joints * 6 + 10
        self.context = nn.Sequential(nn.Linear(2 * config.width + num_genders, hidden),
                                     nn.LayerNorm(hidden), nn.GELU())
        self.update = nn.Sequential(
            nn.Linear(hidden + state_dim, hidden), nn.LayerNorm(hidden), nn.GELU(),
            nn.Dropout(config.dropout), nn.Linear(hidden, hidden), nn.GELU(),
            nn.Dropout(config.dropout), nn.Linear(hidden, state_dim),
        )
        nn.init.zeros_(self.update[-1].weight)
        nn.init.zeros_(self.update[-1].bias)
        initial = torch.cat((torch.tensor([1., 0., 0., 0., 1., 0.]).repeat(num_joints),
                             torch.zeros(10)))
        self.register_buffer("initial_state", initial)

    def forward(self, points, gender_indices):
        features = self.encoder(points)
        metadata = F.one_hot(gender_indices, self.num_genders).to(features.dtype)
        context = self.context(torch.cat((features, metadata), dim=-1))
        state = self.initial_state.to(context.dtype).expand(len(points), -1)
        for _ in range(self.iterations):
            state = state + self.update(torch.cat((context, state), dim=-1))
        return {"pose6d": state[:, :-10].reshape(-1, self.num_joints, 6),
                "betas": state[:, -10:]}
