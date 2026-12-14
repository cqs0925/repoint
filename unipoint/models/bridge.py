"""Paired point-cloud Schrödinger bridge inspired by I2SB.

Time follows UniPoint's convention: t=0 is the measured/corrupted source,
t=1 is clean. This reverses the clean-to-corrupted convention in the I2SB
paper (https://proceedings.mlr.press/v202/liu23ai.html). Its analytic bridge
marginal (Eq. 11), score objective (Eq. 12), and Brownian DDPM posterior
(Eq. 4) are adapted to direct clean-XYZ prediction without changing UniPoint.

The source distribution may be non-Gaussian. Gaussian *bridge innovations*
are separate from the measured source and do not restrict its distribution.
Clean/source points must correspond by index; unknown correspondences must
be established by the dataset rather than inferred by this objective.
"""

import math
from dataclasses import dataclass
from typing import Dict

import torch
from torch import Tensor, nn

from unipoint.modules.transformer import batch_time, check_points


@dataclass
class BridgeConfig:
    # Total Brownian variance is noise_scale**2 in normalized XYZ units.
    # Zero selects the deterministic posterior limit with weighted XYZ loss.
    noise_scale: float = 0.1
    interval: int = 1000
    # Shape of a symmetric sqrt-linear diffusion-rate schedule. Normalization
    # separates its shape from the total variance controlled by noise_scale.
    beta_min: float = 0.1
    beta_max: float = 1.0
    # Floor for the remaining variance fraction in the score objective only.
    # Marginals and sampling retain their exact endpoint variance of zero.
    t_eps: float = 0.05
    # Both endpoints use the measured input center and normalization radius.
    endpoint_frame: str = "source_frame_v1"

    def __post_init__(self):
        if self.endpoint_frame != "source_frame_v1":
            raise ValueError('endpoint_frame must be source_frame_v1')
        if (isinstance(self.interval, bool) or not isinstance(self.interval, int)
                or self.interval < 2):
            raise ValueError("interval must be an integer of at least 2")
        if (isinstance(self.noise_scale, bool)
                or not isinstance(self.noise_scale, (int, float))
                or not math.isfinite(self.noise_scale) or self.noise_scale < 0):
            raise ValueError("noise_scale must be finite and nonnegative")
        for name in ("beta_min", "beta_max", "t_eps"):
            value = getattr(self, name)
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or value <= 0):
                raise ValueError(f"{name} must be finite and positive")
        if self.beta_max < self.beta_min:
            raise ValueError("beta_max must be greater than or equal to beta_min")
        if self.t_eps > 1:
            raise ValueError("t_eps must lie in (0, 1]")

    def serialized(self) -> dict:
        from dataclasses import asdict
        return asdict(self)


def _variance_grid(config: BridgeConfig) -> Tensor:
    """Cumulative normalized Brownian variance, including both endpoints."""
    # Positive midpoint increments avoid the nonzero endpoint variances in a
    # cumsum indexed at the first/last beta. Reflect the rate about the midpoint,
    # as in I2SB; use float64 while normalizing the cumulative sum.
    centers = (torch.arange(config.interval, dtype=torch.float64) + 0.5) / config.interval
    triangle = 2 * torch.minimum(centers, 1 - centers)
    rates = (math.sqrt(config.beta_min)
             + (math.sqrt(config.beta_max) - math.sqrt(config.beta_min)) * triangle).square()
    cumulative = torch.cat((torch.zeros(1, dtype=torch.float64), rates.cumsum(0)))
    return (cumulative / cumulative[-1]).float()


def _fraction(time: Tensor, grid: Tensor, interval: int) -> Tensor:
    """Piecewise-linear integrated variance at arbitrary continuous times."""
    position = time * interval
    lower = position.floor().long().clamp(max=interval)
    upper = (lower + 1).clamp(max=interval)
    weight = position - lower
    grid = grid.to(device=time.device)
    return grid[lower] + weight * (grid[upper] - grid[lower])


def _finite_points(points: Tensor, name: str) -> None:
    check_points(points)
    if not torch.isfinite(points).all():
        raise ValueError(f"{name} must contain only finite coordinates")


def _paired(first: Tensor, second: Tensor, first_name: str, second_name: str) -> None:
    _finite_points(first, first_name)
    _finite_points(second, second_name)
    if first.shape != second.shape or first.device != second.device:
        raise ValueError(f"{first_name} and {second_name} must have matching shapes and devices")


def _marginal(clean: Tensor, source: Tensor, time: Tensor, noise: Tensor,
              config: BridgeConfig, grid: Tensor) -> Tensor:
    _paired(clean, source, "clean", "source")
    time = batch_time(time, clean)
    if noise is None:
        noise = torch.randn_like(clean, dtype=torch.float32)
    _paired(clean, noise, "clean", "bridge noise")
    fraction = _fraction(time, grid, config.interval)[:, None, None]
    variance = config.noise_scale ** 2 * fraction * (1 - fraction)
    return ((1 - fraction) * source.float() + fraction * clean.float()
            + variance.clamp_min(0).sqrt() * noise.float())


def bridge_marginal(clean: Tensor, source: Tensor, time: Tensor,
                    noise: Tensor = None, config: BridgeConfig = None) -> Tensor:
    """Sample q(z_t | source, clean); noise is unscaled standard Gaussian.

    For integrated variance a(t), total variance A, and r=a(t)/A, the mean is
    (1-r)*source + r*clean and covariance A*r*(1-r)*I. Both endpoints are exact.
    Supply noise explicitly to produce repeatable paired evaluation probes.
    """
    config = config or BridgeConfig()
    return _marginal(clean, source, time, noise, config, _variance_grid(config))


class UniPointBridge(nn.Module):
    """Wrap UniPoint's direct clean-XYZ head with paired bridge training.

    The network still takes only a point cloud and time. Sampling starts from
    the supplied measured source without an additional Gaussian initialization.
    This is a paired, conditional I2SB-style bridge, not a general unpaired
    Schrödinger system requiring iterative proportional fitting.
    """

    model_type = "schrodinger_bridge"

    def __init__(self, model: nn.Module, config: BridgeConfig = None):
        super().__init__()
        self.net = model
        self.config = config or BridgeConfig()
        self.register_buffer("_variance_fraction", _variance_grid(self.config), persistent=False)

    def sample_time(self, batch_size: int, device: torch.device) -> Tensor:
        # Include the exact source endpoint so the first sampling evaluation is
        # trained. Exclude the clean endpoint, which has a singular score.
        step = torch.randint(0, self.config.interval, (batch_size,), device=device)
        return step.float() / self.config.interval

    @property
    def objective(self) -> str:
        return ("deterministic_bridge_weighted_xyz_mse" if self.config.noise_scale == 0
                else "bridge_score_mse")

    def interpolate(self, clean: Tensor, source: Tensor, time: Tensor,
                    noise: Tensor = None) -> Tensor:
        """Analytic bridge marginal; supplied noise has unit Gaussian scale."""
        return _marginal(clean, source, time, noise, self.config, self._variance_fraction)

    def training_loss(self, clean: Tensor, source: Tensor = None,
                      time: Tensor = None, noise: Tensor = None) -> Dict[str, Tensor | None]:
        if source is None:
            raise ValueError("Schrödinger bridge training requires a paired corrupted source")
        _paired(clean, source, "clean", "source")
        clean = clean.float().detach()
        if time is None:
            time = self.sample_time(clean.shape[0], clean.device)
        time = batch_time(time, clean)
        if (time >= 1).any():
            raise ValueError("bridge training time must lie in [0, 1), excluding the clean endpoint")
        z = self.interpolate(clean, source, time, noise).detach()
        x_pred = self.net(z, time)
        _paired(clean, x_pred, "clean", "clean prediction")
        remaining = 1 - _fraction(time, self._variance_fraction, self.config.interval)
        if self.config.noise_scale == 0:
            # A zero-variance bridge has no Gaussian score. Use the finite
            # endpoint-weighted XYZ objective, with unit normalization,
            # rather than approximating zero by an arbitrary positive sigma.
            squared_error = (x_pred.float() - clean).square()
            weight = remaining.clamp_min(self.config.t_eps)[:, None, None]
            return {"loss": (squared_error / weight).mean(), "x_pred": x_pred,
                    "z_t": z, "t": time, "score_pred": None, "score_target": None,
                    "x_mse": squared_error.mean()}
        std = self.config.noise_scale * remaining.clamp_min(self.config.t_eps).sqrt()
        std = std[:, None, None]
        # Eq. 12's rescaled score target. Direct clean-XYZ output is converted
        # to the same target; its loss weight is 1 / remaining variance, unlike
        # JiT's velocity weight 1 / (1-t)**2. Both sides use the same floor.
        score_pred = (z.float() - x_pred.float()) / std
        score_target = (z.float() - clean) / std
        loss = (score_pred - score_target).square().mean(dim=(1, 2)).mean()
        return {"loss": loss, "x_pred": x_pred, "z_t": z, "t": time,
                "score_pred": score_pred, "score_target": score_target,
                "x_mse": (x_pred.float() - clean).square().mean()}

    def forward(self, clean: Tensor, source: Tensor = None,
                time: Tensor = None, noise: Tensor = None) -> Tensor:
        return self.training_loss(clean, source=source, time=time, noise=noise)["loss"]

    def p_posterior(self, state: Tensor, clean_pred: Tensor, time: Tensor,
                    next_time: Tensor, noise: Tensor = None) -> Tensor:
        """Exact Brownian posterior toward the predicted clean endpoint.

        With R(t)=A-a(t), t < u, the conditional mean is
        (1-R(u)/R(t))*clean_pred + R(u)/R(t)*state and variance
        R(u)*(R(t)-R(u))/R(t). Supply zero noise to inspect the posterior
        mean. The final transition reaches clean_pred exactly.
        """
        _paired(state, clean_pred, "state", "clean prediction")
        time = batch_time(time, state)
        next_time = batch_time(next_time, state)
        if ((time >= 1) | (next_time <= time)).any():
            raise ValueError("posterior times must satisfy 0 <= time < next_time <= 1")
        remaining = 1 - _fraction(time, self._variance_fraction, self.config.interval)
        following = 1 - _fraction(next_time, self._variance_fraction, self.config.interval)
        ratio = (following / remaining)[:, None, None]
        output = (1 - ratio) * clean_pred.float() + ratio * state.float()
        variance = (self.config.noise_scale ** 2 * following
                    * (remaining - following) / remaining).clamp_min(0)
        if (variance > 0).any():
            if noise is None:
                noise = torch.randn_like(state, dtype=torch.float32)
            _paired(state, noise, "state", "posterior noise")
            output = output + variance.sqrt()[:, None, None] * noise.float()
        return output

    @torch.no_grad()
    def sample(self, source: Tensor, steps: int = 50, method: str = "ddpm",
               start_time: float = 0.0, noise_seeds=None) -> Tensor:
        """Restore a measured source with exactly steps network evaluations.

        DDPM draws Gaussian innovations from the analytic Brownian posterior.
        The network is evaluated at t=0 and never at the clean endpoint t=1.
        start_time must be zero: source is a measured boundary, not an
        arbitrary interior bridge state. Optional per-record noise_seeds create
        CPU generators for DDPM innovations, making each record independent
        of evaluation batch grouping. Seeds use the existing evaluation
        convention modulo 2**63-1.
        """
        _finite_points(source, "source")
        if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
            raise ValueError("steps must be a positive integer")
        if method != "ddpm":
            raise ValueError("bridge method must be 'ddpm'")
        if (isinstance(start_time, bool) or not isinstance(start_time, (int, float))
                or not math.isfinite(start_time) or start_time != 0):
            raise ValueError("bridge sampling starts from a measured source and requires start_time=0")
        if noise_seeds is not None:
            if (not isinstance(noise_seeds, (list, tuple))
                    or len(noise_seeds) != source.shape[0]
                    or any(isinstance(seed, bool) or not isinstance(seed, int) or seed < 0
                           for seed in noise_seeds)):
                raise ValueError("noise_seeds must contain one nonnegative integer per source record")
        generators = ([torch.Generator(device="cpu").manual_seed(seed % (2**63 - 1))
                       for seed in noise_seeds]
                      if noise_seeds is not None else None)
        state = source.float().clone()
        times = torch.linspace(0, 1, steps + 1, device=state.device, dtype=torch.float32)
        was_training = self.net.training
        self.net.eval()
        try:
            for index in range(steps):
                time = times[index].expand(state.shape[0])
                prediction = self.net(state, time)
                innovation = None
                if generators is not None and index < steps - 1:
                    innovation = torch.stack([
                        torch.randn(state.shape[1:], generator=generator, dtype=torch.float32)
                        for generator in generators
                    ]).to(state.device)
                state = self.p_posterior(state, prediction, time, times[index + 1],
                                         noise=innovation)
                if not torch.isfinite(state).all():
                    raise ValueError("bridge sampler produced nonfinite coordinates")
            return state
        finally:
            self.net.train(was_training)
