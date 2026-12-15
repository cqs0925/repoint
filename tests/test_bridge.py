"""Analytic bridge/posterior and CPU backbone integration checks."""

import unittest

import torch
from torch import nn

from repoint.models.bridge import BridgeConfig, RestorationBridge, bridge_marginal
from repoint.models.transformer import PointDenoiser, DenoiserConfig


class CleanOracle(nn.Module):
    def __init__(self, clean):
        super().__init__()
        self.register_buffer("clean", clean.clone())
        self.times = []
        self.states = []
        self.modes = []
        self.grad_modes = []

    def forward(self, state, time):
        self.times.append(time.clone())
        self.states.append(state.clone())
        self.modes.append(self.training)
        self.grad_modes.append(torch.is_grad_enabled())
        return self.clean.expand_as(state)


class OffsetOracle(CleanOracle):
    def forward(self, state, time):
        return super().forward(state, time) + 0.2


class StatePredictor(nn.Module):
    def forward(self, state, time):
        return state * 0.5 + 0.01


class BridgeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def setUp(self):
        generator = torch.Generator().manual_seed(21)
        self.clean = torch.randn(2, 7, 3, generator=generator)
        self.source = self.clean.clone()
        # A deliberately non-Gaussian source: coordinate holes and outliers.
        self.source[:, :3] = 0
        self.source[:, 4] += 3
        self.noise = torch.randn(2, 7, 3, generator=generator)
        self.config = BridgeConfig(noise_scale=0.3, beta_min=1, beta_max=1)

    def bridge(self, net=None, config=None):
        return RestorationBridge(net or CleanOracle(self.clean), config or self.config)

    def test_marginal_exact_endpoints_and_brownian_variance(self):
        bridge = self.bridge()
        torch.testing.assert_close(bridge.interpolate(self.clean, self.source, 0, self.noise),
                                   self.source, rtol=0, atol=0)
        torch.testing.assert_close(bridge.interpolate(self.clean, self.source, 1, self.noise),
                                   self.clean, rtol=0, atol=0)
        time = torch.tensor([0.25, 0.75])
        t = time[:, None, None]
        expected = ((1 - t) * self.source + t * self.clean
                    + 0.3 * (t * (1 - t)).sqrt() * self.noise)
        actual = bridge.interpolate(self.clean, self.source, time, self.noise)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(bridge_marginal(self.clean, self.source, time,
                                                 self.noise, self.config), expected)
        # Changing the bridge innovation changes interiors, but not boundaries.
        other = bridge.interpolate(self.clean, self.source, time, -self.noise)
        self.assertGreater(float((actual - other).abs().max()), 0)

    def test_integrated_symmetric_schedule_not_linear_interpolation(self):
        bridge = self.bridge(config=BridgeConfig(beta_min=1, beta_max=9))
        clean, source = torch.ones(2, 7, 3), torch.zeros(2, 7, 3)
        state = bridge.interpolate(clean, source, torch.tensor([0.25, 0.75]),
                                   torch.zeros_like(clean))
        # beta(t)=(1+4t)^2 on [0,.5]; its analytic integrated fraction at
        # t=.25 is (7/12)/(13/3)=7/52. Midpoint quadrature differs by O(h^2).
        torch.testing.assert_close(state[0], torch.full_like(state[0], 7 / 52),
                                   rtol=0, atol=2e-6)
        torch.testing.assert_close(state[1], torch.full_like(state[1], 45 / 52),
                                   rtol=0, atol=2e-6)
        self.assertGreater(abs(float(state[0, 0, 0]) - 0.25), 0.1)

    def test_source_training_and_clean_endpoint_exclusion(self):
        bridge = self.bridge()
        result = bridge.training_loss(self.clean, self.source, time=0, noise=self.noise)
        torch.testing.assert_close(result["z_t"], self.source, rtol=0, atol=0)
        self.assertEqual(float(result["loss"]), 0)
        torch.testing.assert_close(result["score_target"],
                                   (self.source - self.clean) / 0.3)
        torch.testing.assert_close(bridge.net.times[0], torch.zeros(2))
        for time in (1, torch.tensor([0.5, 1.0])):
            with self.subTest(time=time), self.assertRaisesRegex(ValueError, "clean endpoint"):
                bridge.training_loss(self.clean, self.source, time=time)
        with self.assertRaisesRegex(ValueError, "paired corrupted source"):
            bridge.training_loss(self.clean)
        with self.assertRaisesRegex(ValueError, "paired corrupted source"):
            bridge(self.clean)
        torch.manual_seed(11)
        sampled_times = bridge.sample_time(20000, torch.device("cpu"))
        self.assertTrue(bool((sampled_times == 0).any()))
        self.assertTrue(bool((sampled_times >= 0).all() & (sampled_times < 1).all()))
        # Quantized uniform times must cover the complete configured interval.
        self.assertEqual(len(torch.unique(sampled_times)), self.config.interval)

    def test_score_rescaling_weight_and_clamp(self):
        bridge = self.bridge(net=OffsetOracle(self.clean))
        time = torch.tensor([0.5, 0.99])
        result = bridge.training_loss(self.clean, self.source, time=time, noise=self.noise)
        std = 0.3 * torch.tensor([0.5, self.config.t_eps]).sqrt()[:, None, None]
        expected_target = (result["z_t"] - self.clean) / std
        torch.testing.assert_close(result["score_target"], expected_target)
        torch.testing.assert_close(result["score_pred"],
                                   (result["z_t"] - self.clean - 0.2) / std)
        expected_loss = (torch.tensor(0.2).square() / std.square()).mean()
        torch.testing.assert_close(result["loss"], expected_loss)
        torch.testing.assert_close(result["x_mse"], torch.tensor(0.04))

    def test_posterior_matches_analytic_conditional(self):
        bridge = self.bridge()
        time = torch.tensor([0.2, 0.4])
        following = torch.tensor([0.7, 0.8])
        remaining, next_remaining = 1 - time, 1 - following
        ratio = (next_remaining / remaining)[:, None, None]
        variance = 0.3 ** 2 * next_remaining * (remaining - next_remaining) / remaining
        expected_mean = (1 - ratio) * self.clean + ratio * self.source
        expected = expected_mean + variance.sqrt()[:, None, None] * self.noise
        torch.testing.assert_close(bridge.p_posterior(self.source, self.clean, time,
                                                     following, noise=self.noise), expected)
        torch.testing.assert_close(bridge.p_posterior(self.source, self.clean, time,
                                                     following, noise=torch.zeros_like(self.source)), expected_mean)
        torch.testing.assert_close(bridge.p_posterior(self.source, self.clean, time, 1),
                                   self.clean, rtol=0, atol=0)

    def test_zero_noise_marginal_posterior_and_sampling_are_deterministic(self):
        config = BridgeConfig(noise_scale=0, beta_min=1, beta_max=1)
        bridge = self.bridge(net=StatePredictor(), config=config)
        time = torch.tensor([0.25, 0.75])
        fraction = time[:, None, None]
        expected = (1 - fraction) * self.source + fraction * self.clean
        for noise in (self.noise, -self.noise):
            torch.testing.assert_close(bridge.interpolate(self.clean, self.source, time, noise),
                                       expected, rtol=0, atol=0)
            torch.testing.assert_close(bridge.p_posterior(self.source, self.clean, 0, time, noise),
                                       expected, rtol=0, atol=0)
        before = torch.random.get_rng_state().clone()
        first = bridge.sample(self.source, steps=5)
        self.assertTrue(torch.equal(torch.random.get_rng_state(), before))
        second = bridge.sample(self.source, steps=5, noise_seeds=[23, 24])
        third = bridge.sample(self.source, steps=5, noise_seeds=[25, 26])
        torch.testing.assert_close(first, second, rtol=0, atol=0)
        torch.testing.assert_close(first, third, rtol=0, atol=0)
        torch.testing.assert_close(self.bridge(config=config).sample(self.source, steps=5),
                                   self.clean, rtol=0, atol=0)

    def test_zero_noise_uses_finite_endpoint_weighted_xyz_loss(self):
        config = BridgeConfig(noise_scale=0, beta_min=1, beta_max=1)
        bridge = self.bridge(net=OffsetOracle(self.clean), config=config)
        result = bridge.training_loss(self.clean, self.source,
                                      time=torch.tensor([0.5, 0.99]), noise=self.noise)
        expected = (torch.tensor(0.04) / torch.tensor([0.5, config.t_eps])).mean()
        torch.testing.assert_close(result["loss"], expected)
        torch.testing.assert_close(result["x_mse"], torch.tensor(0.04))
        self.assertIsNone(result["score_pred"])
        self.assertIsNone(result["score_target"])
        self.assertEqual(bridge.objective, "deterministic_bridge_weighted_xyz_mse")
        net = PointDenoiser(DenoiserConfig(hidden_dim=24, depth=1, num_heads=4))
        trainable = self.bridge(net=net, config=config)
        loss = trainable.training_loss(self.clean, self.source,
                                      time=torch.tensor([0, 0.99]), noise=self.noise)["loss"]
        loss.backward()
        self.assertTrue(bool(torch.isfinite(loss)))
        self.assertTrue(bool(torch.isfinite(net.head.weight.grad).all()))
        self.assertGreater(float(net.head.weight.grad.abs().max()), 0)

    def test_first_posterior_has_exact_paired_marginal(self):
        # The source boundary is degenerate. Its first conditional transition
        # must coincide with q(z_u|source,clean), including the innovation std.
        for config in (self.config, BridgeConfig(beta_min=0.1, beta_max=1)):
            bridge = self.bridge(config=config)
            for following in (0.15, 0.5, 0.95):
                with self.subTest(config=config, following=following):
                    marginal = bridge.interpolate(self.clean, self.source, following, self.noise)
                    posterior = bridge.p_posterior(self.source, self.clean, 0, following,
                                                   noise=self.noise)
                    torch.testing.assert_close(posterior, marginal)

    def test_oracle_sampling_call_counts_endpoints_and_modes(self):
        original = self.source.clone()
        for method in ("ddpm",):
            for training in (True, False):
                with self.subTest(method=method, training=training):
                    net = CleanOracle(self.clean)
                    bridge = self.bridge(net=net)
                    bridge.train(training)
                    output = bridge.sample(self.source, steps=13, method=method)
                    torch.testing.assert_close(output, self.clean, rtol=0, atol=0)
                    self.assertEqual(len(net.times), 13)
                    torch.testing.assert_close(net.times[0], torch.zeros(2))
                    self.assertTrue(all(bool((t >= 0).all() & (t < 1).all()) for t in net.times))
                    torch.testing.assert_close(net.states[0], self.source, rtol=0, atol=0)
                    self.assertFalse(any(net.modes))
                    self.assertFalse(any(net.grad_modes))
                    self.assertEqual(net.training, training)
                    self.assertEqual(bridge.training, training)
                    self.assertFalse(output.requires_grad)
        torch.testing.assert_close(self.source, original, rtol=0, atol=0)

    def test_ddpm_innovations_and_reject_ode_without_consuming_rng(self):
        bridge = self.bridge(net=StatePredictor())
        torch.manual_seed(1)
        first = bridge.sample(self.source, steps=3, method="ddpm")
        torch.manual_seed(2)
        second = bridge.sample(self.source, steps=3, method="ddpm")
        self.assertFalse(torch.equal(first, second))
        torch.manual_seed(3)
        before = torch.random.get_rng_state().clone()
        with self.assertRaisesRegex(ValueError, "ddpm"):
            bridge.sample(self.source, steps=3, method="ode")
        self.assertTrue(torch.equal(torch.random.get_rng_state(), before))

    def test_record_seeded_ddpm_is_independent_of_batch_grouping(self):
        bridge = self.bridge(net=StatePredictor())
        seeds = [23, 4204]
        complete = bridge.sample(self.source, steps=5, method="ddpm", noise_seeds=seeds)
        chunks = [bridge.sample(self.source[row:row + 1], steps=5, method="ddpm",
                                noise_seeds=[seeds[row]]) for row in range(2)]
        torch.testing.assert_close(torch.cat(chunks), complete, rtol=0, atol=0)
        torch.manual_seed(78)
        torch.testing.assert_close(bridge.sample(self.source, steps=5, method="ddpm", noise_seeds=seeds),
                                   complete, rtol=0, atol=0)
        other = bridge.sample(self.source, steps=5, method="ddpm", noise_seeds=[24, 4204])
        self.assertFalse(torch.equal(other[0], complete[0]))
        torch.testing.assert_close(other[1], complete[1], rtol=0, atol=0)
        before = torch.random.get_rng_state().clone()
        bridge.sample(self.source, steps=5, method="ddpm", noise_seeds=seeds)
        self.assertTrue(torch.equal(torch.random.get_rng_state(), before))
        for invalid in ([1], [1, True], [1, -2], [1, 2.0], "12"):
            with self.subTest(seeds=invalid), self.assertRaisesRegex(ValueError, "noise_seeds"):
                bridge.sample(self.source, steps=2, noise_seeds=invalid)

    def test_direct_xyz_backbone_optimizer_step(self):
        net = PointDenoiser(DenoiserConfig(hidden_dim=24, depth=1, num_heads=4))
        bridge = self.bridge(net=net)
        optimizer = torch.optim.AdamW(bridge.parameters(), lr=1e-3)
        before = net.head.weight.detach().clone()
        result = bridge.training_loss(self.clean, self.source, time=torch.tensor([0, 0.5]),
                                      noise=self.noise)
        self.assertEqual(result["x_pred"].shape, self.clean.shape)
        result["loss"].backward()
        self.assertTrue(bool(torch.isfinite(net.head.weight.grad).all()))
        self.assertGreater(float(net.head.weight.grad.abs().max()), 0)
        optimizer.step()
        self.assertFalse(torch.equal(before, net.head.weight))
        restored = bridge.sample(self.source, steps=2, method="ddpm")
        self.assertTrue(bool(torch.isfinite(restored).all()))

    def test_invalid_inputs_and_error_restores_network_mode(self):
        bridge = self.bridge()
        for config in ({"noise_scale": -0.1}, {"noise_scale": True},
                       {"noise_scale": float("nan")},
                       {"interval": True}, {"interval": 1}, {"beta_min": -1},
                       {"beta_max": 0.01}, {"t_eps": 0}, {"t_eps": 1.1},
                       {"endpoint_frame": "independent_clean"}, {"endpoint_frame": None}):
            with self.subTest(config=config), self.assertRaises(ValueError):
                BridgeConfig(**config)
        for method in ("ode", "euler", "heun", "ddim", "other"):
            with self.subTest(method=method), self.assertRaises(ValueError):
                bridge.sample(self.source, method=method)
        for start in (-0.1, 0.1, 1, True, float("nan"), float("inf")):
            with self.subTest(start=start), self.assertRaises(ValueError):
                bridge.sample(self.source, start_time=start)
        for steps in (0, -1, 1.5, True):
            with self.subTest(steps=steps), self.assertRaises(ValueError):
                bridge.sample(self.source, steps=steps)
        for start, following in ((0.5, 0.5), (0.7, 0.2), (1, 1)):
            with self.subTest(start=start, following=following), self.assertRaises(ValueError):
                bridge.p_posterior(self.source, self.clean, start, following)
        broken_source = self.source.clone()
        broken_source[0, 0, 0] = float("nan")
        with self.assertRaisesRegex(ValueError, "finite"):
            bridge.sample(broken_source)
        with self.assertRaisesRegex(ValueError, "matching shapes"):
            bridge.training_loss(self.clean, self.source[:, :2])
        nonfinite_noise = self.noise.clone()
        nonfinite_noise[0, 0, 0] = float("inf")
        with self.assertRaisesRegex(ValueError, "finite"):
            bridge.training_loss(self.clean, self.source, noise=nonfinite_noise)

        class BrokenNet(nn.Module):
            def forward(self, state, time):
                raise RuntimeError("test network failure")

        broken = self.bridge(net=BrokenNet())
        broken.train()
        with self.assertRaisesRegex(RuntimeError, "test network failure"):
            broken.sample(self.source, steps=1)
        self.assertTrue(broken.net.training)


if __name__ == "__main__":
    unittest.main()
